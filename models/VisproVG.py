import torch
import torch.nn.functional as F
from torch import nn

import os
import math
from collections import defaultdict, deque
from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       nested_tensor_from_videos_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .position_encoding import PositionEmbeddingSine1D
from .backbone import build_backbone
from .deformable_transformer import build_deforamble_transformer
from .segmentation import VisionLanguageFusionModule
from .matcher import build_matcher
from .criterion import SetCriterion
from .postprocessors import build_postprocessors

from transformers import BertTokenizer, BertModel, RobertaModel, RobertaTokenizerFast

import copy
from einops import rearrange, repeat
from torchvision.ops import roi_align


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


os.environ["TOKENIZERS_PARALLELISM"] = "false"  # this disables a huggingface tokenizer warning (printed every epoch)


class VisproVG(nn.Module):

    def __init__(self, backbone, transformer, num_classes, num_queries, num_feature_levels,
                 num_frames, aux_loss=False, with_box_refine=False, two_stage=False,
                 freeze_text_encoder=False,
                 use_visual_prompt: bool = True):

        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.hidden_dim = hidden_dim
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.num_feature_levels = num_feature_levels

        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        num_fine_blocks = max(0, num_feature_levels - 1)
        self.fine_blocks = nn.ModuleList([
            FINEBlock(dim=hidden_dim) for _ in range(num_fine_blocks)
        ]) if num_fine_blocks > 0 else None

        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides[-3:])
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[-3:][_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):  # downsample 2x
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[-3:][0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])

        self.num_frames = num_frames
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        assert two_stage == False, "args.two_stage must be false!"

        # initialization
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        num_pred = transformer.decoder.num_layers
        if with_box_refine:
            self.class_embed = _get_clones(self.class_embed, num_pred)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
            self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            self.transformer.decoder.bbox_embed = None

        self.tokenizer = RobertaTokenizerFast.from_pretrained('/data/roberta-base')
        self.text_encoder = RobertaModel.from_pretrained('/data/roberta-base')

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad_(False)

        # resize the bert output channel to transformer d_model
        self.resizer = FeatureResizer(
            input_feat_size=768,
            output_feat_size=hidden_dim,
            dropout=0.1,
        )

        self.fusion_module = VisionLanguageFusionModule(d_model=hidden_dim, nhead=8)
        self.fusion_module_text = VisionLanguageFusionModule(d_model=hidden_dim, nhead=8)

        self.text_pos = PositionEmbeddingSine1D(hidden_dim, normalize=True)
        self.poolout_module = RobertaPoolout(d_model=hidden_dim)

        # Visual prompts
        self.use_visual_prompt = use_visual_prompt
        self.num_prompt_tokens_per_class = 4
        self.prompt_bank = PromptBank(num_classes=num_classes, hidden_dim=hidden_dim,
                                      num_tokens_per_class=self.num_prompt_tokens_per_class)
        self.use_retrieval_prompt = True
        self.prompt_memory = PromptMemory(num_classes=num_classes, hidden_dim=hidden_dim,
                                          max_bank_size_per_class=512,
                                          tokens_per_query=self.num_prompt_tokens_per_class)

    def forward(self, samples: NestedTensor, captions, targets):

        # Backbone
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_videos_list(samples)

        # features (list[NestedTensor]): res2 -> res5, shape of tensors is [B*T, Ci, Hi, Wi]
        # pos (list[Tensor]): shape of [B*T, C, Hi, Wi]
        features, pos = self.backbone(samples)
        
        # # Print backbone outputs
        # print(f"\n[Backbone Outputs]")
        # for i, feat in enumerate(features):
        #     print(f"  Feature[{i}]: {feat.tensors.shape}, Pos[{i}]: {pos[i].shape}")

        b = len(captions)
        t = pos[0].shape[0] // b

        if 'valid_indices' in targets[0]:
            valid_indices = torch.tensor([i * t + target['valid_indices'] for i, target in enumerate(targets)]).to(
                pos[0].device)
            for feature in features:
                feature.tensors = feature.tensors.index_select(0, valid_indices)
                feature.mask = feature.mask.index_select(0, valid_indices)
            for i, p in enumerate(pos):
                pos[i] = p.index_select(0, valid_indices)
            samples.mask = samples.mask.index_select(0, valid_indices)
            # t: num_frames -> 1
            t = 1

        text_features = self.forward_text(captions, device=pos[0].device)

        # prepare vision and text features for transformer
        srcs = []
        masks = []
        poses = []

        text_pos = self.text_pos(text_features).permute(2, 0, 1)  # [length, batch_size, c]
        text_word_features, text_word_masks = text_features.decompose()

        text_word_features = text_word_features.permute(1, 0, 2)  # [length, batch_size, c]
        text_word_initial_features = text_word_features

        if self.use_visual_prompt:
            try:
                batch_category_ids = []
                for t_i in targets:
                    if isinstance(t_i.get('category', None), torch.Tensor) and t_i['category'].numel() > 0:
                        batch_category_ids.append(int(t_i['category'].flatten()[0].item()))

                cat_ids_tensor = torch.as_tensor(batch_category_ids, device=text_word_features.device, dtype=torch.long)
                if self.use_retrieval_prompt:
                    with torch.no_grad():
                        feat_for_query = features[-1].tensors  # [(B*T), C, H, W] 最后一层特征
                        proj_for_query = self.input_proj[-1]
                        q_src = proj_for_query(feat_for_query)
                        q_src = rearrange(q_src, '(b t) c h w -> b t c h w', b=b, t=t)
                        q_src = q_src.mean(dim=[3, 4])  # [B, T, C]
                        query_feats = q_src.mean(dim=1)  # [B, C]

                    prompt_tokens = self.prompt_memory.retrieve(cat_ids_tensor, query_feats)  # [M, B, C]
                else:
                    prompt_tokens = self.prompt_bank(cat_ids_tensor.clamp(min=0))  # [M, B, C]

                prompt_masks = torch.zeros((cat_ids_tensor.shape[0], self.num_prompt_tokens_per_class),
                                          dtype=torch.bool, device=text_word_features.device)
                prompt_pos = torch.zeros_like(prompt_tokens)

                text_word_initial_features = torch.cat([text_word_initial_features, prompt_tokens], dim=0)
                # print(f"[Prompt Injection] text_word_initial_features: {text_word_initial_features.shape}, prompt_tokens: {prompt_tokens.shape}")
                text_word_masks = torch.cat([text_word_masks, prompt_masks], dim=1)
                text_pos = torch.cat([text_pos, prompt_pos], dim=0)
            except Exception as e:
                pass

        # Follow Deformable-DETR, we use the last three stages outputs from backbone
        for l, (feat, pos_l) in enumerate(zip(features[-3:], pos[-3:])):
            src, mask = feat.decompose()
            src_proj_l = self.input_proj[l](src)
            n, c, h, w = src_proj_l.shape

            # vision language early-fusion
            src_proj_l = rearrange(src_proj_l, '(b t) c h w -> (t h w) b c', b=b, t=t)
            mask = rearrange(mask, '(b t) h w -> b (t h w)', b=b, t=t)
            pos_l = rearrange(pos_l, '(b t) c h w -> (t h w) b c', b=b, t=t)
            text_word_features = self.fusion_module_text(tgt=text_word_features,
                                                         memory=src_proj_l,
                                                         memory_key_padding_mask=mask,
                                                         pos=pos_l,
                                                         query_pos=None)
            # print(f"[Fusion Module] text_word_features: {text_word_features.shape}, src_proj_l: {src_proj_l.shape}")

            src_proj_l = self.fusion_module(tgt=src_proj_l,
                                            memory=text_word_initial_features,
                                            memory_key_padding_mask=text_word_masks,
                                            pos=text_pos,
                                            query_pos=None)
            # print(f"[Fusion Module] src_proj_l: {src_proj_l.shape}, text_word_initial_features: {text_word_initial_features.shape}")
            src_proj_l = rearrange(src_proj_l, '(t h w) b c -> (b t) c h w', t=t, h=h, w=w)
            mask = rearrange(mask, 'b (t h w) -> (b t) h w', t=t, h=h, w=w)
            pos_l = rearrange(pos_l, '(t h w) b c -> (b t) c h w', t=t, h=h, w=w)

            srcs.append(src_proj_l)
            masks.append(mask)
            poses.append(pos_l)
            assert mask is not None
            
            # Print input projection outputs
            # print(f"[Input Projection] Layer {l}: src_proj_l={src_proj_l.shape}, mask={mask.shape}, pos_l={pos_l.shape}")

        if self.num_feature_levels > (len(features) - 1):
            _len_srcs = len(features) - 1  # fpn level
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                n, c, h, w = src.shape

                # vision language early-fusion
                src = rearrange(src, '(b t) c h w -> (t h w) b c', b=b, t=t)
                mask = rearrange(mask, '(b t) h w -> b (t h w)', b=b, t=t)
                pos_l = rearrange(pos_l, '(b t) c h w -> (t h w) b c', b=b, t=t)

                text_word_features = self.fusion_module_text(tgt=text_word_features,
                                                             memory=src,
                                                             memory_key_padding_mask=mask,
                                                             pos=pos_l,
                                                             query_pos=None)
                src = self.fusion_module(tgt=src,
                                         memory=text_word_initial_features,
                                         memory_key_padding_mask=text_word_masks,
                                         pos=text_pos,
                                         query_pos=None
                                         )
                src = rearrange(src, '(t h w) b c -> (b t) c h w', t=t, h=h, w=w)
                mask = rearrange(mask, 'b (t h w) -> (b t) h w', t=t, h=h, w=w)
                pos_l = rearrange(pos_l, '(t h w) b c -> (b t) c h w', t=t, h=h, w=w)

                srcs.append(src)
                masks.append(mask)
                poses.append(pos_l)
                
                # Print additional FPN level outputs
                # print(f"[FPN Level] Layer {l}: src={src.shape}, mask={mask.shape}, pos_l={pos_l.shape}")

            
        if self.fine_blocks is not None and len(srcs) >= 2:
            refined = srcs[-1]
            # print(f"  Initial refined (srcs[-1]): {refined.shape}")
            
        num_blocks = len(self.fine_blocks) if self.fine_blocks is not None else 0
        for i in range(num_blocks):
            layer_idx = -(i + 2)  
            if -layer_idx <= len(srcs):  
                current_layer = srcs[layer_idx]
                # print(f"  FINE[{i}]: Enhancing layer {layer_idx} (shape={current_layer.shape}) with refined (shape={refined.shape})")
                refined = self.fine_blocks[i](current_layer, refined)
                srcs[layer_idx] = refined
                # print(f"    -> Enhanced layer {layer_idx}: {refined.shape}")
            else:
                break 
        
        # print(f"[FINE Fusion] After fusion:")
        # for i, src in enumerate(srcs):
        #     print(f"  srcs[{i}]: {src.shape}")

        text_word_features = rearrange(text_word_features, 'l b c -> b l c')
        text_sentence_features = self.poolout_module(text_word_features)

        # Transformer
        query_embeds = self.query_embed.weight  # [num_queries, c]
        text_embed = repeat(text_sentence_features, 'b c -> b t q c', t=t, q=self.num_queries)
        
        hs, memory, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact, inter_samples = \
            self.transformer(srcs, text_embed, masks, poses, query_embeds)


        out = {}
        # prediction
        outputs_classes = []
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            outputs_class = self.class_embed[lvl](hs[lvl])
            tmp = self.bbox_embed[lvl](hs[lvl])
            if reference.shape[-1] == 4:
                tmp += reference
            else:
                assert reference.shape[-1] == 2
                tmp[..., :2] += reference
            outputs_coord = tmp.sigmoid()  # cxcywh, range in [0,1]
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
        outputs_class = torch.stack(outputs_classes)
        outputs_coord = torch.stack(outputs_coords)
        # rearrange
        outputs_class = rearrange(outputs_class, 'l (b t) q k -> l b t q k', b=b, t=t)
        outputs_coord = rearrange(outputs_coord, 'l (b t) q n -> l b t q n', b=b, t=t)
        
        out['pred_logits'] = outputs_class[-1]  # [batch_size, time, num_queries_per_frame, num_classes]
        out['pred_boxes'] = outputs_coord[-1]  # [batch_size, time, num_queries_per_frame, 4]

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)

        try:
            if self.use_visual_prompt and self.use_retrieval_prompt:
                feat0 = srcs[0]  # [(B*T), C, H, W]
                c = feat0.shape[1]
                feat0 = rearrange(feat0, '(b t) c h w -> b t c h w', b=b, t=t)
                h, w = feat0.shape[-2:]

                cat_ids = []
                roi_feats = []
                global_feats = []
                for i, targ in enumerate(targets):
                    if 'boxes' not in targ:
                        continue
                    boxes = targ['boxes']  # [T,4] or [N,4]
                    valid_mask = targ.get('valid', torch.ones(boxes.shape[0], device=boxes.device, dtype=torch.bool))
                    vidx = int(valid_mask.nonzero().flatten()[0].item()) if valid_mask.any() else 0
                    box = boxes[vidx]  # [4]
                    cx, cy, bw, bh = box
                    x1 = (cx - bw / 2.0) * w
                    y1 = (cy - bh / 2.0) * h
                    x2 = (cx + bw / 2.0) * w
                    y2 = (cy + bh / 2.0) * h
                    roi = torch.tensor([[0, x1, y1, x2, y2]], device=feat0.device, dtype=feat0.dtype)
                    fmap = feat0[i, vidx:vidx+1]  # [1, C, H, W]
                    pooled = roi_align(fmap, [roi[:, 1:]], output_size=(7, 7), spatial_scale=1.0, aligned=True)  # [1,C,7,7]
                    pooled = pooled.mean(dim=[2, 3]).squeeze(0)  # [C]
                    roi_feats.append(pooled)
                    if isinstance(targ.get('category', None), torch.Tensor) and targ['category'].numel() > 0:
                        cat_ids.append(int(targ['category'].flatten()[0].item()))
                    elif isinstance(targ.get('labels', None), torch.Tensor) and targ['labels'].numel() > 0:
                        cat_ids.append(int(targ['labels'].flatten()[0].item()))
                    with torch.no_grad():
                        feat_for_query = self.input_proj[-1](features[-1].tensors)
                        q_src = rearrange(feat_for_query, '(b t) c h w -> b t c h w', b=b, t=t)
                        q_src = q_src.mean(dim=[3, 4])
                        global_feats_all = q_src.mean(dim=1)  # [B, C]
                    global_feats.append(global_feats_all[i])
                if len(cat_ids) > 0:
                    self.prompt_memory.add(torch.as_tensor(cat_ids, device=feat0.device, dtype=torch.long),
                                           torch.stack(global_feats, dim=0),
                                           torch.stack(roi_feats, dim=0))
        except Exception:
            pass

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{"pred_logits": a, "pred_boxes": b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]

    def forward_text(self, captions, device):
        if isinstance(captions[0], str):
            tokenized = self.tokenizer.batch_encode_plus(captions, padding="longest", return_tensors="pt").to(device)
            encoded_text = self.text_encoder(**tokenized)
            text_attention_mask = tokenized.attention_mask.ne(1).bool()

            text_features = encoded_text.last_hidden_state
            text_features = self.resizer(text_features)
            text_masks = text_attention_mask
            text_features = NestedTensor(text_features, text_masks)  # NestedTensor
        else:
            raise ValueError("Please mask sure the caption is a list of string")
        return text_features

class FINEBlock(nn.Module):
    """CSGM: cross-attention based top-down cross-scale refinement."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.align_high_to_low = lambda x, size: F.interpolate(x, size=size, mode='bilinear', align_corners=False)
        self.to_q = nn.Conv2d(dim, dim, kernel_size=1)
        self.to_k = nn.Conv2d(dim, dim, kernel_size=1)
        self.to_v = nn.Conv2d(dim, dim, kernel_size=1)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.constant_(self.to_q.bias, 0.)
        nn.init.constant_(self.to_k.bias, 0.)
        nn.init.constant_(self.to_v.bias, 0.)
        nn.init.constant_(self.proj.bias, 0.)

    def forward(self, feat_low, feat_high):
        # feat_low:  [B, C, H_l, W_l]
        # feat_high: [B, C, H_h, W_h]
        B, C, Hl, Wl = feat_low.shape
        feat_high_rs = self.align_high_to_low(feat_high, size=(Hl, Wl))  # [B,C,Hl,Wl]
        Q = self.to_q(feat_low)        # [B,C,Hl,Wl]
        K = self.to_k(feat_high_rs)    # [B,C,Hl,Wl]
        V = self.to_v(feat_high_rs)    # [B,C,Hl,Wl]
        Qf = Q.flatten(2).transpose(1, 2)  # [B, N, C]
        Kf = K.flatten(2)                  # [B, C, N]
        Vf = V.flatten(2).transpose(1, 2)  # [B, N, C]
        attn_logits = torch.bmm(Qf, Kf) / math.sqrt(C)    # [B,N,N]
        attn = attn_logits.softmax(dim=-1)                # [B,N,N]
        out = torch.bmm(attn, Vf)                         # [B,N,C]
        out = out.transpose(1, 2).reshape(B, C, Hl, Wl)   # [B,C,Hl,Wl]
        out = self.proj(out)                              # [B,C,Hl,Wl]
        return feat_low * (1.0 + out)

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class RobertaPoolout(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class FeatureResizer(nn.Module):
    """
    This class takes as input a set of embeddings of dimension C1 and outputs a set of
    embedding of dimension C2, after a linear transformation, dropout and normalization (LN).
    """

    def __init__(self, input_feat_size, output_feat_size, dropout, do_ln=True):
        super().__init__()
        self.do_ln = do_ln
        # Object feature encoding
        self.fc = nn.Linear(input_feat_size, output_feat_size, bias=True)
        self.layer_norm = nn.LayerNorm(output_feat_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder_features):
        x = self.fc(encoder_features)
        if self.do_ln:
            x = self.layer_norm(x)
        output = self.dropout(x)
        return output


class PromptBank(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int, num_tokens_per_class: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.num_tokens_per_class = num_tokens_per_class
        self.hidden_dim = hidden_dim
        # [num_classes, num_tokens_per_class, hidden_dim]
        self.emb = nn.Embedding(num_classes * num_tokens_per_class, hidden_dim)
        nn.init.trunc_normal_(self.emb.weight, std=0.02)

    def forward(self, category_ids: torch.Tensor) -> torch.Tensor:
        """
        category_ids: [B]
        return: tokens [M, B, C]  (length first)
        """
        b = category_ids.shape[0]
        m = self.num_tokens_per_class
        base = category_ids * m  # [B]
        offsets = torch.arange(m, device=category_ids.device).unsqueeze(0).expand(b, m)  # [B, M]
        idx = (base.unsqueeze(1) + offsets).reshape(-1)  # [B*M]
        toks = self.emb(idx).view(b, m, self.hidden_dim)  # [B, M, C]
        toks = toks.permute(1, 0, 2).contiguous()  # [M, B, C]
        return toks


class PromptMemory(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int, max_bank_size_per_class: int = 512, tokens_per_query: int = 4):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.max_bank_size_per_class = max_bank_size_per_class
        self.tokens_per_query = tokens_per_query
        self.banks_global = [deque(maxlen=max_bank_size_per_class) for _ in range(num_classes)]
        self.banks_roi = [deque(maxlen=max_bank_size_per_class) for _ in range(num_classes)]

    def _ensure_capacity(self, class_id: int):
        if class_id >= self.num_classes:
            add_n = class_id + 1 - self.num_classes
            for _ in range(add_n):
                self.banks_global.append(deque(maxlen=self.max_bank_size_per_class))
                self.banks_roi.append(deque(maxlen=self.max_bank_size_per_class))
            self.num_classes = class_id + 1

    @torch.no_grad()
    def add(self, class_ids: torch.Tensor, global_features: torch.Tensor, roi_features: torch.Tensor):
        # class_ids: [N], global_features: [N, C], roi_features: [N, C]
        if class_ids.numel() == 0:
            return
        gfeats = F.normalize(global_features.detach(), dim=-1)
        rfeats = F.normalize(roi_features.detach(), dim=-1)
        for cid, gf, rf in zip(class_ids.tolist(), gfeats, rfeats):
            if cid < 0:
                continue
            self._ensure_capacity(cid)
            self.banks_global[cid].append(gf.cpu())
            self.banks_roi[cid].append(rf.cpu())

    @torch.no_grad()
    def retrieve(self, class_ids: torch.Tensor, query_features: torch.Tensor) -> torch.Tensor:
        # class_ids: [B], query_features: [B, C] (global)
        b = class_ids.shape[0]
        k = self.tokens_per_query
        c = query_features.shape[-1]
        tokens = []  # [B, K, C]
        q = F.normalize(query_features, dim=-1).cpu()
        for bi in range(b):
            cid = int(class_ids[bi].item())
            if cid < 0:
                tokens.append(torch.zeros((k, c), dtype=query_features.dtype))
                continue
            self._ensure_capacity(cid)
            bank_g = self.banks_global[cid]
            bank_r = self.banks_roi[cid]
            if len(bank_g) == 0:
                toks = torch.zeros((k, c), dtype=query_features.dtype)
            else:
                feats_g = torch.stack(list(bank_g), dim=0)  # [N, C]
                sims = (feats_g @ q[bi])  # [N]
                topk = torch.topk(sims, min(k, feats_g.shape[0]))
                if len(bank_r) > 0:
                    feats_r = torch.stack(list(bank_r), dim=0)
                    chosen = feats_r[topk.indices]
                else:
                    chosen = torch.zeros((0, c))
                if chosen.shape[0] < k:
                    pad = torch.zeros((k - chosen.shape[0], c))
                    chosen = torch.cat([chosen, pad], dim=0)
                toks = chosen.to(query_features.dtype)
            tokens.append(toks)
        tokens = torch.stack(tokens, dim=1)  # [K, B, C]
        return tokens.to(query_features.device)

def build(args):
    if args.binary:
        num_classes = 1
    else:
        if args.dataset_file == 'ytvos':
            num_classes = 65
        elif args.dataset_file == 'davis':
            num_classes = 78
        elif args.dataset_file == 'a2d' or args.dataset_file == 'jhmdb':
            num_classes = 1
        else:
            num_classes = 91  # for coco
    device = torch.device(args.device)

    # backbone
    if 'video_swin' in args.backbone:
        from .video_swin_transformer import build_video_swin_backbone
        backbone = build_video_swin_backbone(args)
    elif 'swin' in args.backbone:
        from .swin_transformer import build_swin_backbone
        backbone = build_swin_backbone(args)
    else:
        backbone = build_backbone(args)

    transformer = build_deforamble_transformer(args)

    model = VisproVG(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        num_feature_levels=args.num_feature_levels,
        num_frames=args.num_frames,
        aux_loss=args.aux_loss,
        with_box_refine=args.with_box_refine,
        two_stage=args.two_stage,
        freeze_text_encoder=args.freeze_text_encoder,
        use_visual_prompt=(not getattr(args, 'disable_visualprompt', False)),
    )
    matcher = build_matcher(args)
    weight_dict = {}
    weight_dict['loss_ce'] = args.cls_loss_coef
    weight_dict['loss_bbox'] = args.bbox_loss_coef
    weight_dict['loss_giou'] = args.giou_loss_coef
    if args.masks:  # always true
        weight_dict['loss_mask'] = args.mask_loss_coef
        weight_dict['loss_dice'] = args.dice_loss_coef
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    losses = ['labels', 'boxes']
    if args.masks:
        losses += ['masks']
    criterion = SetCriterion(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=args.eos_coef,
        losses=losses,
        focal_alpha=args.focal_alpha)
    criterion.to(device)

    # postprocessors, this is used for coco pretrain but not for rvos
    postprocessors = build_postprocessors(args, args.dataset_file)
    return model, criterion, postprocessors