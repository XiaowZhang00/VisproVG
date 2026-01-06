import torch
import torch.nn.functional as F
from torch import nn

from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .segmentation import (dice_loss, sigmoid_focal_loss)

from einops import rearrange



class SetCriterion(nn.Module):
    """ This class computes the loss for ReferFormer.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses, focal_alpha=0.25):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)
        self.focal_alpha = focal_alpha
        self.mask_out_stride = 4

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits'] 
        _, nf, nq = src_logits.shape[:3]
        src_logits = rearrange(src_logits, 'b t q k -> b (t q) k')

        # judge the valid frames
        valid_indices = []
        valids = [target['valid'] for target in targets]
        for valid, (indice_i, indice_j) in zip(valids, indices): 
            valid_ind = valid.nonzero().flatten() 
            valid_i = valid_ind * nq + indice_i
            valid_j = valid_ind + indice_j * nf
            valid_indices.append((valid_i, valid_j))

        idx = self._get_src_permutation_idx(valid_indices) # NOTE: use valid indices
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, valid_indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device) 
        if self.num_classes == 1: # binary referred
            target_classes[idx] = 0
        else:
            target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:,:,:-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            pass
        return losses


    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        src_boxes = outputs['pred_boxes']  
        bs, nf, nq = src_boxes.shape[:3]
        src_boxes = src_boxes.transpose(1, 2)  

        idx = self._get_src_permutation_idx(indices)
        src_boxes = src_boxes[idx]  
        src_boxes = src_boxes.flatten(0, 1)  # [b*t, 4]

        target_boxes = torch.cat([t['boxes'] for t in targets], dim=0)  # [b*t, 4]

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        
        return losses


    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        # tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"] 
        src_masks = src_masks.transpose(1, 2) 

        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list([t["masks"] for t in targets], 
                                                              size_divisibility=32, split=False).decompose()
        target_masks = target_masks.to(src_masks) 

        # downsample ground truth masks with ratio mask_out_stride
        start = int(self.mask_out_stride // 2)
        im_h, im_w = target_masks.shape[-2:]
        
        target_masks = target_masks[:, :, start::self.mask_out_stride, start::self.mask_out_stride] 
        assert target_masks.size(2) * self.mask_out_stride == im_h
        assert target_masks.size(3) * self.mask_out_stride == im_w

        src_masks = src_masks[src_idx] 
        # upsample predictions to the target size
        # src_masks = interpolate(src_masks, size=target_masks.shape[-2:], mode="bilinear", align_corners=False) 
        src_masks = src_masks.flatten(1) # [b, thw]

        target_masks = target_masks.flatten(1) # [b, thw]

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    # ====== 新增：FRM 细化框的回归损失（不做 Top-K 判别） ======
    def loss_refine(self, outputs, targets, indices, num_boxes):
        """
        直接用模型导出的细化框与 GT 做 L1 + GIoU：
          outputs['frm_best_boxes']: [b, t, 4], 归一化 (cx,cy,w,h)
          targets[i]['boxes']      : [t, 4]
          targets[i]['valid']      : [t]
        只在 valid==1 的帧上计入损失。
        """
        assert 'frm_best_boxes' in outputs, \
            "缺少 'frm_best_boxes'，请在模型 forward 填入 [b,t,4] 的细化框"

        pred = outputs['frm_best_boxes']                    # [b,t,4]
        gt_boxes = torch.stack([ti['boxes'] for ti in targets], dim=0)   # [b,t,4]
        valid = torch.stack([ti['valid'] for ti in targets], dim=0).bool()  # [b,t]

        b, t, _ = pred.shape
        B2 = b * t
        pred = pred.reshape(B2, 4)
        gt_boxes = gt_boxes.reshape(B2, 4)
        valid = valid.reshape(B2)

        if valid.any():
            pred_v = pred[valid]        # [Nv,4]
            gt_v = gt_boxes[valid]      # [Nv,4]
            print("pred_v:", pred_v)
            print("gt_v:", gt_v)

            # L1
            l1 = F.l1_loss(pred_v, gt_v, reduction='sum') / max(num_boxes, 1.0)

            # GIoU
            giou = 1.0 - torch.diag(box_ops.generalized_box_iou(
                box_ops.box_cxcywh_to_xyxy(pred_v),
                box_ops.box_cxcywh_to_xyxy(gt_v)
            ))
            giou = giou.sum() / max(num_boxes, 1.0)

            return {'loss_refine_l1': l1, 'loss_refine_giou': giou}
        else:
            z = pred.sum() * 0.0
            return {'loss_refine_l1': z, 'loss_refine_giou': z}


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
            'masks': self.loss_masks,
            # ==== 新增 ====
            'refine': self.loss_refine,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}
        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        target_valid = torch.stack([t["valid"] for t in targets], dim=0).reshape(-1) # [B, T] -> [B*T]
        num_boxes = target_valid.sum().item() 
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        
        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            loss_dict = self.get_loss(loss, outputs, targets, indices, num_boxes)
            losses.update(loss_dict)
        
        # 计算加权后的loss
        print(f"\n=== 加权后loss计算 ===")
        total_loss = 0
        for key, value in losses.items():
            if key in self.weight_dict:
                weighted_value = value * self.weight_dict[key]
                total_loss += weighted_value
                print(f"{key}: {value.item():.6f} × {self.weight_dict[key]} = {weighted_value.item():.6f}")
            else:
                print(f"{key}: {value.item():.6f} (无权重)")
        
        # # ================== λ 正则项 ==================
        # if 'frm_lambda' in outputs:
        #     lam = outputs['frm_lambda']  # [b, t, 1]
        #     lam_mean = lam.mean()
        #     λ_weight = 0.05  # 可调系数
        #     loss_gate = ((lam_mean - 0.5) ** 2) * λ_weight
        #     losses['loss_gate'] = loss_gate
        #     total_loss += loss_gate
        #     print(f"lam.mean: {lam_mean.item():.4f}, loss_gate: {loss_gate.item():.6f}")
        # # ==============================================

        print(f"总loss: {total_loss.item():.6f}")
        print("=" * 50)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            # for i, aux_outputs in enumerate(outputs['aux_outputs']):
            #     indices = self.matcher(aux_outputs, targets)
            #     for loss in self.losses:
            #         kwargs = {}
            #         if loss == 'labels':
            #             # Logging is enabled only for the last layer
            #             kwargs = {'log': False}
            #         l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
            #         l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
            #         losses.update(l_dict)
            for i, aux_outputs in enumerate(outputs['aux_outputs']): 
                indices = self.matcher(aux_outputs, targets) 
                for loss in self.losses: 
                    if loss == 'refine':
                        continue
                    kwargs = {}
                    if loss == 'labels': 
                        kwargs = {'log': False} 
                        l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs) 
                        l_dict = {k + f'_{i}': v for k, v in l_dict.items()} 
                        losses.update(l_dict)

        return losses
