import argparse
import json
import random
import time
from pathlib import Path
import pickle
import csv

import numpy as np
import torch

import util.misc as utils
from util.misc import AverageMeter
from models import build_model
import torchvision.transforms as T
import matplotlib.pyplot as plt
import os
from PIL import Image, ImageDraw, ImageFont
from datasets import build_dataset, get_make_tta_transforms
import opts
from torch.utils.data import DataLoader

from tools.colormap import colormap

# os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

# colormap
color_list = colormap()
color_list = color_list.astype('uint8').tolist()

Visualize_bbox = False #False #True
save_visualize_path_prefix = "test_output"
version = "test"
save_results = True  # Whether to save results
save_results_path = "inference_results"  # Path to save results



def populate_prompt_memory_from_train(model, args):
    """Populate the model's internal PromptMemory with training set (full image retrieval + RoI prompts).
    Only traverse a small number of batches to obtain a usable prompt library.
    """
    device = args.device
    model.eval()
    try:
        build_bs = getattr(args, 'prompt_build_bs', 4)
        max_batches = getattr(args, 'prompt_build_max_batches', 1000)
    except Exception:
        build_bs, max_batches = 4, 1000

    # Use training set with collate_fn for direct model input
    train_dataset = build_dataset(args.dataset_file, image_set='train', args=args)
    train_loader = DataLoader(train_dataset, batch_size=build_bs, shuffle=False,
                              num_workers=4, pin_memory=True, collate_fn=utils.collate_fn)

    processed = 0
    for batch in train_loader:
        imgs, targets = batch
        # Move to GPU (NestedTensor has built-in to method)
        imgs = imgs.to(device)
        targets = utils.targets_to(targets, device)
        captions = [t.get('caption', '') for t in targets]
        for t in targets:
            if 'size' not in t and 'orig_size' in t:
                t['size'] = t['orig_size']
        with torch.no_grad():
            model(imgs, captions, targets)  # Forward pass automatically writes to PromptMemory at the end
        processed += 1
        if processed % 20 == 0:
            print(f"[PromptBuild] processed batches: {processed}", flush=True)
        if processed >= max_batches:
            break
    print(f"[PromptBuild] done. processed={processed} batches.", flush=True)


def main(args):
    args.masks = False
    # args.batch_size == 1
    print("Inference only supports for batch size = 1")

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if args.visualize:
        if not os.path.exists(save_visualize_path_prefix):
            os.makedirs(save_visualize_path_prefix)
    
    # Create directory to save results
    if save_results:
        if not os.path.exists(save_results_path):
            os.makedirs(save_results_path)

    test_dataset = build_dataset(args.dataset_file, image_set='test', args=args)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             pin_memory=True, drop_last=True, num_workers=4)

    # model
    model, criterion, _ = build_model(args)
    device = args.device
    model.to(device)

    # model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model'], strict=False)
        unexpected_keys = [k for k in unexpected_keys if not (k.endswith('total_params') or k.endswith('total_ops'))]
        if len(missing_keys) > 0:
            print('Missing Keys: {}'.format(missing_keys))
        if len(unexpected_keys) > 0:
            print('Unexpected Keys: {}'.format(unexpected_keys))
    else:
        raise ValueError('Please specify the checkpoint for inference.')

    # Optional: Build visual prompt memory from training set for retrieval
    build_from_train = getattr(args, 'prompt_build_from_train', True)
    if build_from_train:
        populate_prompt_memory_from_train(model, args)

    # start inference
    evaluate(test_loader, model, args)

def evaluate(test_loader, model, args):
    batch_time = AverageMeter()
    acc5 = AverageMeter()
    acc6 = AverageMeter()
    acc7 = AverageMeter()
    acc8 = AverageMeter()
    acc9 = AverageMeter()
    meanIoU = AverageMeter()
    inter_area = AverageMeter()
    union_area = AverageMeter()

    device = args.device
    model.eval()

    img_list = []
    count=0
    
    # Initialize list to save results
    if save_results:
        results_data = []
    
    # If TTA is enabled, prepare TTA transforms
    tta_threshold = getattr(args, 'tta_threshold', 0.95)
    if hasattr(args, 'use_tta') and args.use_tta:
        tta_transforms = get_make_tta_transforms(args.dataset_file)()
        print(f"Adaptive TTA enabled with {len(tta_transforms)} augmentations")
        print(f"TTA will be used only when initial max_score < {tta_threshold}")
    else:
        tta_transforms = None
    
    end = time.time()  # Initialize time before loop starts
    for batch_idx, (img, targets, dw, dh, img_path, ratio) in enumerate(test_loader):
        batch_start_time = time.time()  # Record batch start time (including data loading)
        h_resize, w_resize = img.shape[ -2:]
        captions = targets["caption"]
        orig_img_path = img_path[0] if isinstance(img_path, (list, tuple)) else img_path
        
        # First perform normal inference to get max_score
        img_normal = img.to(device)
        size = torch.as_tensor([int(h_resize), int(w_resize)]).to(device)
        target = {"size": size}
        if "category" in targets:
            cat = targets["category"]
            if isinstance(cat, torch.Tensor):
                target["category"] = cat
            else:
                target["category"] = torch.as_tensor([cat], dtype=torch.long, device=device)
        
        with torch.no_grad():
            outputs = model(img_normal, captions, [target])
        
        # Extract results from first inference
        pred_logits = outputs["pred_logits"][0]
        pred_bbox_normal = outputs["pred_boxes"][0]
        pred_score = pred_logits.sigmoid()
        pred_score = pred_score.squeeze(0)
        max_score, _ = pred_score.max(-1)
        _, max_ind = max_score.max(-1)
        initial_max_score = max_score[max_ind].item()
        
        use_tta = (tta_transforms is not None) and (initial_max_score < tta_threshold)
        
        if use_tta:
            # Perform TTA inference
            # Load original image
            orig_img = Image.open(orig_img_path).convert('RGB')
            orig_w, orig_h = orig_img.size
            
            # Prepare target for TTA transform
            tta_target = {
                "dataset_name": "RSVG",
                "boxes": targets["boxes"].squeeze(0).clone(),  # [1, 4] -> [4]
                "labels": torch.tensor([1]),
                "caption": captions[0] if isinstance(captions, (list, tuple)) else captions,
                "valid": torch.tensor([1]),
                "orig_size": torch.as_tensor([orig_h, orig_w]),
                "size": torch.as_tensor([orig_h, orig_w])
            }
            
            # Collect all TTA predictions
            all_tta_bboxes = []
            all_tta_scores = []
            is_flipped_list = []
            
            for tta_idx, tta_transform in enumerate(tta_transforms):
                # TTA does not include flipping, so is_flipped is always False
                is_flipped = False
                
                # Apply TTA transform
                tta_img, tta_target_transformed = tta_transform(orig_img.copy(), tta_target.copy())
                # Ensure format matches dataset return format: [T=1, C, H, W]
                tta_img = tta_img.unsqueeze(0).to(device)  # [1, 3, H, W] = [T=1, C, H, W]
                
                # Get transformed dimensions
                tta_h, tta_w = tta_img.shape[-2:]
                tta_size = torch.as_tensor([int(tta_h), int(tta_w)]).to(device)
                tta_target_for_model = {"size": tta_size}
                
                # Targets passed to model need to include category to enable retrieval-based visual prompt
                if "category" in targets:
                    cat = targets["category"]
                    if isinstance(cat, torch.Tensor):
                        tta_target_for_model["category"] = cat
                    else:
                        tta_target_for_model["category"] = torch.as_tensor([cat], dtype=torch.long, device=device)
                
                # Inference
                # Model expects input format: nested_tensor_from_videos_list expects a list, each element is [T, C, H, W]
                # Wrap single tensor in a list to match data loader batch format
                with torch.no_grad():
                    tta_outputs = model([tta_img], captions, [tta_target_for_model])
                
                # Extract predictions
                tta_pred_logits = tta_outputs["pred_logits"][0]
                tta_pred_bbox = tta_outputs["pred_boxes"][0]
                tta_pred_score = tta_pred_logits.sigmoid()
                tta_pred_score = tta_pred_score.squeeze(0)
                max_score, _ = tta_pred_score.max(-1)
                _, max_ind = max_score.max(-1)
                tta_pred_bbox = tta_pred_bbox[0, max_ind]  # [xc,yc, w_b, h_b]
                
                tta_pred_bbox_xyxy = rescale_bboxes(tta_pred_bbox.detach(), (tta_w, tta_h)).numpy()
                
                scale_w = orig_w / tta_w
                scale_h = orig_h / tta_h
                
                # Convert coordinates (no flipping, just scale)
                tta_pred_bbox_orig = tta_pred_bbox_xyxy.copy()
                tta_pred_bbox_orig[0] *= scale_w
                tta_pred_bbox_orig[1] *= scale_h
                tta_pred_bbox_orig[2] *= scale_w
                tta_pred_bbox_orig[3] *= scale_h
                
                tta_final_score = max_score[max_ind].item()
                all_tta_bboxes.append(tta_pred_bbox_orig)
                all_tta_scores.append(tta_final_score)
                is_flipped_list.append(is_flipped)
            
            # Collect detailed information for each TTA augmentation (for saving results)
            tta_augmentation_details = []
            for tta_idx, (tta_bbox, tta_score) in enumerate(zip(all_tta_bboxes, all_tta_scores)):
                tta_augmentation_details.append({
                    'tta_idx': tta_idx,
                    'tta_bbox': tta_bbox.tolist() if isinstance(tta_bbox, np.ndarray) else tta_bbox,
                    'tta_score': float(tta_score),
                    'tta_max_score': float(tta_score)  # max score is the final selected score
                })
            
            # Aggregate TTA results
            fusion_method = getattr(args, 'tta_fusion_method', 'cluster_mean')
            pred_bbox, aggregated_score = aggregate_tta_predictions(
                all_tta_bboxes, all_tta_scores, is_flipped_list, method=fusion_method
            )
            pred_bbox = pred_bbox if pred_bbox is not None else all_tta_bboxes[0]
            
            target_bbox = rescale_bboxes(targets["boxes"].squeeze(), (w_resize, h_resize)).numpy()
            target_bbox[0] = (target_bbox[0] - dw) / ratio
            target_bbox[1] = (target_bbox[1] - dh) / ratio
            target_bbox[2] = (target_bbox[2] - dw) / ratio
            target_bbox[3] = (target_bbox[3] - dh) / ratio
            
            max_ind = torch.tensor(0)  # For subsequent code compatibility
            pred_score_for_save = torch.tensor([[aggregated_score]])  # For saving results
            
        else:
            # Without TTA, directly use results from first inference
            pred_bbox_normal_selected = pred_bbox_normal[0, max_ind]  # [xc,yc, w_b, h_b]
            
            # xywh2xyxy
            pred_bbox = rescale_bboxes(pred_bbox_normal_selected.detach(), (w_resize, h_resize)).numpy()
            target_bbox = rescale_bboxes(targets["boxes"].squeeze(), (w_resize, h_resize)).numpy()

            # ratio = float(ratio)
            # x1, x2 = pred_bbox[0], pred_bbox[2]
            pred_bbox[0], pred_bbox[2] = (pred_bbox[0] - dw) / ratio, (pred_bbox[2] - dw) / ratio
            pred_bbox[1], pred_bbox[3] = (pred_bbox[1] - dh) / ratio, (pred_bbox[3] - dh) / ratio
            target_bbox[0], target_bbox[2] = (target_bbox[0] - dw) / ratio, (target_bbox[2] - dw) / ratio
            target_bbox[1], target_bbox[3] = (target_bbox[1] - dh) / ratio, (target_bbox[3] - dh) / ratio

            # For non-TTA, pred_score needs to be saved
            pred_score_for_save = pred_score
            # Initialize TTA-related variables (for compatibility when saving results)
            all_tta_bboxes = []
            all_tta_scores = []
            tta_augmentation_details = []
            aggregated_score = initial_max_score
            fusion_method = None

        if Visualize_bbox:
                source_img = Image.open(img_path[0]).convert('RGB')  # PIL image

                draw = ImageDraw.Draw(source_img)
                draw_boxes = pred_bbox.tolist()

                # draw boxes
                xmin, ymin, xmax, ymax = draw_boxes[0:4]

                # draw_boxes_gt = target_bbox.tolist()
                # xmin_gt, ymin_gt, xmax_gt, ymax_gt = draw_boxes_gt[0:4]

                draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=tuple(color_list[9]), width=2)
                # draw.rectangle(((xmin_gt, ymin_gt), (xmax_gt, ymax_gt)), outline=tuple(color_list[9]), width=2)
                # fontStyle = ImageFont.truetype("SimHei.ttf", 30)
                # draw.text((20, 20), captions[0], (200, 0, 0), font=fontStyle)
                # save
                save_visualize_path_dir = os.path.join(save_visualize_path_prefix, version)
                if not os.path.exists(save_visualize_path_dir):
                    os.makedirs(save_visualize_path_dir)
                img_name = img_path[0].split('/')[-1]
                if img_name not in img_list:
                    img_list.append(img_name)
                else:
                    count += 1
                    img_name = str(count) + '_' + img_name
                save_visualize_path = os.path.join(save_visualize_path_dir, img_name)
                source_img.save(save_visualize_path)

        # box iou
        iou, interArea, unionArea = bbox_iou(pred_bbox, target_bbox)
        cumInterArea = np.sum(np.array(interArea.data.numpy()))
        cumUnionArea = np.sum(np.array(unionArea.data.numpy()))
        # accuracy
        accu5 = np.sum(np.array((iou.data.numpy() > 0.5), dtype=float)) / 1
        accu6 = np.sum(np.array((iou.data.numpy() > 0.6), dtype=float)) / 1
        accu7 = np.sum(np.array((iou.data.numpy() > 0.7), dtype=float)) / 1
        accu8 = np.sum(np.array((iou.data.numpy() > 0.8), dtype=float)) / 1
        accu9 = np.sum(np.array((iou.data.numpy() > 0.9), dtype=float)) / 1
        
        # Save result data
        if save_results:
            if use_tta:
                # TTA mode: Save aggregated results and detailed information for each TTA augmentation
                all_pred_bboxes = [pred_bbox.tolist()]
                all_pred_scores = [[aggregated_score]]
                
                # Save detailed information for each TTA augmentation
                tta_details = []
                for tta_idx, (tta_bbox, tta_score) in enumerate(zip(all_tta_bboxes, all_tta_scores)):
                    tta_details.append({
                        'tta_idx': tta_idx,
                        'tta_bbox': tta_bbox.tolist() if isinstance(tta_bbox, np.ndarray) else tta_bbox,
                        'tta_score': float(tta_score)
                    })
            else:
                # Get all prediction results (for all_pred_bboxes and all_pred_scores)
                all_pred_bboxes = []
                all_pred_scores = []
                
                # Get prediction results for all queries
                pred_bboxes_all = outputs["pred_boxes"][0]  # [q, 4]
                pred_scores_all = pred_score_for_save if 'pred_score_for_save' in locals() else pred_score  # [q, k]
                
                # Convert all predicted bounding boxes to original coordinates
                try:
                    # Ensure we have correct tensor shape
                    if pred_bboxes_all.dim() > 2:
                        pred_bboxes_all = pred_bboxes_all.squeeze()
                    if pred_scores_all.dim() > 2:
                        pred_scores_all = pred_scores_all.squeeze()
                    
                    for i in range(pred_bboxes_all.shape[0]):
                        # Directly use numpy conversion to avoid tensor shape issues
                        bbox_np = pred_bboxes_all[i].detach().cpu().numpy()
                        
                        # If numpy array is not 1D or length is not 4, take first 4 elements
                        if bbox_np.size != 4:
                            bbox_np = bbox_np.flatten()[:4]
                        
                        # Manually convert coordinate format (cx, cy, w, h) -> (x1, y1, x2, y2)
                        cx, cy, w, h = bbox_np
                        x1 = (cx - 0.5 * w) * w_resize
                        y1 = (cy - 0.5 * h) * h_resize
                        x2 = (cx + 0.5 * w) * w_resize
                        y2 = (cy + 0.5 * h) * h_resize
                        
                        # Apply coordinate transformation
                        x1, x2 = (x1 - dw) / ratio, (x2 - dw) / ratio
                        y1, y2 = (y1 - dh) / ratio, (y2 - dh) / ratio
                        
                        # Ensure all values are Python native types
                        bbox_result = [float(x1), float(y1), float(x2), float(y2)]
                        all_pred_bboxes.append(bbox_result)
                        all_pred_scores.append(pred_scores_all[i].cpu().numpy().tolist())
                        
                except Exception as e:
                    print(f"Warning: Error processing all predictions: {e}")
                    import traceback
                    traceback.print_exc()
                    # If processing all predictions fails, at least save the best prediction
                    all_pred_bboxes = [pred_bbox.tolist()]
                    if use_tta:
                        all_pred_scores = [[aggregated_score]]
                    else:
                        if isinstance(pred_score_for_save, torch.Tensor):
                            all_pred_scores = [pred_score_for_save[max_ind].cpu().numpy().tolist()]
                        else:
                            all_pred_scores = [pred_score_for_save]
            
            # Determine pred_score value
            if use_tta:
                pred_score_value = [[aggregated_score]]
            else:
                if isinstance(pred_score_for_save, torch.Tensor):
                    pred_score_value = pred_score_for_save[max_ind].cpu().numpy().tolist()
                else:
                    pred_score_value = pred_score_for_save
            
            result_item = {
                'iou': float(iou.item()),
                'image_path': str(img_path[0]),
                'captions': [str(captions[0])],
                'pred_bbox': [pred_bbox.tolist()],
                'pred_score': pred_score_value,
                'gt_bbox': [target_bbox.tolist()],
                'all_pred_bboxes': all_pred_bboxes,
                'all_pred_scores': all_pred_scores,
                'best_idx': int(max_ind.item() if isinstance(max_ind, torch.Tensor) else max_ind),
                'used_tta': use_tta, 
                'initial_max_score': float(initial_max_score)
            }
            
            # If in TTA mode, add detailed information for each TTA augmentation
            if use_tta:
                # Add aggregation information
                result_item['tta_aggregated_bbox'] = [pred_bbox.tolist()]
                result_item['tta_aggregated_score'] = float(aggregated_score)
                result_item['tta_fusion_method'] = fusion_method
                result_item['tta_num_augmentations'] = len(tta_transforms)
                
                # Add detailed information for each TTA augmentation (max score and corresponding bbox)
                for tta_detail in tta_augmentation_details:
                    tta_idx = tta_detail['tta_idx']
                    result_item[f'tta_{tta_idx}_max_score'] = tta_detail['tta_max_score']
                    result_item[f'tta_{tta_idx}_bbox'] = tta_detail['tta_bbox']
                
                # Find the highest score among all TTA augmentations
                max_tta_idx = np.argmax(all_tta_scores)
                result_item['tta_best_aug_idx'] = int(max_tta_idx)
                result_item['tta_best_aug_max_score'] = float(all_tta_scores[max_tta_idx])
                result_item['tta_best_aug_bbox'] = all_tta_bboxes[max_tta_idx].tolist() if isinstance(all_tta_bboxes[max_tta_idx], np.ndarray) else all_tta_bboxes[max_tta_idx]
            results_data.append(result_item)

        # metrics  7
        meanIoU.update(torch.mean(iou).item(), img.size(0))
        inter_area.update(cumInterArea)
        union_area.update(cumUnionArea)
        acc5.update(accu5, img.size(0))
        acc6.update(accu6, img.size(0))
        acc7.update(accu7, img.size(0))
        acc8.update(accu8, img.size(0))
        acc9.update(accu9, img.size(0))

        # Measure elapsed time (total time including data loading and inference)
        batch_elapsed = time.time() - batch_start_time
        batch_time.update(batch_elapsed)

        if batch_idx % 50 == 0:
            print_str = '[{0}/{1}]\t' \
                        'Time {batch_time.avg:.3f}\t' \
                        'acc@0.5: {acc5.avg:.4f}\t' \
                        'acc@0.6: {acc6.avg:.4f}\t' \
                        'acc@0.7: {acc7.avg:.4f}\t' \
                        'acc@0.8: {acc8.avg:.4f}\t' \
                        'acc@0.9: {acc9.avg:.4f}\t' \
                        'meanIoU: {meanIoU.avg:.4f}\t' \
                        'cumuIoU: {cumuIoU:.4f}\t' \
                .format( \
                batch_idx, len(test_loader), batch_time=batch_time, \
                acc5=acc5, acc6=acc6, acc7=acc7, acc8=acc8, acc9=acc9, \
                meanIoU=meanIoU, cumuIoU=inter_area.sum / union_area.sum)
            print(print_str)
            # logging.info(print_str)
    final_str = 'acc@0.5: {acc5.avg:.4f}\t' 'acc@0.6: {acc6.avg:.4f}\t' 'acc@0.7: {acc7.avg:.4f}\t' \
                'acc@0.8: {acc8.avg:.4f}\t' 'acc@0.9: {acc9.avg:.4f}\t' \
                'meanIoU: {meanIoU.avg:.4f}\t' 'cumuIoU: {cumuIoU:.4f}\t' \
        .format(acc5=acc5, acc6=acc6, acc7=acc7, acc8=acc8, acc9=acc9, \
                meanIoU=meanIoU, cumuIoU=inter_area.sum / union_area.sum)
    print(final_str)
    print(version)
    
    # Save results to file
    if save_results:
        # Save as CSV format
        csv_save_path = os.path.join(save_results_path, f"inference_results.csv")
        with open(csv_save_path, 'w', newline='', encoding='utf-8') as f:
            if results_data:
                all_keys = list(results_data[0].keys())
                for row in results_data[1:]:
                    for k in row.keys():
                        if k not in all_keys:
                            all_keys.append(k)
                writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
                writer.writeheader()
                for row in results_data:
                    # Convert list to string format to match CSV example
                    csv_row = {}
                    for key, value in row.items():
                        if isinstance(value, list):
                            csv_row[key] = str(value)
                        else:
                            csv_row[key] = value
                    writer.writerow(csv_row)
        print(f"CSV results saved to: {csv_save_path}")
        
        # Save as JSON format
        json_save_path = os.path.join(save_results_path, f"inference_results_{version}.json")
        with open(json_save_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        print(f"JSON results saved to: {json_save_path}")
        
        # Save as pickle format (preserve original format of numpy arrays)
        pickle_save_path = os.path.join(save_results_path, f"inference_results_{version}.pkl")
        with open(pickle_save_path, 'wb') as f:
            pickle.dump(results_data, f)
        print(f"Pickle results saved to: {pickle_save_path}")
        
        # Save statistics
        stats = {
            'total_samples': len(results_data),
            'mean_iou': meanIoU.avg,
            'acc_0.5': acc5.avg,
            'acc_0.6': acc6.avg,
            'acc_0.7': acc7.avg,
            'acc_0.8': acc8.avg,
            'acc_0.9': acc9.avg,
            'cumulative_iou': inter_area.sum / union_area.sum
        }
        stats_save_path = os.path.join(save_results_path, f"inference_stats_{version}.json")
        with open(stats_save_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"Statistics saved to: {stats_save_path}")

def bbox_iou(box1, box2):
    """
    Returns the IoU of two bounding boxes
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = torch.tensor(box1[0]), torch.tensor(box1[1]), torch.tensor(box1[2]), torch.tensor(box1[3])
    b2_x1, b2_y1, b2_x2, b2_y2 = torch.tensor(box2[0]), torch.tensor(box2[1]), torch.tensor(box2[2]), torch.tensor(box2[3])

    inter_rect_x1 = torch.max(b1_x1, b2_x1)
    inter_rect_y1 = torch.max(b1_y1, b2_y1)
    inter_rect_x2 = torch.min(b1_x2, b2_x2)
    inter_rect_y2 = torch.min(b1_y2, b2_y2)
    # Intersection area
    inter_area = torch.clamp(inter_rect_x2 - inter_rect_x1, 0) * torch.clamp(inter_rect_y2 - inter_rect_y1, 0)
    # Union Area
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = b1_area + b2_area - inter_area

    return (inter_area + 1e-6) / (union_area + 1e-6), inter_area, union_area

# visuaize functions
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(0)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=0)


def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b.cpu() * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b


def compute_bbox_iou(bbox1, bbox2):
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]"""
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area

def cluster_bboxes_by_iou(bboxes, iou_threshold=0.5):
    """
    Cluster bboxes based on IoU similarity using greedy approach
    
    Args:
        bboxes: numpy array of shape [N, 4] with [x1, y1, x2, y2]
        iou_threshold: IoU threshold for clustering (default: 0.5)
    
    Returns:
        clusters: list of lists, each inner list contains indices of bboxes in the same cluster
    """
    n = len(bboxes)
    clusters = []
    assigned = [False] * n
    
    for i in range(n):
        if assigned[i]:
            continue
        
        cluster = [i]
        assigned[i] = True
        
        for j in range(i + 1, n):
            if assigned[j]:
                continue
            
            iou = compute_bbox_iou(bboxes[i], bboxes[j])
            if iou >= iou_threshold:
                cluster.append(j)
                assigned[j] = True
        
        clusters.append(cluster)
    
    return clusters

def aggregate_tta_predictions(all_pred_bboxes, all_pred_scores, is_flipped_list, method='cluster_mean'):
    """
    Aggregate multiple TTA prediction results using clustering + averaging
    
    Args:
        all_pred_bboxes: list of [x1, y1, x2, y2] in original image coordinate space
        all_pred_scores: list of scores (confidence score for each prediction)
        is_flipped_list: list of bool, indicating whether each prediction is from flipped image (currently unused, kept for compatibility)
        method: str, fusion method (only 'cluster_mean' is supported)
            - 'cluster_mean': cluster bboxes by IoU, then average bboxes and scores in the largest cluster
    
    Returns:
        aggregated_bbox: [x1, y1, x2, y2] aggregated bounding box
        aggregated_score: float aggregated score
    """
    if len(all_pred_bboxes) == 0:
        return None, 0.0
    
    # Convert to numpy array
    all_pred_bboxes = np.array(all_pred_bboxes)
    all_pred_scores = np.array(all_pred_scores)
    
    # Cluster bboxes by IoU
    clusters = cluster_bboxes_by_iou(all_pred_bboxes, iou_threshold=0.5)
    
    # Find the largest cluster
    largest_cluster = max(clusters, key=len)
    
    # Average bboxes and scores in the largest cluster
    cluster_bboxes = all_pred_bboxes[largest_cluster]
    cluster_scores = all_pred_scores[largest_cluster]
    
    aggregated_bbox = np.mean(cluster_bboxes, axis=0)
    aggregated_score = np.mean(cluster_scores)
    
    return aggregated_bbox, aggregated_score

if __name__ == '__main__':
    parser = argparse.ArgumentParser('Refer_RSVG inference script', parents=[opts.get_args_parser()])
    parser.add_argument('--tta_threshold', type=float, default=0.95,
                        help='Threshold for initial max_score to trigger TTA (default: 0.95)')
    args = parser.parse_args()
    main(args)