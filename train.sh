CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' python -m torch.distributed.launch --nproc_per_node=8  --master_port 29500 --use_env \
main.py --dataset_file rsvg --binary --with_box_refine \
--batch_size 4 --num_frames 1 --epochs 70 --lr_drop 40 --num_queries 10 \
--output_dir refcoco_dirs/DIOR_RSVG_70 --backbone swin_t_p4w7 --rsvg_path data/DIOR_RSVG_processed \
--backbone_pretrained /path/to/swin_tiny_patch4_window7_224.pth

## RSVG-HR training
# --pretrained_weights refcoco_dirs/DIOR_RSVG_70/checkpoint0069.pth