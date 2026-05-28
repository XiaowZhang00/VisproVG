# 1) DIOR-RSVG
python3 inference_rsvg.py --dataset_file dior_rsvg --num_queries 10 --with_box_refine --binary --freeze_text_encoder \
--resume refcoco_dirs/DIOR_RSVG_70/checkpoint0064.pth --backbone swin_t_p4w7 --rsvg_path data/DIOR_RSVG_processed \
--use_tta --tta_fusion_method cluster_mean --tta_threshold 0.95 --vp_category_source desc_match

# # 2) OPT-RSVG
# python3 inference_rsvg.py --dataset_file rsvg_opt --num_queries 10 --with_box_refine --binary --freeze_text_encoder \
# --resume refcoco_dirs/OPT_RSVG_70/checkpoint0064.pth --backbone swin_t_p4w7 --rsvg_path data/OPT_RSVG_processed \
# --use_tta --tta_fusion_method cluster_mean --tta_threshold 0.95 --vp_category_source desc_match

