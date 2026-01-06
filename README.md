The official implementation of VisproVG.

<div align="center">
<h1>
<b>
VisproVG: Confidence-Aware Visual Prompting for Remote Sensing Visual Grounding
</b>
</h1>


</div>


<p align="center"><img src="docs/VisproVG.png" width="800"/></p>


### Abstract

Remote sensing visual grounding (RSVG) models commonly rely on backbones pretrained on natural image datasets. However, the inherent domain gap between natural images and remote sensing imagery significantly degrades model transferability, particularly when RSVG training samples are limited. Existing approaches primarily focus on enhancing localization accuracy through multi-scale visual–textual alignment and process each image–text pair independently, which limits their generalization capability under constrained supervision. In this work, we propose VisproVG, a novel framework that explicitly incorporates category-aware visual priors into the linguistic stream to mitigate domain shift and data scarcity. Specifically, VisproVG introduces a sample-level visual prompting mechanism that retrieves instance-level visual cues from a dynamically maintained, category-specific memory bank, which serve as stable and interpretable visual priors. To further improve semantic consistency across feature scales, we incorporate a lightweight cross-scale semantic refinement module that performs hierarchical top–down refinement. Beyond architectural design, we conduct a systematic analysis of the relationship between decoder confidence and localization accuracy. The analysis indicates that low-confidence predictions, while accounting for only a small fraction of test samples, exhibit substantially greater potential for improvement. Motivated by this observation, we introduce a confidence-guided adaptive test-time augmentation (TTA) strategy that selectively applies augmentation to uncertain samples, achieving a favorable balance between accuracy gains and computational efficiency. Extensive experiments on three RSVG benchmarks demonstrate the effectiveness of the proposed VisproVG. Notably, on the small-scale RSVG-HR dataset, VisproVG surpasses the second-best method by 5.35% meanIoU, highlighting its robustness under limited training data. 



## Installation

Please refer to [install.md](install.md) for installation.

## Data Preparation

### Step 1: Download Datasets

Download the RSVG datasets and place them in the `data` directory:

- **DIOR-RSVG**: Download from [Here](https://github.com/ZhanYang-nwpu/RSVG-pytorch?tab=readme-ov-file)
- **OPT-RSVG**: Download from [Here](https://github.com/like413/OPT-RSVG)
- **RSVG-HR**: Download from [Here](https://github.com/LANMNG/LQVG/tree/main/RSVG-HR)

The expected directory structure after downloading:
```
data/
├── DIOR_RSVG/
│   ├── Annotations/
│   ├── JPEGImages/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── OPT_RSVG/
│   ├── Annotations/
│   ├── JPEGImages/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
└── rsvg/  (RSVG-HR)
    ├── images/
    └── Annotations/
        ├── rsvg_hr_train.txt
        └── rsvg_hr_test.txt
```

### Step 2: Data Preprocessing

After downloading the datasets, you need to run the preprocessing scripts to convert them into the required format:

**For DIOR-RSVG:**
```bash
python3 preprocessdior.py
```
This will process the dataset and create `data/DIOR_RSVG_processed/` with the processed annotations and images.

**For OPT-RSVG:**
```bash
python3 preprocessopt.py
```
This will process the dataset and create `data/OPT_RSVG_processed/` with the processed annotations and images.

**For RSVG-HR:**
```bash
python3 preprocesshr.py
```
This will process the dataset and create `data/rsvg_processed/` with the processed annotations and images.

**Note:** The preprocessing scripts will:
- Split multi-object annotations into single-object samples
- Convert annotations to the required XML format

## Get Started

### Training

For training on DIOR-RSVG dataset, run:
```bash
bash train.sh
```

Or manually run:
```bash
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' python -m torch.distributed.launch --nproc_per_node=8 --master_port 29500 --use_env \
main.py --dataset_file rsvg --binary --with_box_refine \
--batch_size 4 --num_frames 1 --epochs 70 --lr_drop 40 --num_queries 10 \
--output_dir refcoco_dirs/DIOR_RSVG_70 --backbone swin_t_p4w7 --rsvg_path data/DIOR_RSVG_processed \
--backbone_pretrained /path/to/swin_tiny_patch4_window7_224.pth
```

**Note for OPT-RSVG and RSVG-HR datasets:**

When training or testing on OPT-RSVG or RSVG-HR datasets, you need to modify `datasets/__init__.py` to use `rsvg_1024_opt_hr.py` instead of the default dataset file. 

### Inference

For inference with Test-Time Augmentation (TTA), run:
```bash
bash test.sh
```

Or manually run:
```bash
python3 inference_rsvg.py --dataset_file rsvg --num_queries 10 --with_box_refine --binary --freeze_text_encoder \
--resume /path/to/checkpoint.pth --backbone swin_t_p4w7 --rsvg_path data/DIOR_RSVG_processed \
--use_tta --tta_fusion_method cluster_mean --tta_threshold 0.95
```

## Acknowledgement

Our implementation is inspired by [LQVG](https://github.com/LANMNG/LQVG/tree/main).  
If you use this code or ideas, please also cite:

```bibtex
@article{lan2024language,
  title={Language query based transformer with multi-scale cross-modal alignment for visual grounding on remote sensing images},
  author={Lan, Meng and Rong, Fu and Jiao, Hongzan and Gao, Zhi and Zhang, Lefei},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2024},
  publisher={IEEE}
}
```