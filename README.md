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

Remote sensing visual grounding (RSVG) models commonly rely on backbones pretrained on natural image datasets. However, the inherent domain gap between natural images and remote sensing imagery significantly degrades model transferability, particularly when RSVG training samples are limited. Existing approaches primarily focus on enhancing localization accuracy through multi-scale visual–textual alignment and process each image–text pair independently, which limits their generalization capability under constrained supervision. In this work, we propose VisproVG, a novel framework that explicitly incorporates category-aware visual priors into the linguistic stream to mitigate domain shift and data scarcity. Specifically, VisproVG introduces a sample-level visual prompting mechanism that retrieves instance-level visual cues from a dynamically maintained, category-specific memory bank, which serve as stable and interpretable visual priors. To further improve semantic consistency across feature scales, we incorporate a lightweight cross-scale semantic refinement module that performs hierarchical top–down refinement. Beyond architectural design, we conduct a systematic analysis of the relationship between decoder confidence and localization accuracy. The analysis indicates that low-confidence predictions, while accounting for only a small fraction of test samples, exhibit substantially greater potential for improvement. Motivated by this observation, we introduce a confidence-guided adaptive test-time augmentation (TTA) strategy that selectively applies augmentation to uncertain samples, achieving a favorable balance between accuracy gains and computational efficiency. Extensive experiments on three RSVG benchmarks demonstrate the effectiveness of the proposed VisproVG. Notably, on the small-scale RSVG-HR dataset, VisproVG surpasses the second-best method by 5.05% meanIoU, highlighting its robustness under limited training data.

## Installation

Please refer to [docs/install.md](docs/install.md) for environment setup, dependencies, and CUDA operator compilation.

## Installation

Please refer to [install.md](install.md) for installation.

## Data Preparation

### Step 1: Download Datasets

Download the RSVG datasets and place them in the `data` directory:

- **DIOR-RSVG**: [RSVG-pytorch](https://github.com/ZhanYang-nwpu/RSVG-pytorch?tab=readme-ov-file)
- **OPT-RSVG**: [OPT-RSVG](https://github.com/like413/OPT-RSVG)
- **RSVG-HR**: [RSVG-HR (LQVG)](https://github.com/LANMNG/LQVG/tree/main/RSVG-HR)

Expected directory structure after downloading:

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

Run the preprocessing scripts from the project root. Input/output paths are configured inside each script.

**DIOR-RSVG:**
```bash
python3 preprocessdior.py
```
Creates `data/DIOR_RSVG_processed/` with processed annotations and images.

**OPT-RSVG:**
```bash
python3 preprocessopt.py
```
Creates `data/OPT_RSVG_processed/`.

**RSVG-HR:**
```bash
python3 preprocesshr.py
```
This will process the dataset and create `data/rsvg_processed/` with the processed annotations and images.

Preprocessing will:
- Split multi-object annotations into single-object samples
- Convert annotations to the required XML format

### Supported datasets

| Dataset   | `--dataset_file` | `--rsvg_path` (after preprocessing) | Input resolution |
|-----------|------------------|-------------------------------------|------------------|
| DIOR-RSVG | `dior_rsvg`      | `data/DIOR_RSVG_processed`          | 800              |
| OPT-RSVG  | `rsvg_opt`       | `data/OPT_RSVG_processed`           | 1024             |
| RSVG-HR   | `rsvg_opt`       | `data/rsvg_processed`               | 1024             |

RSVG-HR uses the same dataloader as OPT-RSVG (`rsvg_opt`) with a different `--rsvg_path`. **Training RSVG-HR requires initializing from a checkpoint trained on DIOR-RSVG** via `--pretrained_weights`.

## Get Started

### Training

For training on DIOR-RSVG dataset, run:
```bash
bash train.sh
```

Or run manually:

**DIOR-RSVG:**

```bash
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' python -m torch.distributed.launch \
  --nproc_per_node=8 --master_port 29500 --use_env \
  main.py --dataset_file dior_rsvg --binary --with_box_refine \
  --batch_size 4 --num_frames 1 --epochs 70 --lr_drop 40 --num_queries 10 \
  --output_dir refcoco_dirs/DIOR_RSVG_70 --backbone swin_t_p4w7 \
  --rsvg_path data/DIOR_RSVG_processed \
  --backbone_pretrained /path/to/swin_tiny_patch4_window7_224.pth
```

**OPT-RSVG:**

```bash
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' python -m torch.distributed.launch \
  --nproc_per_node=8 --master_port 29500 --use_env \
  main.py --dataset_file rsvg_opt --binary --with_box_refine \
  --batch_size 2 --num_frames 1 --epochs 70 --lr_drop 40 --num_queries 10 \
  --output_dir refcoco_dirs/OPT_RSVG_70 --backbone swin_t_p4w7 \
  --rsvg_path data/OPT_RSVG_processed \
  --backbone_pretrained /path/to/swin_tiny_patch4_window7_224.pth
```

**RSVG-HR** (finetune from a DIOR-RSVG checkpoint; train on DIOR first):

```bash
CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7' python -m torch.distributed.launch \
  --nproc_per_node=8 --master_port 29500 --use_env \
  main.py --dataset_file rsvg_opt --binary --with_box_refine \
  --batch_size 2 --num_frames 1 --epochs 70 --lr_drop 40 --num_queries 10 \
  --output_dir refcoco_dirs/RSVG_HR_70 --backbone swin_t_p4w7 \
  --rsvg_path data/rsvg_processed \
  --backbone_pretrained /path/to/swin_tiny_patch4_window7_224.pth \
  --pretrained_weights /path/to/refcoco_dirs/DIOR_RSVG_70/checkpoint.pth
```

### Inference

Inference with confidence-guided adaptive TTA:

```bash
bash test.sh
```

**DIOR-RSVG** example:

```bash
python3 inference_rsvg.py \
  --dataset_file dior_rsvg --num_queries 10 --with_box_refine --binary --freeze_text_encoder \
  --resume /path/to/checkpoint.pth --backbone swin_t_p4w7 \
  --rsvg_path data/DIOR_RSVG_processed \
  --use_tta --tta_fusion_method cluster_mean --tta_threshold 0.95 \
  --vp_category_source desc_match
```

**OPT-RSVG** example:

```bash
python3 inference_rsvg.py \
  --dataset_file rsvg_opt --num_queries 10 --with_box_refine --binary --freeze_text_encoder \
  --resume /path/to/checkpoint.pth --backbone swin_t_p4w7 \
  --rsvg_path data/OPT_RSVG_processed \
  --use_tta --tta_fusion_method cluster_mean --tta_threshold 0.95 \
  --vp_category_source desc_match
```

## License

This project is released under the [Apache License 2.0](LICENSE).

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
