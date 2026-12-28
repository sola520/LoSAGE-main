# LoSAGE

**Lo**w-rank adaptation of **SA**UGE: Parameter-Efficient SAM Adaptation with Directional Gradient Convolution and Cross-Gate Modulation for Edge Detection.

LoSAGE adapts the frozen SAM ViT-L encoder to edge detection with **589,824 trainable low-rank (LoRA) parameters** (rank *r* = 4, scale α/*r* = 2, injected into the QKV and attention-output projections of all 24 ViT-L blocks), plus a **2,210,591-parameter** progressive transfer network with two feature-refinement modules:

- **DGC (Directional Gradient Convolution)** — fixed Sobel responses gate horizontal, vertical, and two learned local convolutional branches;
- **CGM (Cross Gate Modulation)** — joint spatial and channel gating followed by residual refinement.

The SAM encoder weights remain **unchanged**: total trainable parameters are **2.80 M**, against a 312.3 M frozen backbone.

---

## Results on BSDS500

All scores are F-measures on the BSDS500 test set. **SS** = single-scale input; **SS-VOC** = single-scale input with additional PASCAL VOC pretraining. Baseline values are reproduced from the SAUGE paper.

### Single-output (definite output) comparison, SS

| Method | Param. (M) | ODS | OIS | AP |
|---|---:|---:|---:|---:|
| HED (2015) | – | 0.788 | 0.808 | 0.840 |
| RCF (2017) | 14.8 | 0.798 | 0.815 | – |
| CED (2017) | 21.8 | 0.803 | 0.820 | 0.871 |
| BDCN (2019) | 16.3 | 0.806 | 0.826 | 0.847 |
| LDC (2021) | – | 0.799 | 0.816 | 0.837 |
| EDTER (2022) | 468.8 | 0.824 | 0.841 | 0.880 |
| UAED (2023) | 69.2 | 0.829 | 0.847 | 0.892 |
| RankED (2024) | 114.4 | 0.824 | 0.840 | 0.895 |
| DiffusionEdge (2024) | 224.9 | 0.834 | 0.848 | 0.815 |
| EdgeSAM (2024) | 7.4 | 0.838 | 0.852 | 0.893 |
| SAUGE (2025) | 1.3 | 0.839 | 0.860 | 0.893 |
| SAUGE-L (2025) | 2.1 | 0.847 | 0.868 | 0.898 |
| **LoSAGE (ours)** | **2.8** | **0.862** | **0.884** | **0.918** |

### Single-output (definite output) comparison, SS-VOC

| Method | Param. (M) | ODS | OIS | AP |
|---|---:|---:|---:|---:|
| RCF (2017) | 14.8 | 0.806 | 0.823 | – |
| CED (2017) | 21.8 | 0.812 | 0.833 | 0.889 |
| BDCN (2019) | 16.3 | 0.820 | 0.838 | 0.888 |
| LDC (2021) | – | 0.812 | 0.826 | 0.857 |
| EDTER (2022) | 468.8 | 0.832 | 0.847 | 0.886 |
| UAED (2023) | 69.2 | 0.838 | 0.855 | 0.902 |
| RankED (2024) | 114.4 | 0.833 | 0.848 | 0.901 |
| SAUGE (2025) | 1.3 | 0.842 | 0.862 | 0.896 |
| SAUGE-L (2025) | 2.1 | 0.849 | 0.869 | 0.899 |
| **LoSAGE (ours)** | **2.8** | **0.862** | **0.886** | **0.919** |

### Multiple-granularity comparison

*M* = number of granularity candidates, interpolated with γ from one trained model (no extra parameters).

| Setting | Method | M | ODS | OIS | AP |
|---|---|---:|---:|---:|---:|
| SS | MuGE | 3 | 0.845 | 0.854 | 0.876 |
| SS | SAUGE | 3 | 0.854 | 0.865 | 0.894 |
| SS | MuGE | 11 | 0.850 | 0.856 | 0.882 |
| SS | SAUGE | 11 | 0.857 | 0.865 | 0.896 |
| **SS** | **LoSAGE (ours)** | **3** | **0.878** | **0.887** | **0.908** |
| **SS** | **LoSAGE (ours)** | **11** | **0.884** | **0.889** | **0.910** |
| SS-VOC | MuGE | 3 | 0.852 | 0.859 | 0.889 |
| SS-VOC | SAUGE | 3 | 0.857 | 0.867 | 0.900 |
| SS-VOC | MuGE | 11 | 0.855 | 0.860 | 0.894 |
| SS-VOC | SAUGE | 11 | 0.859 | 0.868 | 0.901 |
| **SS-VOC** | **LoSAGE (ours)** | **3** | **0.882** | **0.890** | **0.909** |
| **SS-VOC** | **LoSAGE (ours)** | **11** | **0.888** | **0.892** | **0.912** |

### Efficiency (RTX 4070 SUPER, 1024×1024 input, PyTorch 2.5.1 + CUDA 12.1)

| Item | Value |
|---|---:|
| Trainable parameters (LoRA + transfer network) | 2.80 M |
| Frozen SAM ViT-L backbone | 312.3 M |
| Total model size | 315.1 M |
| GPU forward pass | 510 ms (1.96 FPS) |
| Peak GPU memory (inference) | 5.7 GiB |

---

## Environment and Dependencies

Tested with **Python 3.10**, **PyTorch 2.5.1 + cu121**, **CUDA 12.1** on a single NVIDIA RTX 4070 SUPER (12 GB). Training needs ≈ 10 GB GPU memory.

### 1. Install Python dependencies

```bash
pip install torch==2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy opencv-python pillow matplotlib imageio fvcore
```

The `segment_anything` package (with the LoRA adapter) is already included in this repository — no separate installation required.

### 2. Download the SAM ViT-L checkpoint

```bash
mkdir -p segment_anything/ckpt
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth -P segment_anything/ckpt/
```

### 3. Download the BSDS500 dataset

The dataloader (`data/data_loader_granularity.py`) expects the UAED-style directory layout: image paths and ground-truth `.mat` files (`edge_gt`) listed in `train_val_all.lst` (train) and `test.lst` (test).

1. Download BSDS500 from the [Berkeley homepage](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html);
2. Convert to the UAED list+mat format following the [UAED repository](https://github.com/BarCodeReader/UAED) (same format as SAUGE);
3. Point `--dataset` to the dataset root.

---

## Quick Start

### Training (BSDS500)

Default hyperparameters (already set in the scripts): Adam, lr 1e-4, weight decay 5e-4, batch size 3, LoRA rank 4, α 8, `--use_dgc 1 --use_cgm 1`.

```bash
# SS setting: 6 epochs starting from the standard SAM ViT-L weights.
# First set the default of --use_pretrain in train_bsds.py to False
# (or pass --use_pretrain ""), then run:
python train_bsds.py --dataset /path/to/BSDS-UAED --maxepoch 6

# SS-VOC setting: first pretrain on PASCAL VOC (20 epochs, lr x0.1 every 6),
# then fine-tune on BSDS500 (20 epochs, lr x0.1 every 3).
# use_pretrain defaults to True, so no extra flag is needed:
python pretrain_voc.py --dataset /path/to/VOC
python train_bsds.py --dataset /path/to/BSDS-UAED --maxepoch 20
```

The VOC checkpoint written by `pretrain_voc.py` is loaded through `--pretrain_ckpt` (default `./ckpt/bsds/VOC/epoch-19-checkpoint.pth`).

### Inference

```bash
python demo.py --dataset /path/to/BSDS-UAED \
    --sam_ckpt ./segment_anything/ckpt/sam_vit_l_0b3195.pth \
    --model_path /path/to/checkpoint.pth --use_dgc 1 --use_cgm 1
```

### Evaluation

MATLAB is required (the standard BSDS benchmark toolbox in `eval/toolbox.badacost.public`):

```matlab
run('eval/eval_bsds.m')            % definite-output ODS / OIS / AP
run('eval/eval_bsds_muge.m')       % multiple-granularity evaluation (M = 3 / 11)
```

---

## Acknowledgments

This repository is built on [SAUGE](https://github.com/Star-xing1/SAUGE) / [UAED](https://github.com/BarCodeReader/UAED) and [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything). We thank their authors for open-sourcing the code.

## Citation

If you find this work useful, please cite:

```bibtex
@article{losage2026,
  title   = {LoSAGE: Parameter-Efficient SAM Adaptation with Directional Gradient Convolution and Cross-Gate Modulation for Edge Detection},
  author  = {Gou, Hekai and Chen, Ming},
  journal = {IEEE Access},
  year    = {2026}
}
```

