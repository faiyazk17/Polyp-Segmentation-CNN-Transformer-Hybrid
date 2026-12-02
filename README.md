# Polyp Segmentation: CNN-Transformer Hybrid (CISC 473 P11)

Public repo: https://github.com/faiyazk17/Polyp-Segmentation-CNN-Transformer-Hybrid

Reproduces PraNet and Polyp-PVT, measures the ETIS small-polyp gap with a frozen size-split protocol, and ablates U-Net interventions (oversampling, Mean Teacher, MC Dropout filtering, in-domain Mean Teacher, loss reweighting). All reported scores are **mean ± std over seeds `{0,1,2}`**. The primary decision metric is **ETIS-LaribPolypDB small Dice**.

---

## One-command reproduction

From the repository root (Linux / WSL / Colab, after installing the U-Net env below):

```bash
bash scripts/reproduce_main_results.sh
```

That trains every U-Net report configuration for seeds `0,1,2`, scores the size-split protocol, writes `eval/week*.csv`, and prints ETIS mean ± std.

Useful variants:

```bash
# Score existing checkpoints only (no training)
EVAL_ONLY=1 bash scripts/reproduce_main_results.sh

# U-Net ablations only (skip PraNet / Polyp-PVT)
SKIP_BASELINES=1 bash scripts/reproduce_main_results.sh
```

Aggregate tables already checked into `eval/`:

```bash
python eval/aggregate_etis_small.py
```

---

## Environment setup

### U-Net + evaluation (main path)

```bash
conda env create -f environment.yml
conda activate polyp-unet
# or: pip install -r requirements.txt
```

Pinned files:

- `environment.yml` / `requirements.txt` — U-Net + size-split eval
- `envs/pranet.yml` / `envs/pranet-requirements.txt` — PraNet (Python 3.6)
- `envs/polyp-pvt.yml` / `envs/polyp-pvt-requirements.txt` — Polyp-PVT (Python 3.8)

```bash
conda env create -f envs/pranet.yml
conda env create -f envs/polyp-pvt.yml
```

---

## Datasets

The PraNet-style split is already under `datasets/` in this repository:

| Path | Contents |
|------|----------|
| `datasets/TrainDataset/` | 900 Kvasir + 550 CVC-ClinicDB (1450 images/masks) |
| `datasets/TestDataset/Kvasir` | 100 |
| `datasets/TestDataset/CVC-ClinicDB` | 62 |
| `datasets/TestDataset/CVC-300` | 60 |
| `datasets/TestDataset/CVC-ColonDB` | 380 |
| `datasets/TestDataset/ETIS-LaribPolypDB` | 196 |

If you need to re-download the same layout, use the official PraNet Google Drive archives (TrainDataset ~400 MB, TestDataset ~327 MB) from [DengPingFan/PraNet](https://github.com/DengPingFan/PraNet) and extract them to `datasets/TrainDataset` and `datasets/TestDataset` (relative paths only; no absolute machine paths).

Size-split threshold (train median foreground area) is frozen in `eval/size_bins.json` as `T = 20957`.

---

## Random seeds

Every training entry point accepts `--seed` and fixes `random`, NumPy, and PyTorch (including `cudnn.deterministic=True`):

- `UNet/train.py`
- `UNet/train_mean_teacher.py`
- `PraNet/MyTrain.py`
- `Polyp-PVT/Train.py`

Report protocol: independent runs with seeds **0, 1, and 2**. Tables report mean ± sample std over those three runs.

---

## Train from scratch (matches the report)

All paths below are relative to the repo root. Run U-Net commands from `UNet/` or use the one-command script.

| Config | Command (per seed `S` in 0,1,2) | Checkpoint |
|--------|----------------------------------|------------|
| Supervised U-Net | `python train.py --seed S --epoch 50 --save_dir ./runs` | `UNet/runs/seedS/UNet_best.pth` |
| C1 oversample 3:1 | `python train.py --seed S --epoch 50 --oversample_small --small_threshold 20957 --small_weight 3 --save_dir ./runs/oversample_c1` | `UNet/runs/oversample_c1/seedS/UNet_best.pth` |
| C2 Mean Teacher (ColonDB) | `python train_mean_teacher.py --seed S --epoch 50 --unlabeled_mode colondb --save_dir ./runs/mean_teacher` | `UNet/runs/mean_teacher/seedS/UNet_best.pth` |
| C3 MT + MC Dropout | `python train_mean_teacher.py --seed S --epoch 50 --unlabeled_mode colondb --mc_dropout --save_dir ./runs/mean_teacher_mcd` | `UNet/runs/mean_teacher_mcd/seedS/UNet_best.pth` |
| In-domain MT 50/50 | `python train_mean_teacher.py --seed S --epoch 50 --unlabeled_mode indomain --labeled_frac 0.5 --save_dir ./runs/mean_teacher_indomain` | `UNet/runs/mean_teacher_indomain/seedS/UNet_best.pth` |
| Loss reweight 3× | `python train.py --seed S --epoch 50 --loss_reweight_small --small_threshold 20957 --small_weight 3 --save_dir ./runs/small_loss_reweight` | `UNet/runs/small_loss_reweight/seedS/UNet_best.pth` |

U-Net hyperparameters (report): AdamW `lr=1e-4`, weight decay `1e-4`, batch 16, input 352, multi-scale `{0.75,1.0,1.25}`, clip 0.5, 50 epochs. Checkpoint selection uses in-domain mean Dice on Kvasir + CVC-ClinicDB.

### PraNet / Polyp-PVT baselines

```bash
bash scripts/download_backbones.sh   # Res2Net + PVT-v2-B2 into pretrained_pth/
```

```bash
# PraNet (activate pranet env). Epoch index 19 -> PraNet-19.pth
cd PraNet
python MyTrain.py --seed S --train_path ../datasets/TrainDataset --train_save seedS
mkdir -p runs/seedS
cp snapshots/seedS/PraNet-19.pth runs/seedS/PraNet-19.pth

# Polyp-PVT (activate polyp-pvt env)
cd Polyp-PVT
python Train.py --seed S --train_path ../datasets/TrainDataset/ \
  --test_path ../datasets/TestDataset/ --train_save ./runs/seedS/
```

Legacy smoke tests: `bash scripts/run_pranet.sh` and `bash scripts/run_polyp_pvt.sh` (require weights already placed).

---

## Checkpoints and inference

Trained `.pth` files are **not** committed (see `.gitignore`). Reproduce them with `bash scripts/reproduce_main_results.sh`, or place weights at the paths in the table above.

Inference / metrics from repo root:

```bash
python eval/size_split_metrics.py --model unet --pth UNet/runs/seed0/UNet_best.pth
python eval/run_all_size_split.py --eval_only_existing
python eval/aggregate_etis_small.py
```

U-Net EfficientNet-B0 ImageNet encoder weights download automatically the first time you train. PraNet Res2Net and Polyp-PVT PVT backbones come from `scripts/download_backbones.sh` (see also empty placeholders under `*/pretrained_pth/Readme.md`).

Optional local archive `qual_weights.tar.gz` (gitignored) packs qualitative-figure weights used for `eval/make_report_qual_grid.py`.

---

## Paths

Scripts use **relative** paths only (`datasets/...`, `UNet/runs/...`, `../datasets/...` when launched from a model folder). There are no hard-coded absolute user paths in project Python entry points. Conda `prefix:` lines were removed from exported env YAMLs so environments create portably.

---

## Repository layout

```
datasets/          TrainDataset + TestDataset (committed)
UNet/              EfficientNet-B0 U-Net + Mean Teacher trainers
PraNet/            Official PraNet code (seeded)
Polyp-PVT/         Official Polyp-PVT code (seeded)
eval/              Size-split metrics, CSVs, figure scripts
envs/              PraNet / Polyp-PVT conda pins
scripts/           reproduce_main_results.sh, download_backbones.sh
report/            Final report LaTeX + figures
requirements.txt   U-Net / eval pip pins
environment.yml    U-Net / eval conda env
```

---

## Reproducibility checklist map

| Checklist item | Where it is satisfied |
|----------------|----------------------|
| One-command main results | `bash scripts/reproduce_main_results.sh` (documented above) |
| Dependency versions | `requirements.txt`, `environment.yml`, `envs/*.yml` |
| Fixed seeds | `--seed` + deterministic CuDNN in all trainers; seeds `{0,1,2}` |
| mean ± std over ≥3 runs | `eval/aggregate_etis_small.py` + report tables |
| Public GitHub link | https://github.com/faiyazk17/Polyp-Segmentation-CNN-Transformer-Hybrid (also in report header) |
| No hard-coded absolute paths | relative defaults throughout; env YAML prefixes removed |
| Datasets documented / present | `datasets/` in repo + download notes above |
| Checkpoints or retrain instructions | paths + one-command retrain in this README |
