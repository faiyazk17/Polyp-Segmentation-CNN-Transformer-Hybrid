#!/usr/bin/env bash
# One-command reproduction of the final-report main + ablation tables.
#
# From repo root:
#   bash scripts/reproduce_main_results.sh
#
# Options:
#   EVAL_ONLY=1 bash scripts/reproduce_main_results.sh   # score existing .pth only
#   SKIP_BASELINES=1 ...                                 # U-Net ablations only
#   EPOCHS=50 SEEDS="0 1 2" ...                          # defaults match the report
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EPOCHS="${EPOCHS:-50}"
SEEDS="${SEEDS:-0 1 2}"
EVAL_ONLY="${EVAL_ONLY:-0}"
SKIP_BASELINES="${SKIP_BASELINES:-0}"

echo "Repo root: $ROOT"
echo "Seeds: $SEEDS | Epochs: $EPOCHS | EVAL_ONLY=$EVAL_ONLY | SKIP_BASELINES=$SKIP_BASELINES"

need_data() {
  if [[ ! -d datasets/TrainDataset/images || ! -d datasets/TestDataset/ETIS-LaribPolypDB/images ]]; then
    echo "ERROR: datasets/ is incomplete. See README.md (Datasets)."
    exit 1
  fi
}

train_unet_supervised() {
  local seed="$1"
  echo "=== U-Net supervised seed ${seed} ==="
  (cd UNet && python -u train.py --seed "$seed" --epoch "$EPOCHS" --save_dir ./runs)
}

train_unet_c1() {
  local seed="$1"
  echo "=== U-Net C1 oversample seed ${seed} ==="
  (cd UNet && python -u train.py --seed "$seed" --epoch "$EPOCHS" \
    --oversample_small --small_threshold 20957 --small_weight 3.0 \
    --save_dir ./runs/oversample_c1)
}

train_unet_c2() {
  local seed="$1"
  echo "=== U-Net C2 Mean Teacher (ColonDB) seed ${seed} ==="
  (cd UNet && python -u train_mean_teacher.py --seed "$seed" --epoch "$EPOCHS" \
    --unlabeled_mode colondb --save_dir ./runs/mean_teacher)
}

train_unet_c3() {
  local seed="$1"
  echo "=== U-Net C3 Mean Teacher + MC Dropout seed ${seed} ==="
  (cd UNet && python -u train_mean_teacher.py --seed "$seed" --epoch "$EPOCHS" \
    --unlabeled_mode colondb --mc_dropout --mc_T 10 --uncertainty_drop_frac 0.5 \
    --save_dir ./runs/mean_teacher_mcd)
}

train_unet_indomain_mt() {
  local seed="$1"
  echo "=== U-Net in-domain Mean Teacher seed ${seed} ==="
  (cd UNet && python -u train_mean_teacher.py --seed "$seed" --epoch "$EPOCHS" \
    --unlabeled_mode indomain --labeled_frac 0.5 \
    --save_dir ./runs/mean_teacher_indomain)
}

train_unet_loss_reweight() {
  local seed="$1"
  echo "=== U-Net loss reweight seed ${seed} ==="
  (cd UNet && python -u train.py --seed "$seed" --epoch "$EPOCHS" \
    --loss_reweight_small --small_threshold 20957 --small_weight 3.0 \
    --save_dir ./runs/small_loss_reweight)
}

train_pranet() {
  local seed="$1"
  echo "=== PraNet seed ${seed} ==="
  if [[ ! -f PraNet/pretrained_pth/res2net50_v1b_26w_4s-3cf99910.pth ]]; then
    echo "Missing PraNet backbone. Run: bash scripts/download_backbones.sh"
    exit 1
  fi
  (cd PraNet && python -u MyTrain.py --seed "$seed" --epoch "$((EPOCHS > 20 ? 20 : EPOCHS))" \
    --train_path ../datasets/TrainDataset \
    --train_save "seed${seed}")
  mkdir -p "PraNet/runs/seed${seed}"
  cp -f "PraNet/snapshots/seed${seed}/PraNet-19.pth" "PraNet/runs/seed${seed}/PraNet-19.pth" \
    || cp -f "PraNet/snapshots/seed${seed}/PraNet-$((EPOCHS > 20 ? 19 : EPOCHS - 1)).pth" \
         "PraNet/runs/seed${seed}/PraNet-19.pth"
}

train_polyp_pvt() {
  local seed="$1"
  echo "=== Polyp-PVT seed ${seed} ==="
  if [[ ! -f Polyp-PVT/pretrained_pth/pvt_v2_b2.pth ]]; then
    echo "Missing Polyp-PVT backbone. Run: bash scripts/download_backbones.sh"
    exit 1
  fi
  mkdir -p "Polyp-PVT/runs/seed${seed}"
  (cd Polyp-PVT && python -u Train.py --seed "$seed" --epoch "$((EPOCHS > 50 ? 50 : EPOCHS))" \
    --train_path ../datasets/TrainDataset/ \
    --test_path ../datasets/TestDataset/ \
    --train_save "./runs/seed${seed}/")
}

need_data

if [[ "$EVAL_ONLY" != "1" ]]; then
  for seed in $SEEDS; do
    train_unet_supervised "$seed"
    train_unet_c1 "$seed"
    train_unet_c2 "$seed"
    train_unet_c3 "$seed"
    train_unet_indomain_mt "$seed"
    train_unet_loss_reweight "$seed"
    if [[ "$SKIP_BASELINES" != "1" ]]; then
      # Baselines use their own conda envs (see README). Skip if import fails.
      if python -c "import torch; import sys; sys.path.insert(0,'PraNet'); from lib.PraNet_Res2Net import PraNet" 2>/dev/null; then
        train_pranet "$seed"
      else
        echo "WARN: PraNet env not active. Skipping PraNet seed ${seed}."
      fi
      if python -c "import torch; import sys; sys.path.insert(0,'Polyp-PVT'); from lib.pvt import PolypPVT" 2>/dev/null; then
        train_polyp_pvt "$seed"
      else
        echo "WARN: Polyp-PVT env not active. Skipping Polyp-PVT seed ${seed}."
      fi
    fi
  done
fi

echo "=== Size-split evaluation ==="
python eval/run_all_size_split.py --eval_only_existing --seeds $SEEDS

echo "=== ETIS mean +/- std (report tables) ==="
python eval/aggregate_etis_small.py

echo "Done. Primary decision metric: ETIS-LaribPolypDB small Dice over seeds {0,1,2}."
