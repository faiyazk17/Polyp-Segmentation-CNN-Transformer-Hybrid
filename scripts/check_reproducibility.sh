#!/usr/bin/env bash
# Quick local audit against the report reproducibility checklist.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ok=0
fail=0

check() {
  local name="$1"
  shift
  if "$@"; then
    echo "[OK] $name"
    ok=$((ok + 1))
  else
    echo "[FAIL] $name"
    fail=$((fail + 1))
  fi
}

check "README one-command docs" grep -q "reproduce_main_results.sh" README.md
check "requirements.txt exists" test -f requirements.txt
check "environment.yml exists" test -f environment.yml
check "PraNet env yml exists" test -f envs/pranet.yml
check "Polyp-PVT env yml exists" test -f envs/polyp-pvt.yml
check "no absolute conda prefix in env ymls" \
  sh -c '! grep -R "^prefix:" envs/*.yml environment.yml >/dev/null 2>&1'
check "datasets TrainDataset present" test -d datasets/TrainDataset/images
check "datasets ETIS present" test -d datasets/TestDataset/ETIS-LaribPolypDB/images
check "size_bins.json present" test -f eval/size_bins.json
check "aggregate script present" test -f eval/aggregate_etis_small.py
check "UNet seed flag" grep -q "add_argument('--seed'" UNet/train.py
check "MT seed flag" grep -q "add_argument('--seed'" UNet/train_mean_teacher.py
check "PraNet seed flag" grep -q "add_argument('--seed'" PraNet/MyTrain.py
check "Polyp-PVT seed flag" grep -q "add_argument('--seed'" Polyp-PVT/Train.py
check "GitHub link in README" grep -q "github.com/faiyazk17/Polyp-Segmentation-CNN-Transformer-Hybrid" README.md

# Absolute Windows/user paths in first-party trainers/eval (ignore this checker + docs)
hits="$(grep -RInE "C:\\\\Users|/Users/[A-Za-z]" \
  UNet eval/size_split_metrics.py eval/run_all_size_split.py eval/aggregate_etis_small.py \
  eval/full_metrics.py scripts/reproduce_main_results.sh scripts/download_backbones.sh \
  requirements.txt environment.yml README.md 2>/dev/null || true)"
if [[ -n "$hits" ]]; then
  echo "[FAIL] absolute paths in first-party files:"
  echo "$hits"
  fail=$((fail + 1))
else
  echo "[OK] no hard-coded absolute user paths in first-party files"
  ok=$((ok + 1))
fi

echo
echo "Passed: $ok  Failed: $fail"
test "$fail" -eq 0
