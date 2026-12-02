#!/usr/bin/env bash
# Download ImageNet backbone weights needed before training PraNet / Polyp-PVT.
# Requires: pip install gdown
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p PraNet/pretrained_pth Polyp-PVT/pretrained_pth

# Res2Net-50 for PraNet (Fan et al. Google Drive link from PraNet README)
if [[ ! -f PraNet/pretrained_pth/res2net50_v1b_26w_4s-3cf99910.pth ]]; then
  echo "Downloading Res2Net backbone for PraNet..."
  gdown --id 1FjXh_YG1hLGPPM6j-c8UxHcIWtzGGau5 \
    -O PraNet/pretrained_pth/res2net50_v1b_26w_4s-3cf99910.pth
else
  echo "PraNet Res2Net backbone already present."
fi

# PVT-v2-B2 for Polyp-PVT (official Drive folder in Polyp-PVT README)
if [[ ! -f Polyp-PVT/pretrained_pth/pvt_v2_b2.pth ]]; then
  echo "Downloading PVT-v2-B2 backbone folder for Polyp-PVT..."
  TMP_DIR="$(mktemp -d)"
  gdown --folder "https://drive.google.com/drive/folders/1Eu8v9vMRvt-dyCH0XSV2i77lAd62nPXV" \
    -O "$TMP_DIR"
  if [[ -f "$TMP_DIR/pvt_v2_b2.pth" ]]; then
    mv "$TMP_DIR/pvt_v2_b2.pth" Polyp-PVT/pretrained_pth/pvt_v2_b2.pth
  else
    FOUND="$(find "$TMP_DIR" -name 'pvt_v2_b2.pth' | head -n 1 || true)"
    if [[ -n "$FOUND" ]]; then
      mv "$FOUND" Polyp-PVT/pretrained_pth/pvt_v2_b2.pth
    else
      echo "ERROR: pvt_v2_b2.pth not found in downloaded folder."
      echo "Manual fallback: download from"
      echo "  https://drive.google.com/drive/folders/1Eu8v9vMRvt-dyCH0XSV2i77lAd62nPXV"
      echo "and place it at Polyp-PVT/pretrained_pth/pvt_v2_b2.pth"
      rm -rf "$TMP_DIR"
      exit 1
    fi
  fi
  rm -rf "$TMP_DIR"
else
  echo "Polyp-PVT PVT backbone already present."
fi

echo "Done. Backbones are under PraNet/pretrained_pth/ and Polyp-PVT/pretrained_pth/."
echo "U-Net EfficientNet-B0 ImageNet weights download automatically via segmentation-models-pytorch."
