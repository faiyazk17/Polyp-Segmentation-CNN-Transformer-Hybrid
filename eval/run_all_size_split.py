"""Score every report checkpoint layout with the frozen size-split protocol.

Usage (repo root):
  python eval/run_all_size_split.py
  python eval/run_all_size_split.py --eval_only_existing
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from size_split_metrics import eval_checkpoint, load_threshold

# (label, architecture for loader, relative checkpoint path)
JOBS = [
    ("polyp_pvt", "polyp_pvt", "Polyp-PVT/runs/seed{s}/PolypPVT.pth"),
    ("pranet", "pranet", "PraNet/runs/seed{s}/PraNet-19.pth"),
    ("unet", "unet", "UNet/runs/seed{s}/UNet_best.pth"),
    ("unet_oversample", "unet", "UNet/runs/oversample_c1/seed{s}/UNet_best.pth"),
    ("unet_mean_teacher", "unet", "UNet/runs/mean_teacher/seed{s}/UNet_best.pth"),
    ("unet_mean_teacher_mcd", "unet", "UNet/runs/mean_teacher_mcd/seed{s}/UNet_best.pth"),
    ("unet_mean_teacher_indomain", "unet", "UNet/runs/mean_teacher_indomain/seed{s}/UNet_best.pth"),
    ("unet_loss_reweight", "unet", "UNet/runs/small_loss_reweight/seed{s}/UNet_best.pth"),
]

OUT_BY_LABEL = {
    "polyp_pvt": "eval/week5_size_split.csv",
    "pranet": "eval/week5_size_split.csv",
    "unet": "eval/week5_size_split.csv",
    "unet_oversample": "eval/week7_oversample.csv",
    "unet_mean_teacher": "eval/week8_mean_teacher.csv",
    "unet_mean_teacher_mcd": "eval/week9_mcd.csv",
    "unet_mean_teacher_indomain": "eval/week9_indomain_mt.csv",
    "unet_loss_reweight": "eval/week9_loss_reweight.csv",
}


def resolve(repo, rel):
    full = os.path.join(repo, rel)
    return full if os.path.isfile(full) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", default="datasets/TestDataset")
    parser.add_argument("--bins", default="eval/size_bins.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--eval_only_existing",
        action="store_true",
        help="skip missing checkpoints instead of failing",
    )
    args = parser.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    bins_path = args.bins if os.path.isabs(args.bins) else os.path.join(repo, args.bins)
    threshold, cfg = load_threshold(bins_path)
    print("threshold:", threshold, "|", cfg["small"], "|", cfg["large"])

    buckets = {out: [] for out in set(OUT_BY_LABEL.values())}
    missing = []

    for label, arch, pattern in JOBS:
        for seed in args.seeds:
            rel = pattern.format(s=seed)
            pth = resolve(repo, rel)
            if pth is None:
                missing.append(rel)
                if args.eval_only_existing:
                    print(f"SKIP missing {rel}")
                    continue
                raise FileNotFoundError(
                    f"Missing checkpoint {rel}. Retrain or pass --eval_only_existing."
                )
            print(f"\n===== {label} seed {seed} =====")
            print("loaded", rel)
            rows = eval_checkpoint(arch, rel, args.test_path, threshold)
            out = OUT_BY_LABEL[label]
            for r in rows:
                buckets[out].append(
                    {
                        "model": label,
                        "seed": seed,
                        "threshold": threshold,
                        **r,
                    }
                )

    fieldnames = [
        "model",
        "seed",
        "threshold",
        "dataset",
        "n_all",
        "n_small",
        "n_large",
        "dice_all",
        "dice_small",
        "dice_large",
    ]
    for out, rows in buckets.items():
        if not rows:
            continue
        out_path = os.path.join(repo, out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print("Wrote", out)

    if missing and args.eval_only_existing:
        print(f"\nSkipped {len(missing)} missing checkpoints.")
    print("\nAggregate with: python eval/aggregate_etis_small.py")


if __name__ == "__main__":
    main()
