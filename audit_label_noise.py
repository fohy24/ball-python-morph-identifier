"""Audit label contamination in data/top37_gene_df.csv using:
1. Biological & cross-scrape rules across the full 188k dataset
2. Out-of-sample Confident Learning analysis using model_v2_epoch26.pt
   on all 60,501 val + test images (~26k listings).

Outputs a detailed breakdown of suspected parent-gene leakage by morph,
birth year, and gene count, plus a CSV of flagged listings.
"""
import argparse
import ast
import os
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_SIZE = 480
NORM_MEAN = [0.6007, 0.5679, 0.5206]
NORM_STD = [0.2411, 0.2392, 0.2479]

# High-precision visual morphs where model_v2 has >=0.90 precision and >=0.75 recall
# (a near-zero predicted probability across ALL photos of a listing is a strong
# signal that the gene came from a parent's lineage chip, not the baby itself).
HIGH_CONF_VISUAL_MORPHS = [
    "Clown", "Piebald", "Banana", "Pinstripe", "Ultramel",
    "Axanthic (VPI)", "Spider", "Desert Ghost", "GHI",
    "Lavender Albino", "Albino",
]


class FastImageDataset(Dataset):
    def __init__(self, img_ids, img_dir, transform):
        self.img_ids = np.asarray(img_ids, dtype=str)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        path = os.path.join(self.img_dir, f"{self.img_ids[idx]}.png")
        with Image.open(path) as im:
            image = im.convert("RGB")
        return self.transform(image)


def build_v2_model(num_labels):
    m = models.efficientnet_v2_l(weights=None)
    m.classifier = nn.Sequential(
        nn.Linear(1280, 2048),
        nn.BatchNorm1d(2048),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(2048, num_labels),
    )
    return m


def run_rule_audit(df, genes):
    u = df.drop_duplicates(subset=["url"]).copy()
    u["listing_id"] = u["index"].astype(str).str.split("-").str[0]
    u["n_genes"] = u[genes].sum(axis=1)
    u["year"] = u["birth"].astype(str).str.extract(r"(20\d\d)")[0].fillna("unknown")

    impossible_pastel = (u["Pastel"] == 1) & (u["Super Pastel"] == 1)
    impossible_normal = (u["Normal"] == 1) & (u["n_genes"] > 1)
    cheap_high_gene = (u["n_genes"] >= 6) & (u["price"] > 0) & (u["price"] <= 200)

    print("=== 1. FULL-DATASET RULE-BASED AUDIT (81,103 listings / 188,436 images) ===")
    print(f"  Pastel + Super Pastel (impossible): {impossible_pastel.sum():5d} listings "
          f"({impossible_pastel.sum()/max((u['Super Pastel']==1).sum(),1)*100:.1f}% of Super Pastel listings)")
    print(f"  Normal + other morph (impossible):  {impossible_normal.sum():5d} listings")
    print(f"  >=6 visual genes & price <= $200:   {cheap_high_gene.sum():5d} listings")
    return u


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="model/model_v2_epoch26.pt")
    parser.add_argument("--csv", default="data/top37_gene_df.csv")
    parser.add_argument("--img-dir", default="data/img")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--out-csv", default="results/label_noise_audit_val_test.csv")
    parser.add_argument("--cache-npz", default="results/v2_val_test_probs.npz")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(args.csv)
    genes = df.columns.to_list()[7:]
    num_labels = len(genes)

    run_rule_audit(df, genes)

    # Reproduce exact v2 splits so we only evaluate strictly out-of-sample (val + test)
    listing_ids = df["index"].astype(str).str.split("-").str[0]
    gss = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=123)
    train_idx, test_idx = next(gss.split(df, groups=listing_ids))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_lids = train_df["index"].astype(str).str.split("-").str[0]
    gss_val = GroupShuffleSplit(n_splits=1, train_size=0.8, random_state=123)
    _, valid_sub_idx = next(gss_val.split(train_df, groups=train_lids))
    val_df = train_df.iloc[valid_sub_idx].reset_index(drop=True)

    oos_df = pd.concat([
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ], ignore_index=True)
    oos_df["listing_id"] = oos_df["index"].astype(str).str.split("-").str[0]
    print(f"\n=== 2. OUT-OF-SAMPLE MODEL AUDIT ({len(oos_df):,} images / "
          f"{oos_df['listing_id'].nunique():,} listings) ===")

    if os.path.exists(args.cache_npz):
        print(f"Loading cached predictions from {args.cache_npz}...")
        probs = np.load(args.cache_npz)["probs"]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_transform = v2.Compose([
            v2.ToImage(),
            v2.Resize(int(IMAGE_SIZE * 1.14), antialias=True),
            v2.CenterCrop(IMAGE_SIZE),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
        ds = FastImageDataset(oos_df["index"].values, args.img_dir, eval_transform)
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None,
        )

        model = build_v2_model(num_labels).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["ema_state_dict"])
        model = model.to(memory_format=torch.channels_last)
        model.eval()

        t0 = time.time()
        all_probs = []
        with torch.no_grad():
            for bi, x in enumerate(loader, 1):
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
                with autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(x)
                    logits_f = model(torch.flip(x, dims=[3]))
                    p = 0.5 * (torch.sigmoid(logits.float()) + torch.sigmoid(logits_f.float()))
                all_probs.append(p.cpu().numpy().astype(np.float32))
                if bi % 200 == 0 or bi == len(loader):
                    el = time.time() - t0
                    done = bi * args.batch_size
                    print(f"  Batch {bi}/{len(loader)} ({min(done, len(ds)):,}/{len(ds):,}) "
                          f"elapsed={el:.1f}s ({min(done, len(ds))/el:.0f} img/s)", flush=True)
        probs = np.concatenate(all_probs, axis=0)
        np.savez_compressed(args.cache_npz, probs=probs)
        print(f"Saved cached predictions to {args.cache_npz}")

    # Aggregate probabilities at listing level (mean AND max across a listing's photos).
    # Using MAX across photos is super conservative: a morph is only flagged as "phantom"
    # if NOT A SINGLE photo of the snake shows it!
    targets = oos_df[genes].values.astype(np.int32)
    prob_df = pd.DataFrame(probs, columns=genes)
    prob_df["listing_id"] = oos_df["listing_id"].values

    listing_meta = oos_df.groupby("listing_id", sort=False).agg(
        url=("url", "first"),
        price=("price", "first"),
        birth=("birth", "first"),
        genes_str=("genes", "first"),
        split=("split", "first"),
        n_images=("index", "count"),
    )
    listing_targets = oos_df.groupby("listing_id", sort=False)[genes].first().values
    listing_prob_mean = prob_df.groupby("listing_id", sort=False)[genes].mean().values
    listing_prob_max = prob_df.groupby("listing_id", sort=False)[genes].max().values

    # Note: ASL shifts probabilities upward (optimal thresholds are ~0.70-0.80,
    # and true negatives typically have p ~ 0.15-0.45!). Let's inspect the actual
    # p05 / p10 / median of positives & negatives per class so we calibrate our
    # Confident Learning thresholds properly instead of assuming standard BCE scale!
    print("\n--- Probability distribution check (ASL-calibrated quantiles per high-conf morph) ---")
    print(f"  {'Morph':18s} {'Pos_med':>8s} {'Neg_med':>8s} {'Neg_p90':>8s} "
          f"{'Pos<=NegMed':>12s} {'Pos<0.15':>10s} {'Pos<0.25':>10s} {'N_pos':>7s}")
    hc_indices = [genes.index(g) for g in HIGH_CONF_VISUAL_MORPHS]
    neg_meds = np.zeros(num_labels)
    neg_p75s = np.zeros(num_labels)
    for j in range(num_labels):
        neg_p = listing_prob_max[listing_targets[:, j] == 0, j]
        neg_meds[j] = np.median(neg_p)
        neg_p75s[j] = np.percentile(neg_p, 75)

    for j in hc_indices:
        pos_p = listing_prob_max[listing_targets[:, j] == 1, j]
        neg_p = listing_prob_max[listing_targets[:, j] == 0, j]
        n_below_neg_med = int((pos_p <= neg_meds[j]).sum())
        n_lt_15 = int((pos_p < 0.15).sum())
        n_lt_25 = int((pos_p < 0.25).sum())
        print(f"  {genes[j]:18s} {np.median(pos_p):8.3f} {np.median(neg_p):8.3f} "
              f"{np.percentile(neg_p, 90):8.3f} "
              f"{n_below_neg_med:5d} ({n_below_neg_med/len(pos_p)*100:4.1f}%) "
              f"{n_lt_15:4d} ({n_lt_15/len(pos_p)*100:4.1f}%) "
              f"{n_lt_25:4d} ({n_lt_25/len(pos_p)*100:4.1f}%) {len(pos_p):7d}")

    # Cross-check against KNOWN parent-contaminated listings from 2024 URL match!
    old = pd.read_csv("data/selected_gene_df.csv", usecols=["url", "genes"]).drop_duplicates("url")
    def norm_url(s):
        s = str(s)
        k = s.find("/c/reptiles/")
        return s[k:] if k >= 0 else s
    old["norm_url"] = old["url"].apply(norm_url)
    old_map = dict(zip(old["norm_url"], old["genes"].apply(lambda s: set(ast.literal_eval(s)))))

    listing_meta["norm_url"] = listing_meta["url"].apply(norm_url)
    listing_meta["year"] = listing_meta["birth"].astype(str).str.extract(r"(20\d\d)")[0].fillna("unknown")
    listing_meta["n_genes"] = listing_targets.sum(axis=1)

    # For each listing, compute how many labeled positive genes have max_prob <= neg_med (extreme mismatch)
    # and separately for high-conf visual morphs.
    phantom_all_mask = (listing_targets == 1) & (listing_prob_max <= neg_meds[None, :])
    phantom_hc_mask = np.zeros_like(phantom_all_mask)
    for j in hc_indices:
        phantom_hc_mask[:, j] = (listing_targets[:, j] == 1) & (listing_prob_max[:, j] <= neg_meds[j])

    # Also compute exact Confident Learning multi-label label-issue score:
    # min self-confidence among positive labels relative to class neg median -> lowest ratio = most suspicious
    # Plus count of positive labels where prob < 0.25 (very low even under ASL!)
    phantom_strict_mask = (listing_targets == 1) & (listing_prob_max < 0.25)
    phantom_hc_strict = np.zeros_like(phantom_strict_mask)
    for j in hc_indices:
        phantom_hc_strict[:, j] = (listing_targets[:, j] == 1) & (listing_prob_max[:, j] < 0.25)

    listing_meta["n_phantom_any_negmed"] = phantom_all_mask.sum(axis=1)
    listing_meta["n_phantom_hc_negmed"] = phantom_hc_mask.sum(axis=1)
    listing_meta["n_phantom_any_lt25"] = phantom_strict_mask.sum(axis=1)
    listing_meta["n_phantom_hc_lt25"] = phantom_hc_strict.sum(axis=1)
    listing_meta["has_hc_morph"] = (listing_targets[:, hc_indices].sum(axis=1) > 0)

    # Check sensitivity on KNOWN 2024-matched contaminated vs clean listings in val+test
    matched_rows = []
    for pos_i, (lid, row) in enumerate(listing_meta.iterrows()):
        nu = row["norm_url"]
        if nu not in old_map:
            continue
        old_g = old_map[nu]
        new_g = {genes[j] for j in range(num_labels) if listing_targets[pos_i, j] == 1}
        extra = new_g - old_g
        status = "contaminated" if (len(extra) > 0 and old_g.issubset(new_g)) else ("exact" if new_g == old_g else "other")
        matched_rows.append({
            "listing_id": lid,
            "status": status,
            "n_extra": len(extra),
            "extra_genes": sorted(extra),
            "flag_any_negmed": int(row["n_phantom_any_negmed"] > 0),
            "flag_any_lt25": int(row["n_phantom_any_lt25"] > 0),
            "flag_hc_negmed": int(row["n_phantom_hc_negmed"] > 0),
            "max_prob_on_extra": float(np.mean([listing_prob_max[pos_i, genes.index(g)] for g in extra])) if extra else np.nan,
        })
    mdf = pd.DataFrame(matched_rows)
    if len(mdf) > 0:
        print("\n=== 3. CALIBRATION CHECK ON 2024-MATCHED VAL/TEST LISTINGS ===")
        print(mdf.groupby("status").agg(
            count=("listing_id", "count"),
            pct_flag_any_negmed=("flag_any_negmed", lambda s: s.mean() * 100),
            pct_flag_any_lt25=("flag_any_lt25", lambda s: s.mean() * 100),
            pct_flag_hc_negmed=("flag_hc_negmed", lambda s: s.mean() * 100),
            mean_prob_on_extra=("max_prob_on_extra", "mean"),
        ))

    print("\n=== 4. SUSPECTED PHANTOM-GENE RATE BY BIRTH YEAR (VAL+TEST LISTINGS) ===")
    yr_summary = listing_meta.groupby("year").agg(
        listings=("url", "count"),
        mean_genes=("n_genes", "mean"),
        pct_any_negmed=("n_phantom_any_negmed", lambda s: (s > 0).mean() * 100),
        pct_any_lt25=("n_phantom_any_lt25", lambda s: (s > 0).mean() * 100),
        pct_2plus_negmed=("n_phantom_any_negmed", lambda s: (s >= 2).mean() * 100),
    )
    print(yr_summary.loc[[y for y in ["2020", "2021", "2022", "2023", "2024", "2025", "2026", "unknown"] if y in yr_summary.index]])

    # Also among listings WITH at least one high-confidence visual morph (Clown/Piebald/etc.)
    hc_sub = listing_meta[listing_meta["has_hc_morph"]]
    print("\n--- Among listings labeled with a high-confidence morph (Clown, Piebald, Banana, etc.) ---")
    hc_yr = hc_sub.groupby("year").agg(
        listings=("url", "count"),
        pct_hc_missing_negmed=("n_phantom_hc_negmed", lambda s: (s > 0).mean() * 100),
        pct_hc_missing_lt25=("n_phantom_hc_lt25", lambda s: (s > 0).mean() * 100),
    )
    print(hc_yr.loc[[y for y in ["2020", "2021", "2022", "2023", "2024", "2025", "2026", "unknown"] if y in hc_yr.index]])

    print("\n=== 5. OVERALL OUT-OF-SAMPLE NOISE ESTIMATE ===")
    total_l = len(listing_meta)
    n_any_nm = int((listing_meta["n_phantom_any_negmed"] > 0).sum())
    n_any_25 = int((listing_meta["n_phantom_any_lt25"] > 0).sum())
    n_2p_nm = int((listing_meta["n_phantom_any_negmed"] >= 2).sum())
    n_hc_nm = int((listing_meta["n_phantom_hc_negmed"] > 0).sum())
    print(f"  Total val+test listings:                             {total_l:,}")
    print(f"  >=1 labeled gene <= class neg-median (all 37):       {n_any_nm:,} ({n_any_nm/total_l*100:.2f}%)")
    print(f"  >=1 labeled gene < 0.25 max-prob (strict, all 37):   {n_any_25:,} ({n_any_25/total_l*100:.2f}%)")
    print(f"  >=2 labeled genes <= class neg-median:               {n_2p_nm:,} ({n_2p_nm/total_l*100:.2f}%)")
    print(f"  >=1 HIGH-CONF visual gene missing (<= neg-median):   {n_hc_nm:,} ({n_hc_nm/total_l*100:.2f}% of all listings; "
          f"{n_hc_nm/len(hc_sub)*100:.2f}% of HC-morph listings)")

    # Show top 15 most confident phantom-gene examples
    flagged_genes_col = []
    min_pos_prob_col = []
    for pos_i in range(len(listing_meta)):
        pos_idx = np.where(listing_targets[pos_i] == 1)[0]
        bad = [f"{genes[j]}({listing_prob_max[pos_i, j]:.2f})" for j in pos_idx if phantom_all_mask[pos_i, j]]
        flagged_genes_col.append(", ".join(bad))
        min_pos_prob_col.append(float(listing_prob_max[pos_i, pos_idx].min()) if len(pos_idx) else 1.0)
    listing_meta["suspected_phantom_genes"] = flagged_genes_col
    listing_meta["min_labeled_gene_prob"] = min_pos_prob_col

    out = listing_meta[listing_meta["n_phantom_any_negmed"] > 0].sort_values(
        ["n_phantom_hc_negmed", "n_phantom_any_negmed", "min_labeled_gene_prob"],
        ascending=[False, False, True],
    )
    out.to_csv(args.out_csv)
    print(f"\nSaved {len(out):,} flagged val+test listings to {args.out_csv}")
    print("\n--- Top 15 highest-confidence phantom-gene listings ---")
    for lid, r in out.head(15).iterrows():
        print(f"  id={lid:7s} yr={r['year']:4s} ${r['price']:6.0f} imgs={r['n_images']} | "
              f"phantom=[{r['suspected_phantom_genes']}] | all={r['genes_str']}")


if __name__ == "__main__":
    main()
