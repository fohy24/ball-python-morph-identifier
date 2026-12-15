"""Simulated-Clutch Screening Benchmark for ball python morph triage before lab sequencing.

Answers two core product & scientific questions with zero data leakage:
  Benchmark A (Head-to-Head on unseen TEST 1->2 gene clutches):
    Compares Random vs. Blind Unsupervised Anomaly (Raw & Segmented DINOv2)
    vs. Parent-Directed DINOv2 Projection vs. Supervised v3 (Blind Embedding,
    All-37 Max, 3-Candidate Parent Pool, Exact Candidate) vs. Hybrid v3+DINOv2
    on 7-baby clutches (5 base + 2 hidden '+1 gene' babies) AND Null Clutches
    (7 identical-genotype babies) to measure false-alarm separation!

  Benchmark B (Multi-Gene Complexity Scaling: 1->2, 2->3, 3->4, 4->5 genes):
    Uses strictly out-of-sample val+test predictions (`results/v2_val_test_probs.npz`,
    25,669 clean unseen listings) to quantify how screening Top-2 recall, Hit@2,
    AUROC, and per-morph triage performance evolve as base complexity stacks up
    to 4->5 gene designer clutches.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit as scipy_logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from unsupervised_genetics.analyze_morphospace import l2_normalize, pool_by_listing


def safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    return scipy_logit(np.clip(p.astype(np.float64), eps, 1.0 - eps))


def evaluate_clutch_ranking(scores: np.ndarray, is_target: np.ndarray) -> dict[str, float]:
    """Compute Top-1 precision, Top-2 recall, Hit@2 (>=1 target in top 2), and AUROC."""
    n_pos = int(is_target.sum())
    order = np.argsort(-scores)
    top1_hit = float(is_target[order[0]])
    top2_hits = int(is_target[order[:2]].sum())
    top3_hits = int(is_target[order[:3]].sum())
    top2_recall = top2_hits / max(n_pos, 1)
    top3_recall = top3_hits / max(n_pos, 1)
    hit_at_2 = 1.0 if top2_hits >= 1 else 0.0
    both_at_2 = 1.0 if top2_hits == min(2, n_pos) else 0.0
    auc = float(roc_auc_score(is_target, scores)) if 0 < n_pos < len(is_target) else float("nan")
    # Gap statistic for null-clutch detection: mean(top2) - median(rest)
    sorted_s = scores[order]
    gap_stat = float(sorted_s[:2].mean() - np.median(sorted_s[2:]))
    return {
        "top1_prec": top1_hit,
        "top2_recall": top2_recall,
        "top3_recall": top3_recall,
        "hit_at_2": hit_at_2,
        "both_in_top2": both_at_2,
        "auroc": auc,
        "gap_stat": gap_stat,
    }


def blind_outlier_scores(emb_clutch: np.ndarray) -> np.ndarray:
    """Blind within-clutch anomaly score: mean cosine distance to the other N-1 siblings."""
    xn = l2_normalize(emb_clutch.astype(np.float64))
    sim = xn @ xn.T
    n = len(xn)
    # Exclude self-similarity (1.0 on diagonal)
    mean_sim = (sim.sum(axis=1) - 1.0) / max(n - 1, 1)
    return 1.0 - mean_sim  # higher = more anomalous relative to siblings


def within_clutch_zscore(vals: np.ndarray) -> np.ndarray:
    """Standardize scores within a clutch (robust to clutch-wide baseline shift)."""
    std = float(np.std(vals))
    if std < 1e-8:
        return np.zeros_like(vals, dtype=np.float64)
    return (vals - float(np.mean(vals))) / std


def run_benchmark_a(
    manifest_csv: str,
    embed_dir: str,
    n_clutches: int = 1000,
    n_null_clutches: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark A: Head-to-head on strictly unseen TEST 1->2 gene clutches."""
    rng = np.random.default_rng(seed)
    manifest = pd.read_csv(manifest_csv, dtype={"index": str, "listing_id": str}, low_memory=False)
    z_seg = np.load(os.path.join(embed_dir, "dinov2_seg_rgb_cls.npz"), allow_pickle=False)
    z_raw = np.load(os.path.join(embed_dir, "dinov2_raw_rgb_cls.npz"), allow_pickle=False)
    z_v3 = np.load(os.path.join(embed_dir, "v3_convnext_ref.npz"), allow_pickle=False)

    v3_labels = [str(x) for x in z_v3["labels"]]
    lbl_to_j = {m: j for j, m in enumerate(v3_labels)}
    non_normal_js = [j for j, m in enumerate(v3_labels) if m != "Normal"]

    ldf, emb_seg, _ = pool_by_listing(manifest, z_seg["embeddings"])
    _, emb_raw, _ = pool_by_listing(manifest, z_raw["embeddings"])
    _, emb_v3, probs_v3 = pool_by_listing(manifest, z_v3["embeddings"], probs=z_v3["probs"])
    logits_v3 = safe_logit(probs_v3)

    # Learn DINOv2 directional vectors Delta_E STRICTLY from TRAIN split (zero leakage!)
    is_train_single = ((ldf["split"] == "train") & (ldf["cohort"] == "single_gene")).to_numpy()
    wt_train = emb_seg[is_train_single & (ldf["primary_morph"] == "Normal").to_numpy()].astype(np.float64)
    mu_wt_train = l2_normalize(wt_train.mean(axis=0, keepdims=True))[0]
    delta_seg: dict[str, np.ndarray] = {}
    for m in v3_labels:
        if m == "Normal":
            continue
        vecs = emb_seg[is_train_single & (ldf["primary_morph"] == m).to_numpy()].astype(np.float64)
        if len(vecs) >= 5:
            mu_m = l2_normalize(vecs.mean(axis=0, keepdims=True))[0]
            delta_seg[m] = l2_normalize((mu_m - mu_wt_train)[None, :])[0]

    # Calibrate global v3 logit mean/std per class on VAL split (zero test leakage!)
    is_val = (ldf["split"] == "val").to_numpy()
    val_mean = logits_v3[is_val].mean(axis=0)
    val_std = np.maximum(logits_v3[is_val].std(axis=0), 1e-4)
    z_global_v3 = (logits_v3 - val_mean[None, :]) / val_std[None, :]

    # Collect unseen TEST split 1-gene bases and 2-gene (+1) listings
    test_df = ldf[ldf["split"] == "test"].copy()
    base_pools: dict[str, np.ndarray] = {}
    for m, grp in test_df[test_df["cohort"] == "single_gene"].groupby("primary_morph"):
        if m != "Normal" and len(grp) >= 5:
            base_pools[str(m)] = grp.index.to_numpy()

    plus1_pools: dict[tuple[str, str], np.ndarray] = defaultdict(list)
    for _, grp in test_df[test_df["cohort"] == "two_gene"].groupby("pair_key"):
        if len(grp) < 2:
            continue
        a, b = str(grp["gene_a"].iloc[0]), str(grp["gene_b"].iloc[0])
        idxs = grp.index.to_numpy()
        if a in base_pools and b in delta_seg:
            plus1_pools[(a, b)] = idxs
        if b in base_pools and a in delta_seg:
            plus1_pools[(b, a)] = idxs

    scenarios = sorted(plus1_pools.keys())
    print(f"Benchmark A (unseen TEST 1->2): {len(scenarios)} distinct (base, +extra) scenarios across "
          f"{len({e for _, e in scenarios})} extra morphs", flush=True)

    methods = [
        "random",
        "blind_dinov2_raw",
        "blind_dinov2_seg",
        "blind_v3_embed",
        "directed_dinov2_seg_exact",
        "v3_blind_all37_max",
        "v3_parent_3cand_pool",
        "v3_parent_exact_cand",
        "hybrid_v3_plus_dinov2_exact",
    ]
    agg: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    per_extra_v3_exact: dict[str, list[float]] = defaultdict(list)
    per_extra_v3_3cand: dict[str, list[float]] = defaultdict(list)
    per_extra_blind_seg: dict[str, list[float]] = defaultdict(list)
    per_extra_dir_dino: dict[str, list[float]] = defaultdict(list)

    # Sample balanced clutches across scenarios
    for ci in range(n_clutches):
        base_m, extra_m = scenarios[int(rng.integers(0, len(scenarios)))]
        b_idx = rng.choice(base_pools[base_m], size=5, replace=False)
        p_idx = rng.choice(plus1_pools[(base_m, extra_m)], size=2, replace=False)
        c_idx = np.concatenate([b_idx, p_idx])
        y = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.int32)
        perm = rng.permutation(7)
        c_idx = c_idx[perm]
        y = y[perm]

        j_base = lbl_to_j[base_m]
        j_extra = lbl_to_j[extra_m]
        # 2 random distractor parent genes (distinct from base & extra, simulating 3 unconfirmed parent genes)
        distractors = [j for j in non_normal_js if j not in (j_base, j_extra)]
        cand3 = [j_extra] + rng.choice(distractors, size=2, replace=False).tolist()

        # 1. Random
        agg["random"].append(evaluate_clutch_ranking(rng.random(7), y))

        # 2. Blind DINOv2 Raw
        s_raw = blind_outlier_scores(emb_raw[c_idx])
        agg["blind_dinov2_raw"].append(evaluate_clutch_ranking(s_raw, y))

        # 3. Blind DINOv2 Segmented
        s_seg = blind_outlier_scores(emb_seg[c_idx])
        r_bseg = evaluate_clutch_ranking(s_seg, y)
        agg["blind_dinov2_seg"].append(r_bseg)
        per_extra_blind_seg[extra_m].append(r_bseg["top2_recall"])

        # 4. Blind v3 Embedding Anomaly
        s_v3b = blind_outlier_scores(emb_v3[c_idx])
        agg["blind_v3_embed"].append(evaluate_clutch_ranking(s_v3b, y))

        # 5. Parent-Directed DINOv2 Projection (Zero-training unsupervised!)
        e_sub = emb_seg[c_idx].astype(np.float64)
        e_centered = e_sub - e_sub.mean(axis=0, keepdims=True)
        s_dir_dino = e_centered @ delta_seg[extra_m]
        r_dd = evaluate_clutch_ranking(s_dir_dino, y)
        agg["directed_dinov2_seg_exact"].append(r_dd)
        per_extra_dir_dino[extra_m].append(r_dd["top2_recall"])

        # 6. Supervised v3 Blind All-37 Max (no parent genes!)
        other_js = [j for j in non_normal_js if j != j_base]
        # Score each baby by max standardized logit across all non-base genes
        s_all37 = z_global_v3[c_idx][:, other_js].max(axis=1)
        agg["v3_blind_all37_max"].append(evaluate_clutch_ranking(s_all37, y))

        # 7. Supervised v3 Parent 3-Candidate Pool (realistic clutch: 3 unconfirmed parent genes!)
        # For each candidate gene in parent pool, check excess probability above clutch median
        cand_mat = z_global_v3[c_idx][:, cand3]
        cand_excess = cand_mat - np.median(cand_mat, axis=0, keepdims=True)
        s_3cand = cand_excess.max(axis=1)
        r_3c = evaluate_clutch_ranking(s_3cand, y)
        agg["v3_parent_3cand_pool"].append(r_3c)
        per_extra_v3_3cand[extra_m].append(r_3c["top2_recall"])

        # 8. Supervised v3 Exact Candidate Gene
        s_exact = logits_v3[c_idx, j_extra]
        r_ex = evaluate_clutch_ranking(s_exact, y)
        agg["v3_parent_exact_cand"].append(r_ex)
        per_extra_v3_exact[extra_m].append(r_ex["top2_recall"])

        # 9. Hybrid v3 + Segmented DINOv2 Directed
        s_hyb = 0.80 * within_clutch_zscore(s_exact) + 0.20 * within_clutch_zscore(s_dir_dino)
        agg["hybrid_v3_plus_dinov2_exact"].append(evaluate_clutch_ranking(s_hyb, y))

    # Null-clutch false-alarm detection test: 7 identical base snakes vs. 5 base + 2 (+1) snakes!
    null_bases = [m for m, idxs in base_pools.items() if len(idxs) >= 7]
    null_gaps: dict[str, list[float]] = {k: [] for k in ("blind_dinov2_seg", "directed_dinov2_seg_exact", "v3_parent_3cand_pool", "v3_parent_exact_cand")}
    for _ in range(n_null_clutches):
        base_m = null_bases[int(rng.integers(0, len(null_bases)))]
        c_idx = rng.choice(base_pools[base_m], size=7, replace=False)
        j_base = lbl_to_j[base_m]
        other_ms = [m for m in v3_labels if m not in ("Normal", base_m) and m in delta_seg]
        fake_extra = other_ms[int(rng.integers(0, len(other_ms)))]
        j_fake = lbl_to_j[fake_extra]
        distractors = [j for j in non_normal_js if j not in (j_base, j_fake)]
        cand3 = [j_fake] + rng.choice(distractors, size=2, replace=False).tolist()

        for key, sc in [
            ("blind_dinov2_seg", blind_outlier_scores(emb_seg[c_idx])),
            ("directed_dinov2_seg_exact", (emb_seg[c_idx].astype(np.float64) - emb_seg[c_idx].astype(np.float64).mean(0)) @ delta_seg[fake_extra]),
            ("v3_parent_3cand_pool", (z_global_v3[c_idx][:, cand3] - np.median(z_global_v3[c_idx][:, cand3], axis=0, keepdims=True)).max(axis=1)),
            ("v3_parent_exact_cand", logits_v3[c_idx, j_fake]),
        ]:
            s_ord = np.sort(sc)[::-1]
            null_gaps[key].append(float(s_ord[:2].mean() - np.median(s_ord[2:])))

    summary_methods = {}
    for m in methods:
        dfm = pd.DataFrame(agg[m])
        row = {
            "top1_prec": round(float(dfm["top1_prec"].mean()), 4),
            "top2_recall": round(float(dfm["top2_recall"].mean()), 4),
            "top3_recall": round(float(dfm["top3_recall"].mean()), 4),
            "hit_at_2": round(float(dfm["hit_at_2"].mean()), 4),
            "both_in_top2": round(float(dfm["both_in_top2"].mean()), 4),
            "auroc": round(float(dfm["auroc"].mean()), 4),
        }
        if m in null_gaps:
            pos_g = dfm["gap_stat"].to_numpy()
            neg_g = np.asarray(null_gaps[m])
            y_c = np.concatenate([np.ones(len(pos_g)), np.zeros(len(neg_g))])
            row["clutch_has_hidden_gene_auroc"] = round(float(roc_auc_score(y_c, np.concatenate([pos_g, neg_g]))), 4)
        summary_methods[m] = row

    per_morph_a = []
    for m in sorted(per_extra_v3_exact.keys()):
        per_morph_a.append({
            "morph": m,
            "n_clutches": len(per_extra_v3_exact[m]),
            "v3_exact_top2_recall": round(float(np.mean(per_extra_v3_exact[m])), 4),
            "v3_3cand_top2_recall": round(float(np.mean(per_extra_v3_3cand[m])), 4),
            "dir_dinov2_top2_recall": round(float(np.mean(per_extra_dir_dino[m])), 4),
            "blind_dinov2_top2_recall": round(float(np.mean(per_extra_blind_seg[m])), 4),
        })
    per_morph_a.sort(key=lambda r: -r["v3_exact_top2_recall"])

    return {
        "n_clutches": n_clutches,
        "n_null_clutches": n_null_clutches,
        "n_scenarios": len(scenarios),
        "methods": summary_methods,
        "per_morph_1to2_v3": per_morph_a,
    }


def run_benchmark_b_multigene_scaling(
    v2_npz: str = "results/v2_val_test_probs.npz",
    top37_raw_csv: str = "data/top37_gene_df.csv",
    top37_clean_csv: str = "data/top37_clean_df.csv",
    n_clutches_per_tier: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark B: Multi-gene complexity scaling (1->2, 2->3, 3->4, 4->5) on 25,669 OOS listings."""
    rng = np.random.default_rng(seed)
    z = np.load(v2_npz)
    probs_img = z["probs"]

    # Reconstruct exact val+test split order from audit_label_noise.py
    df = pd.read_csv(top37_raw_csv)
    genes = df.columns.to_list()[7:]
    lbl_to_j = {g: j for j, g in enumerate(genes)}
    non_normal_js = [j for j, g in enumerate(genes) if g != "Normal"]

    lids_all = df["index"].astype(str).str.split("-").str[0]
    gss = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=123)
    tr_idx, te_idx = next(gss.split(df, groups=lids_all))
    tr_df = df.iloc[tr_idx].reset_index(drop=True)
    te_df = df.iloc[te_idx].reset_index(drop=True)
    tr_lids = tr_df["index"].astype(str).str.split("-").str[0]
    gss_val = GroupShuffleSplit(n_splits=1, train_size=0.80, random_state=123)
    _, va_sub = next(gss_val.split(tr_df, groups=tr_lids))
    va_df = tr_df.iloc[va_sub].reset_index(drop=True)
    oos_df = pd.concat([va_df.assign(split="val"), te_df.assign(split="test")], ignore_index=True)
    assert len(oos_df) == len(probs_img)

    # Filter strictly to cleaned listings from top37_clean_df.csv
    clean_ids = set(pd.read_csv(top37_clean_csv, usecols=["index"])["index"].astype(str))
    keep = oos_df["index"].astype(str).isin(clean_ids).to_numpy()
    oos_df = oos_df.loc[keep].reset_index(drop=True)
    probs_img = probs_img[keep]
    oos_df["listing_id"] = oos_df["index"].astype(str).str.split("-").str[0]

    # Pool probabilities at listing level (mean across photos)
    uniq_lids, first_idx, inv = np.unique(oos_df["listing_id"].to_numpy(), return_index=True, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq_lids)).astype(np.float64)[:, None]
    probs_list = np.zeros((len(uniq_lids), len(genes)), dtype=np.float64)
    np.add.at(probs_list, inv, probs_img.astype(np.float64))
    probs_list /= counts
    logits_list = safe_logit(probs_list)

    ldf = oos_df.iloc[first_idx].copy().reset_index(drop=True)
    ldf["combo"] = ldf["genes"].apply(lambda s: tuple(sorted(ast.literal_eval(s))))
    ldf["n_genes"] = ldf["combo"].apply(len)

    # Global per-morph standardization on val half so test/oos comparisons are well-scaled
    val_m = (ldf["split"] == "val").to_numpy()
    z_mean = logits_list[val_m].mean(axis=0)
    z_std = np.maximum(logits_list[val_m].std(axis=0), 1e-4)
    z_global = (logits_list - z_mean[None, :]) / z_std[None, :]

    # Group listings by exact combo tuple
    combo_to_idxs: dict[tuple[str, ...], np.ndarray] = {}
    for combo, grp in ldf.groupby("combo"):
        combo_to_idxs[combo] = grp.index.to_numpy()

    tier_results: dict[str, Any] = {}
    per_morph_3to4: dict[str, list[float]] = defaultdict(list)
    per_morph_3to4_3cand: dict[str, list[float]] = defaultdict(list)
    per_morph_2to3: dict[str, list[float]] = defaultdict(list)

    for base_k in (1, 2, 3, 4):
        # For 4->5, allow 4 base + 2 (+1) = 6-baby clutches so we have broad morph coverage;
        # for 1->2, 2->3, 3->4 use full 5 base + 2 (+1) = 7-baby clutches!
        n_base_draw = 4 if base_k == 4 else 5
        bases = {c: idxs for c, idxs in combo_to_idxs.items() if len(c) == base_k and c != ("Normal",) and len(idxs) >= n_base_draw}
        plus1 = {c: idxs for c, idxs in combo_to_idxs.items() if len(c) == base_k + 1 and len(idxs) >= 2}

        scenarios: list[tuple[tuple[str, ...], tuple[str, ...], str]] = []
        for p_combo in plus1:
            ps = set(p_combo)
            for b_combo in bases:
                bs = set(b_combo)
                if bs < ps:
                    extra = next(iter(ps - bs))
                    scenarios.append((b_combo, p_combo, extra))

        tier_key = f"{base_k}to{base_k+1}"
        print(f"Benchmark B OOS v2 {tier_key} (clutch={n_base_draw}+2): {len(scenarios):4d} distinct scenarios across "
              f"{len({e for _, _, e in scenarios}):2d} extra morphs", flush=True)
        if not scenarios:
            continue

        m_exact, m_3cand, m_all37 = [], [], []
        for _ in range(n_clutches_per_tier):
            b_combo, p_combo, extra_m = scenarios[int(rng.integers(0, len(scenarios)))]
            b_idx = rng.choice(bases[b_combo], size=n_base_draw, replace=False)
            p_idx = rng.choice(plus1[p_combo], size=2, replace=False)
            c_idx = np.concatenate([b_idx, p_idx])
            y = np.array([0] * n_base_draw + [1, 1], dtype=np.int32)
            perm = rng.permutation(len(c_idx))
            c_idx, y = c_idx[perm], y[perm]

            base_js = {lbl_to_j[g] for g in b_combo}
            j_extra = lbl_to_j[extra_m]
            other_js = [j for j in non_normal_js if j not in base_js]
            distractors = [j for j in other_js if j != j_extra]
            cand3 = [j_extra] + rng.choice(distractors, size=2, replace=False).tolist()

            r_ex = evaluate_clutch_ranking(logits_list[c_idx, j_extra], y)
            cand_mat = z_global[c_idx][:, cand3]
            r_3c = evaluate_clutch_ranking((cand_mat - np.median(cand_mat, axis=0, keepdims=True)).max(axis=1), y)
            all_mat = z_global[c_idx][:, other_js]
            r_all = evaluate_clutch_ranking((all_mat - np.median(all_mat, axis=0, keepdims=True)).max(axis=1), y)

            m_exact.append(r_ex)
            m_3cand.append(r_3c)
            m_all37.append(r_all)

            if base_k == 3:
                per_morph_3to4[extra_m].append(r_ex["top2_recall"])
                per_morph_3to4_3cand[extra_m].append(r_3c["top2_recall"])
            elif base_k == 2:
                per_morph_2to3[extra_m].append(r_ex["top2_recall"])

        def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
            d = pd.DataFrame(lst)
            return {
                "top1_prec": round(float(d["top1_prec"].mean()), 4),
                "top2_recall": round(float(d["top2_recall"].mean()), 4),
                "top3_recall": round(float(d["top3_recall"].mean()), 4),
                "hit_at_2": round(float(d["hit_at_2"].mean()), 4),
                "both_in_top2": round(float(d["both_in_top2"].mean()), 4),
                "auroc": round(float(d["auroc"].mean()), 4),
            }

        tier_results[tier_key] = {
            "clutch_size": n_base_draw + 2,
            "random_top2_recall": round(2.0 / (n_base_draw + 2), 4),
            "n_scenarios": len(scenarios),
            "n_extra_morphs": len({e for _, _, e in scenarios}),
            "v2_parent_exact_cand": _agg(m_exact),
            "v2_parent_3cand_pool": _agg(m_3cand),
            "v2_blind_all37_max": _agg(m_all37),
        }

    per_morph_multi = []
    for m in sorted(set(per_morph_3to4.keys()) | set(per_morph_2to3.keys())):
        r34 = float(np.mean(per_morph_3to4[m])) if per_morph_3to4[m] else float("nan")
        r34_3c = float(np.mean(per_morph_3to4_3cand[m])) if per_morph_3to4_3cand[m] else float("nan")
        r23 = float(np.mean(per_morph_2to3[m])) if per_morph_2to3[m] else float("nan")
        per_morph_multi.append({
            "morph": m,
            "n_clutches_3to4": len(per_morph_3to4[m]),
            "v2_3to4_exact_top2": round(r34, 4) if not np.isnan(r34) else None,
            "v2_3to4_3cand_top2": round(r34_3c, 4) if not np.isnan(r34_3c) else None,
            "v2_2to3_exact_top2": round(r23, 4) if not np.isnan(r23) else None,
        })
    per_morph_multi.sort(key=lambda r: -(r["v2_3to4_exact_top2"] if r["v2_3to4_exact_top2"] is not None else -1.0))

    return {
        "n_oos_listings": int(len(ldf)),
        "tiers": tier_results,
        "per_morph_multigene_v2": per_morph_multi,
    }


def make_plots(res_a: dict[str, Any], res_b: dict[str, Any], out_dir: str) -> None:
    # Figure 1: Methods comparison (Benchmark A) + Complexity Scaling Curve (Benchmark B)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=160)

    order = [
        ("random", "Random Pick (2/7)"),
        ("blind_dinov2_raw", "Blind Anomaly: Raw DINOv2"),
        ("blind_dinov2_seg", "Blind Anomaly: Seg DINOv2"),
        ("blind_v3_embed", "Blind Anomaly: v3 Embed"),
        ("v3_blind_all37_max", "v3 Blind (All 37 Genes, No Parents)"),
        ("directed_dinov2_seg_exact", "Parent-Directed: Seg DINOv2 (0-shot)"),
        ("v3_parent_3cand_pool", "Parent-Directed: v3 (3 Cand Genes)"),
        ("v3_parent_exact_cand", "Parent-Directed: v3 (Exact Cand Gene)"),
        ("hybrid_v3_plus_dinov2_exact", "Hybrid: v3 + Seg DINOv2 (Exact)"),
    ]
    labels = [lbl for _, lbl in order]
    t2 = [res_a["methods"][k]["top2_recall"] * 100 for k, _ in order]
    h2 = [res_a["methods"][k]["hit_at_2"] * 100 for k, _ in order]
    y_pos = np.arange(len(labels))
    bars1 = ax1.barh(y_pos - 0.18, t2, height=0.35, color="#0072b2", label="Top-2 Recall (% of hidden babies caught)")
    bars2 = ax1.barh(y_pos + 0.18, h2, height=0.35, color="#009e73", label="Hit@2 (% of clutches catching >=1 hidden baby)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Percentage (%)")
    ax1.set_title("Benchmark A: Blind Anomaly vs. Parent-Directed Clutch Triage\n(1,000 Unseen Test 7-Baby Clutches: 5 Base + 2 Hidden '+1 Gene')", fontsize=10.5)
    for b, v in zip(bars1, t2):
        ax1.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.5)
    for b, v in zip(bars2, h2):
        ax1.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.5)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Complexity Scaling Curve (1->2, 2->3, 3->4, 4->5)
    tiers = ["1to2", "2to3", "3to4", "4to5"]
    x = np.arange(len(tiers))
    x_lbl = ["1 -> 2\n(5+2)", "2 -> 3\n(5+2)", "3 -> 4\n(5+2)", "4 -> 5\n(4+2)"]
    y_ex = [res_b["tiers"][t]["v2_parent_exact_cand"]["top2_recall"] * 100 for t in tiers]
    y_3c = [res_b["tiers"][t]["v2_parent_3cand_pool"]["top2_recall"] * 100 for t in tiers]
    y_all = [res_b["tiers"][t]["v2_blind_all37_max"]["top2_recall"] * 100 for t in tiers]
    y_rnd = [res_b["tiers"][t]["random_top2_recall"] * 100 for t in tiers]

    ax2.plot(x, y_ex, marker="o", lw=2.5, color="#0072b2", label="v2 Parent-Directed (Exact Candidate)")
    ax2.plot(x, y_3c, marker="s", lw=2.5, color="#e69f00", label="v2 Parent-Directed (3-Gene Parent Pool)")
    ax2.plot(x, y_all, marker="^", lw=2.0, color="#cc79a7", label="v2 Blind All-37 (No Parents)")
    ax2.plot(x, y_rnd, linestyle="--", lw=1.5, color="#888888", label="Random Pick Baseline")
    # Overlay v3 anchor points at 1->2 to show v3's lift over v2!
    ax2.scatter([0], [res_a["methods"]["v3_parent_exact_cand"]["top2_recall"] * 100], s=110, marker="*", color="#d55e00", zorder=5, label="v3 Exact Candidate (1->2 anchor)")
    ax2.scatter([0], [res_a["methods"]["v3_parent_3cand_pool"]["top2_recall"] * 100], s=90, marker="D", color="#d55e00", zorder=5, label="v3 3-Cand Pool (1->2 anchor)")

    for xi, (ve, v3c) in enumerate(zip(y_ex, y_3c)):
        ax2.annotate(f"{ve:.1f}%", (xi, ve), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color="#0072b2", fontweight="bold")
        ax2.annotate(f"{v3c:.1f}%", (xi, v3c), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#b37400")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_lbl, fontsize=9.5)
    ax2.set_ylim(20, 102)
    ax2.set_ylabel("Top-2 Sequencing Recall (%)")
    ax2.set_title("Benchmark B: How Clutch Triage Scales From 1->2 Up to 4->5 Genes\n(25,669 Strictly Out-of-Sample Listings; v2 Conservative Lower Bound + v3 Anchor)", fontsize=10.5)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_clutch_methods_and_scaling.png"), bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Per-morph triage scorecard (3->4 genes v2 AND 1->2 genes v3)
    df_a = pd.DataFrame(res_a["per_morph_1to2_v3"])
    df_b = pd.DataFrame(res_b["per_morph_multigene_v2"])
    m = df_b.merge(df_a[["morph", "v3_exact_top2_recall", "v3_3cand_top2_recall"]], on="morph", how="outer")
    m = m.dropna(subset=["v2_3to4_exact_top2"]).sort_values("v2_3to4_exact_top2", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=160)
    vals = m["v2_3to4_exact_top2"].to_numpy() * 100
    cols = ["#009e73" if v >= 85 else ("#e69f00" if v >= 65 else "#d55e00") for v in vals]
    y_p = np.arange(len(m))
    ax.barh(y_p, vals, color=cols, edgecolor="black", linewidth=0.4, alpha=0.9, label="3->4 Gene Hidden Morph (v2 OOS)")
    # Plot v3 1->2 dots for comparison
    v3_pts = m["v3_exact_top2_recall"].to_numpy() * 100
    ax.scatter(v3_pts, y_p, color="#0072b2", s=38, zorder=4, label="1->2 Gene Reference (v3 Test)")
    ax.axvline(28.6, color="gray", linestyle="--", lw=1.2, label="Random Pick (28.6%)")
    ax.axvline(85.0, color="#009e73", linestyle=":", lw=1.2)
    ax.axvline(65.0, color="#e69f00", linestyle=":", lw=1.2)
    ax.set_yticks(y_p)
    ax.set_yticklabels(m["morph"], fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Top-2 Sequencing Recall (%)")
    ax.set_title("Per-Morph Clutch Screening Scorecard: Detecting a Hidden 4th Gene in 3->4 Gene Clutches\n(Green >=85% Ready Now | Orange 65-85% Needs Segmented/Sibling v4 | Red <65% Hard/Ambiguous)", fontsize=10.5)
    for yp_i, v in zip(y_p, vals):
        ax.text(v + 1.0, yp_i, f"{v:.0f}%", va="center", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_clutch_per_morph_scorecard.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="results/unsupervised_genetics/cohort_manifest_drive.csv")
    p.add_argument("--embed-dir", default="results/unsupervised_genetics/embeddings")
    p.add_argument("--v2-npz", default="results/v2_val_test_probs.npz")
    p.add_argument("--out-dir", default="results/clutch_benchmark")
    p.add_argument("--n-clutches", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    res_a = run_benchmark_a(args.manifest, args.embed_dir, n_clutches=args.n_clutches, seed=args.seed)
    res_b = run_benchmark_b_multigene_scaling(v2_npz=args.v2_npz, n_clutches_per_tier=args.n_clutches, seed=args.seed)
    make_plots(res_a, res_b, args.out_dir)

    out = {"benchmark_a_test_1to2": res_a, "benchmark_b_oos_scaling": res_b}
    with open(os.path.join(args.out_dir, "clutch_benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n================ BENCHMARK A: Unseen TEST 1->2 Clutches (5 base + 2 hidden) ================")
    for k, v in res_a["methods"].items():
        null_str = f" | NullClutchAUC={v['clutch_has_hidden_gene_auroc']:.3f}" if "clutch_has_hidden_gene_auroc" in v else ""
        print(f"  {k:30s} | Top2Rec={v['top2_recall']*100:5.1f}% | Hit@2={v['hit_at_2']*100:5.1f}% | Both@2={v['both_in_top2']*100:5.1f}% | AUC={v['auroc']:.3f}{null_str}")

    print("\n================ BENCHMARK B: Multi-Gene Scaling (25,669 OOS listings, v2 lower bound) ================")
    for t, info in res_b["tiers"].items():
        ex = info["v2_parent_exact_cand"]
        c3 = info["v2_parent_3cand_pool"]
        al = info["v2_blind_all37_max"]
        print(
            f"  Tier {t:4s} ({info['n_scenarios']:4d} scen, {info['n_extra_morphs']:2d} morphs, rnd={info['random_top2_recall']*100:4.1f}%) | "
            f"Exact Top2={ex['top2_recall']*100:5.1f}% (Hit@2={ex['hit_at_2']*100:5.1f}%, AUC={ex['auroc']:.3f}) | "
            f"3-Cand Top2={c3['top2_recall']*100:5.1f}% (Hit@2={c3['hit_at_2']*100:5.1f}%) | "
            f"Blind37 Top2={al['top2_recall']*100:5.1f}%"
        )

    print("\n================ PER-MORPH 3->4 GENE SCORECARD (v2 OOS Exact Top-2 Recall) ================")
    for row in res_b["per_morph_multigene_v2"]:
        if row["v2_3to4_exact_top2"] is not None:
            print(f"  {row['morph']:20s} | n={row['n_clutches_3to4']:3d} | 3->4 Exact={row['v2_3to4_exact_top2']*100:5.1f}% | 3->4 3-Cand={row['v2_3to4_3cand_top2']*100:5.1f}% | 2->3 Exact={row['v2_2to3_exact_top2']*100 if row['v2_2to3_exact_top2'] else 0:5.1f}%")


if __name__ == "__main__":
    main()
