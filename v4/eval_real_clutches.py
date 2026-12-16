#!/usr/bin/env python
"""Real-Clutch Zero-Leakage Baseline Benchmark for v3 (Raw vs BiRefNet-Masked) & Future v4.

Evaluates models strictly on REAL same-breeder clutches from `samfhy/morphmarket-lineage-1024`
across four scientifically clean cohorts:
  - `gold_test`             : Official v4 test split (240 usable clutches, 80 v3-unseen sellers)
  - `gold_val_test`         : Official v4 val+test (480 usable clutches, 161 v3-unseen sellers)
  - `all_v3_clean`          : All 1,520 usable clutches with zero listings in v3 train
  - `rgi_confirmed_v3_clean`: Confirmed self-RGI/Phenome lab-tested clutches with zero v3 train

Computes:
  1. Standard 37-morph multi-label listing mAP, ROC-AUC, F1, Exact Match (raw, masked, ensemble, idx0-only)
  2. Within-clutch exact `+1 visual gene` pairwise accuracy & logit margin (0->1 through 5->6+)
  3. Within-clutch candidate-gene screening (AUROC, Top-1 Precision, Recall@k, Hit@2)
  4. Null-clutch calibration AUROC (segregating vs non-segregating clutches)
  5. Per-morph 36-class real-clutch scorecard & summary figures

Usage:
    .venv\\Scripts\\python.exe v4\\eval_real_clutches.py
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

DEFAULT_LISTINGS = Path("scraper/claude_chrome_lineage_scrape/output/processed/listings_clean.csv")
DEFAULT_SPLITS = Path("results/v4_baseline/v4_splits.csv")
DEFAULT_RAW_NPZ = Path("results/v4_baseline/v3_raw_dorsal.npz")
DEFAULT_MASKED_NPZ = Path("results/v4_baseline/v3_masked_dorsal.npz")
DEFAULT_THRESH = Path("v3/v3_convnext_large/optimal_thresholds.json")
DEFAULT_OUT_DIR = Path("results/v4_baseline")


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def pool_predictions_by_listing(
    npz_path: Path,
    only_idx0: bool = False,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (labels, logits_by_lid, probs_by_lid, emb_by_lid)."""
    d = np.load(npz_path, allow_pickle=False)
    labels = [str(x) for x in d["labels"]]
    img_ids = d["image_ids"]
    mm_ids = d["morphmarket_ids"]
    logits = d["logits"].astype(np.float32)
    embs = d["embeddings"].astype(np.float32)

    buckets_l: dict[str, list[np.ndarray]] = defaultdict(list)
    buckets_e: dict[str, list[np.ndarray]] = defaultdict(list)
    for iid, mid, lg, eb in zip(img_ids, mm_ids, logits, embs):
        if only_idx0 and not str(iid).endswith("-0"):
            continue
        s_mid = str(mid)
        buckets_l[s_mid].append(lg)
        buckets_e[s_mid].append(eb)

    logits_by_lid: dict[str, np.ndarray] = {}
    probs_by_lid: dict[str, np.ndarray] = {}
    emb_by_lid: dict[str, np.ndarray] = {}
    for mid, lgs in buckets_l.items():
        mlg = np.mean(lgs, axis=0)
        logits_by_lid[mid] = mlg
        probs_by_lid[mid] = 1.0 / (1.0 + np.exp(-np.clip(mlg, -30.0, 30.0)))
        me = np.mean(l2_norm(np.stack(buckets_e[mid], axis=0)), axis=0)
        emb_by_lid[mid] = l2_norm(me)
    return labels, logits_by_lid, probs_by_lid, emb_by_lid


def eval_multilabel_classification(
    df_sub: pd.DataFrame,
    labels: list[str],
    probs_by_lid: dict[str, np.ndarray],
    thresholds: np.ndarray,
) -> dict[str, Any]:
    """Compute listing-level 37-morph multi-label metrics on listings with predictions."""
    lbl_to_j = {m: j for j, m in enumerate(labels)}
    v3_set = set(labels)
    y_true_list = []
    y_prob_list = []
    all_in_v3_flags = []

    for r in df_sub.itertuples(index=False):
        p = probs_by_lid.get(r.morphmarket_id)
        if p is None:
            continue
        vis = r.vis_list
        y = np.zeros(len(labels), dtype=np.int32)
        for m in vis:
            if m in lbl_to_j:
                y[lbl_to_j[m]] = 1
        y_true_list.append(y)
        y_prob_list.append(p)
        all_in_v3_flags.append(all(m in v3_set for m in vis))

    Y = np.stack(y_true_list, axis=0)
    P = np.stack(y_prob_list, axis=0)
    all_v3 = np.asarray(all_in_v3_flags, dtype=bool)
    preds = (P >= thresholds[None, :]).astype(np.int32)

    aps = []
    aucs = []
    per_morph_ap = {}
    for j, m in enumerate(labels):
        pos = int(Y[:, j].sum())
        if 0 < pos < len(Y):
            ap = float(average_precision_score(Y[:, j], P[:, j]))
            auc = float(roc_auc_score(Y[:, j], P[:, j]))
            aps.append(ap)
            aucs.append(auc)
            per_morph_ap[m] = {"ap": round(ap, 4), "auc": round(auc, 4), "n_pos": pos}

    # Restrict exact match to snakes whose true visual genes are all within the 37-morph vocabulary
    exact_v3_only = float((preds[all_v3] == Y[all_v3]).all(axis=1).mean()) if all_v3.any() else float("nan")
    return {
        "n_listings": int(len(Y)),
        "n_listings_all_in_v3": int(all_v3.sum()),
        "macro_mAP": round(float(np.mean(aps)), 4),
        "macro_roc_auc": round(float(np.mean(aucs)), 4),
        "micro_f1": round(float(f1_score(Y, preds, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y, preds, average="macro", zero_division=0)), 4),
        "exact_match_v3_vocab_only": round(exact_v3_only, 4),
        "per_morph_ap": per_morph_ap,
    }


def eval_real_clutch_screening(
    df_sub: pd.DataFrame,
    labels: list[str],
    logits_by_lid: dict[str, np.ndarray],
    emb_by_lid: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Evaluate exact +1-gene pairwise discrimination, clutch-wide ranking, and null calibration."""
    lbl_to_j = {m: j for j, m in enumerate(labels)}
    v3_non_normal = [m for m in labels if m != "Normal"]

    # Task B: exact +1 visual gene sibling pairs within same clutch
    pair_hits_by_k: dict[int, list[float]] = defaultdict(list)
    pair_margins_by_k: dict[int, list[float]] = defaultdict(list)
    pair_hits_by_morph: dict[str, list[float]] = defaultdict(list)
    pair_margins_by_morph: dict[str, list[float]] = defaultdict(list)
    clutch_pair_acc: list[float] = []
    clutch_pair_acc_3plus: list[float] = []
    pair_hits_3plus_by_morph: dict[str, list[float]] = defaultdict(list)

    # Task C: clutch-wide candidate-gene ranking (for every segregating v3 morph in clutch >=3)
    clutch_aucs: list[float] = []
    clutch_top1: list[float] = []
    clutch_rec_k: list[float] = []
    clutch_hit2: list[float] = []
    clutch_gaps: list[float] = []
    clutch_aucs_by_morph: dict[str, list[float]] = defaultdict(list)
    clutch_top1_by_morph: dict[str, list[float]] = defaultdict(list)
    clutch_hit2_by_morph: dict[str, list[float]] = defaultdict(list)
    clutch_aucs_by_maxk: dict[str, list[float]] = defaultdict(list)

    # Blind anomaly benchmark on clutches that have a clear minority "+1" outlier group (1-2 babies vs >=2 base)
    blind_aucs: list[float] = []
    blind_hit2: list[float] = []
    direct_on_same_outlier_aucs: list[float] = []
    direct_on_same_outlier_hit2: list[float] = []

    # Task D: Null-clutch spread calibration (positive segregating vs true-negative absent morph in clutch)
    pos_spread_scores: list[float] = []
    neg_spread_scores: list[float] = []
    pos_spread_by_morph: dict[str, list[float]] = defaultdict(list)
    neg_spread_by_morph: dict[str, list[float]] = defaultdict(list)

    n_clutches_eval = 0
    for cid, g in df_sub.groupby("clutch_id"):
        rows = [r for r in g.itertuples(index=False) if r.morphmarket_id in logits_by_lid]
        if len(rows) < 2:
            continue

        # --- Task B: exact +1 visual gene sibling pairs ---
        c_hits = []
        c_hits_3p = []
        for i in range(len(rows)):
            s1 = rows[i].vis_set
            for j in range(len(rows)):
                if i == j:
                    continue
                s2 = rows[j].vis_set
                added = None
                base_k = None
                if len(s2) == len(s1) + 1 and s1.issubset(s2) and "Normal" not in s1:
                    added = next(iter(s2 - s1))
                    base_k = len(s1)
                elif s1 == frozenset({"Normal"}) and len(s2) == 1 and s2 != s1:
                    added = next(iter(s2))
                    base_k = 0
                if added is None or added not in lbl_to_j:
                    continue
                mj = lbl_to_j[added]
                diff = float(logits_by_lid[rows[j].morphmarket_id][mj] - logits_by_lid[rows[i].morphmarket_id][mj])
                hit = 1.0 if diff > 0.0 else (0.5 if diff == 0.0 else 0.0)
                pair_hits_by_k[base_k].append(hit)
                pair_margins_by_k[base_k].append(diff)
                pair_hits_by_morph[added].append(hit)
                pair_margins_by_morph[added].append(diff)
                c_hits.append(hit)
                if base_k >= 3:
                    c_hits_3p.append(hit)
                    pair_hits_3plus_by_morph[added].append(hit)

        if c_hits:
            clutch_pair_acc.append(float(np.mean(c_hits)))
        if c_hits_3p:
            clutch_pair_acc_3plus.append(float(np.mean(c_hits_3p)))

        if len(rows) < 3:
            continue
        n_clutches_eval += 1

        # Clutch matrices
        L = np.stack([logits_by_lid[r.morphmarket_id] for r in rows], axis=0)  # (N, 37)
        E = np.stack([emb_by_lid[r.morphmarket_id] for r in rows], axis=0)     # (N, D)
        max_k = max(r.n_visual_genes for r in rows)
        k_bucket = "1-2" if max_k <= 2 else ("3" if max_k == 3 else ("4" if max_k == 4 else "5+"))

        # Blind outlier score (mean cosine distance to N-1 clutchmates)
        sim_mat = E @ E.T
        blind_score = 1.0 - (sim_mat.sum(axis=1) - 1.0) / max(len(rows) - 1, 1)

        # --- Task C & D: per-morph segregating vs absent ---
        for m in v3_non_normal:
            mj = lbl_to_j[m]
            y_m = np.array([1 if m in r.vis_set else 0 for r in rows], dtype=np.int32)
            n_pos = int(y_m.sum())
            z_m = L[:, mj]
            # Spread statistic: max(z_m) - median(z_m)
            spread = float(np.max(z_m) - np.median(z_m))

            if 0 < n_pos < len(rows):
                auc = float(roc_auc_score(y_m, z_m))
                order = np.argsort(-z_m)
                top1 = float(y_m[order[0]])
                rec_k = float(y_m[order[:n_pos]].sum() / n_pos)
                hit2 = 1.0 if int(y_m[order[:2]].sum()) >= 1 else 0.0
                gap = float(z_m[y_m == 1].mean() - z_m[y_m == 0].mean())

                clutch_aucs.append(auc)
                clutch_top1.append(top1)
                clutch_rec_k.append(rec_k)
                clutch_hit2.append(hit2)
                clutch_gaps.append(gap)
                clutch_aucs_by_morph[m].append(auc)
                clutch_top1_by_morph[m].append(top1)
                clutch_hit2_by_morph[m].append(hit2)
                clutch_aucs_by_maxk[k_bucket].append(auc)

                pos_spread_scores.append(spread)
                pos_spread_by_morph[m].append(spread)

                # If minority carrier (1 <= n_pos <= 2 and n_neg >= 2), also compare blind outlier vs exact-g
                if n_pos <= 2 and (len(rows) - n_pos) >= 2:
                    blind_aucs.append(float(roc_auc_score(y_m, blind_score)))
                    bo = np.argsort(-blind_score)
                    blind_hit2.append(1.0 if int(y_m[bo[:2]].sum()) >= 1 else 0.0)
                    direct_on_same_outlier_aucs.append(auc)
                    direct_on_same_outlier_hit2.append(hit2)
            elif n_pos == 0:
                neg_spread_scores.append(spread)
                neg_spread_by_morph[m].append(spread)

    # Summarize Task B by complexity
    by_k_summary = {}
    all_pair_hits = []
    all_pair_margins = []
    for k in sorted(pair_hits_by_k):
        hits = pair_hits_by_k[k]
        margs = pair_margins_by_k[k]
        all_pair_hits.extend(hits)
        all_pair_margins.extend(margs)
        by_k_summary[f"{k}->{k+1}"] = {
            "n_pairs": len(hits),
            "pairwise_acc": round(float(np.mean(hits)), 4),
            "mean_logit_margin": round(float(np.mean(margs)), 3),
        }

    # Summarize Task D null-clutch detection AUROC
    null_auc_global = float("nan")
    if pos_spread_scores and neg_spread_scores:
        y_null = np.array([1] * len(pos_spread_scores) + [0] * len(neg_spread_scores))
        s_null = np.array(pos_spread_scores + neg_spread_scores)
        null_auc_global = float(roc_auc_score(y_null, s_null))

    per_morph_null_aucs = []
    per_morph_rows = {}
    for m in sorted(v3_non_normal):
        p_hits = pair_hits_by_morph.get(m, [])
        p_margs = pair_margins_by_morph.get(m, [])
        p3_hits = pair_hits_3plus_by_morph.get(m, [])
        c_aucs = clutch_aucs_by_morph.get(m, [])
        c_top1 = clutch_top1_by_morph.get(m, [])
        c_hit2 = clutch_hit2_by_morph.get(m, [])
        n_auc = float("nan")
        if pos_spread_by_morph.get(m) and neg_spread_by_morph.get(m):
            ps = pos_spread_by_morph[m]
            ns = neg_spread_by_morph[m]
            n_auc = float(roc_auc_score([1] * len(ps) + [0] * len(ns), ps + ns))
            per_morph_null_aucs.append(n_auc)
        per_morph_rows[m] = {
            "n_delta1_pairs": len(p_hits),
            "delta1_pairwise_acc": round(float(np.mean(p_hits)), 4) if p_hits else None,
            "delta1_mean_margin": round(float(np.mean(p_margs)), 3) if p_margs else None,
            "n_delta1_3plus_pairs": len(p3_hits),
            "delta1_3plus_acc": round(float(np.mean(p3_hits)), 4) if p3_hits else None,
            "n_segregating_clutches": len(c_aucs),
            "clutch_auroc": round(float(np.mean(c_aucs)), 4) if c_aucs else None,
            "clutch_top1_prec": round(float(np.mean(c_top1)), 4) if c_top1 else None,
            "clutch_hit_at_2": round(float(np.mean(c_hit2)), 4) if c_hit2 else None,
            "null_clutch_auroc": round(n_auc, 4) if not np.isnan(n_auc) else None,
        }

    return {
        "n_clutches_ge3_eval": n_clutches_eval,
        "task_b_delta1_pairs": {
            "total_pairs": len(all_pair_hits),
            "total_clutches_with_pairs": len(clutch_pair_acc),
            "overall_pair_acc": round(float(np.mean(all_pair_hits)), 4) if all_pair_hits else None,
            "clutch_macro_pair_acc": round(float(np.mean(clutch_pair_acc)), 4) if clutch_pair_acc else None,
            "clutch_macro_3plus_pair_acc": round(float(np.mean(clutch_pair_acc_3plus)), 4) if clutch_pair_acc_3plus else None,
            "overall_mean_logit_margin": round(float(np.mean(all_pair_margins)), 3) if all_pair_margins else None,
            "by_complexity": by_k_summary,
        },
        "task_c_clutch_ranking": {
            "n_clutch_morph_tasks": len(clutch_aucs),
            "mean_within_clutch_auroc": round(float(np.mean(clutch_aucs)), 4) if clutch_aucs else None,
            "mean_top1_prec": round(float(np.mean(clutch_top1)), 4) if clutch_top1 else None,
            "mean_recall_at_k": round(float(np.mean(clutch_rec_k)), 4) if clutch_rec_k else None,
            "mean_hit_at_2": round(float(np.mean(clutch_hit2)), 4) if clutch_hit2 else None,
            "mean_pos_neg_logit_gap": round(float(np.mean(clutch_gaps)), 3) if clutch_gaps else None,
            "auroc_by_clutch_max_genes": {
                k: {"n": len(v), "auroc": round(float(np.mean(v)), 4)}
                for k, v in sorted(clutch_aucs_by_maxk.items())
            },
            "minority_outlier_comparison": {
                "n_tasks": len(blind_aucs),
                "blind_embed_auroc": round(float(np.mean(blind_aucs)), 4) if blind_aucs else None,
                "blind_embed_hit_at_2": round(float(np.mean(blind_hit2)), 4) if blind_hit2 else None,
                "candidate_directed_auroc": round(float(np.mean(direct_on_same_outlier_aucs)), 4) if direct_on_same_outlier_aucs else None,
                "candidate_directed_hit_at_2": round(float(np.mean(direct_on_same_outlier_hit2)), 4) if direct_on_same_outlier_hit2 else None,
            },
        },
        "task_d_null_calibration": {
            "global_null_auroc": round(null_auc_global, 4) if not np.isnan(null_auc_global) else None,
            "macro_per_morph_null_auroc": round(float(np.mean(per_morph_null_aucs)), 4) if per_morph_null_aucs else None,
            "n_pos_clutches": len(pos_spread_scores),
            "n_neg_clutches": len(neg_spread_scores),
        },
        "per_morph": per_morph_rows,
    }


def make_figures(report: dict[str, Any], out_dir: Path) -> None:
    # Figure 1: Raw vs Masked vs Ensemble across complexity + Cohort comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: +1 Pairwise Accuracy by Base Gene Complexity on all_v3_clean
    ax = axes[0]
    ks = ["0->1", "1->2", "2->3", "3->4", "4->5"]
    models_plot = [
        ("v3_raw_multi", "v3 Raw (multi-photo)", "#2563eb", "o-"),
        ("v3_raw_idx0", "v3 Raw (idx=0 only)", "#60a5fa", "s--"),
        ("v3_masked_multi", "v3 BiRefNet-Masked", "#ea580c", "^-"),
        ("v3_raw_plus_masked", "v3 Raw + Masked (50/50)", "#16a34a", "D-"),
    ]
    x = np.arange(len(ks))
    for mkey, label, color, fmt in models_plot:
        by_k = report["cohorts"]["all_v3_clean"][mkey]["screening"]["task_b_delta1_pairs"]["by_complexity"]
        ys = [by_k.get(k, {}).get("pairwise_acc", np.nan) * 100 for k in ks]
        ax.plot(x, ys, fmt, color=color, lw=2.2, ms=7, label=label)
    # Annotate pair counts
    by_k_ref = report["cohorts"]["all_v3_clean"]["v3_raw_multi"]["screening"]["task_b_delta1_pairs"]["by_complexity"]
    xlabels = [f"{k}\n(n={by_k_ref.get(k, {}).get('n_pairs', 0):,})" for k in ks]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_ylabel("Exact +1-Gene Pairwise Accuracy (%)", fontsize=10)
    ax.set_title("A. Real-Clutch +1-Gene Accuracy vs Complexity\n(1,520 Zero-Leakage Clutches)", fontsize=11, fontweight="bold")
    ax.set_ylim(55, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Cohort Comparison for v3_raw_multi vs v3_masked_multi vs Blind
    ax = axes[1]
    cohort_keys = [
        ("gold_test", "Gold Test\n(240 clutches,\n80 unseen sellers)"),
        ("gold_val_test", "Gold Val+Test\n(480 clutches,\n161 unseen sellers)"),
        ("all_v3_clean", "All v3-Clean\n(1,520 clutches)"),
        ("rgi_confirmed_v3_clean", "RGI-Confirmed\n(v3-clean)"),
    ]
    cx = np.arange(len(cohort_keys))
    w = 0.25
    raw_aucs = [report["cohorts"][ck]["v3_raw_multi"]["screening"]["task_c_clutch_ranking"]["mean_within_clutch_auroc"] * 100 for ck, _ in cohort_keys]
    msk_aucs = [report["cohorts"][ck]["v3_masked_multi"]["screening"]["task_c_clutch_ranking"]["mean_within_clutch_auroc"] * 100 for ck, _ in cohort_keys]
    ens_aucs = [report["cohorts"][ck]["v3_raw_plus_masked"]["screening"]["task_c_clutch_ranking"]["mean_within_clutch_auroc"] * 100 for ck, _ in cohort_keys]

    b1 = ax.bar(cx - w, raw_aucs, width=w, color="#2563eb", label="v3 Raw")
    b2 = ax.bar(cx, msk_aucs, width=w, color="#ea580c", label="v3 BiRefNet-Masked")
    b3 = ax.bar(cx + w, ens_aucs, width=w, color="#16a34a", label="v3 Raw+Masked")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(cx)
    ax.set_xticklabels([lbl for _, lbl in cohort_keys], fontsize=8.5)
    ax.set_ylabel("Mean Within-Clutch AUROC (%)", fontsize=10)
    ax.set_title("B. Within-Clutch Candidate Screening AUROC\nAcross Evaluation Cohorts", fontsize=11, fontweight="bold")
    ax.set_ylim(70, 98)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v3_real_clutch_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Full 36-Morph Real-Clutch Scorecard (all_v3_clean, v3_raw_multi)
    pm = report["cohorts"]["all_v3_clean"]["v3_raw_multi"]["screening"]["per_morph"]
    rows = []
    for m, d in pm.items():
        if d["n_segregating_clutches"] >= 5 and d["clutch_auroc"] is not None:
            rows.append((m, d["clutch_auroc"] * 100, (d["delta1_pairwise_acc"] or 0) * 100, d["n_segregating_clutches"], d["n_delta1_pairs"]))
    rows.sort(key=lambda t: t[1])

    fig, ax = plt.subplots(figsize=(10.5, max(7.5, len(rows) * 0.27)), dpi=160)
    y = np.arange(len(rows))
    aucs = [r[1] for r in rows]
    colors = ["#dc2626" if a < 80 else ("#f59e0b" if a < 88 else "#16a34a") for a in aucs]
    ax.barh(y, aucs, color=colors, alpha=0.88, height=0.72)
    ax.axvline(80, color="#dc2626", ls="--", lw=1, alpha=0.6)
    ax.axvline(88, color="#16a34a", ls="--", lw=1, alpha=0.6)
    for i, (m, auc, pacc, nc, npairs) in enumerate(rows):
        ax.text(auc + 0.5, i, f"{auc:.1f}%  (+1 acc: {pacc:.1f}%, {nc} cl / {npairs} pairs)", va="center", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlabel("Within-Clutch Candidate-Gene AUROC (%)", fontsize=10)
    ax.set_xlim(50, 118)
    ax.set_title("v3 Raw Real-Clutch Per-Morph Scorecard (1,520 Zero-Leakage Clutches)\nRed <80% | Orange 80-88% | Green >=88%", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_v3_real_clutch_per_morph.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listings-csv", type=Path, default=DEFAULT_LISTINGS)
    p.add_argument("--splits-csv", type=Path, default=DEFAULT_SPLITS)
    p.add_argument("--raw-npz", type=Path, default=DEFAULT_RAW_NPZ)
    p.add_argument("--masked-npz", type=Path, default=DEFAULT_MASKED_NPZ)
    p.add_argument("--thresholds-json", type=Path, default=DEFAULT_THRESH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()

    df = pd.read_csv(args.listings_csv, dtype={"morphmarket_id": str, "clutch_id": str})
    sp = pd.read_csv(args.splits_csv, dtype={"morphmarket_id": str, "clutch_id": str})
    df = df.merge(
        sp[["morphmarket_id", "v4_split", "in_usable_clutch", "in_v3_train", "clutch_v3_clean", "seller_v3_clean"]],
        on="morphmarket_id",
        how="inner",
    )
    df["vis_list"] = df["own_traits_visual"].apply(lambda s: json.loads(s) if isinstance(s, str) and s.strip() else ["Normal"])
    df["vis_set"] = df["vis_list"].apply(frozenset)

    labels, raw_l, raw_p, raw_e = pool_predictions_by_listing(args.raw_npz, only_idx0=False)
    _, raw0_l, raw0_p, raw0_e = pool_predictions_by_listing(args.raw_npz, only_idx0=True)
    _, msk_l, msk_p, msk_e = pool_predictions_by_listing(args.masked_npz, only_idx0=False)

    # Build 50/50 Raw + Masked logit ensemble
    ens_l: dict[str, np.ndarray] = {}
    ens_p: dict[str, np.ndarray] = {}
    ens_e: dict[str, np.ndarray] = {}
    for mid in raw_l:
        if mid in msk_l:
            lg = 0.5 * raw_l[mid] + 0.5 * msk_l[mid]
            eb = l2_norm(0.5 * raw_e[mid] + 0.5 * msk_e[mid])
        else:
            lg = raw_l[mid]
            eb = raw_e[mid]
        ens_l[mid] = lg
        ens_p[mid] = 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))
        ens_e[mid] = eb

    thresh_map = json.loads(args.thresholds_json.read_text(encoding="utf-8"))
    thresholds = np.array([float(thresh_map.get(m, 0.5)) for m in labels], dtype=np.float32)

    # Define 4 evaluation cohorts (all strictly zero-leakage vs v3 train!)
    usable_df = df[df["in_usable_clutch"] == True].copy()
    rgi_cids = set(
        usable_df[usable_df["clutch_v3_clean"] == True]
        .groupby("clutch_id")["rgi_status"]
        .apply(lambda s: (s == "confirmed_self").any())
        .loc[lambda s: s]
        .index
    )

    cohorts = {
        "gold_test": usable_df[usable_df["v4_split"] == "test"],
        "gold_val_test": usable_df[usable_df["v4_split"].isin(["val", "test"])],
        "all_v3_clean": usable_df[usable_df["clutch_v3_clean"] == True],
        "rgi_confirmed_v3_clean": usable_df[usable_df["clutch_id"].isin(rgi_cids)],
    }

    models = {
        "v3_raw_multi": (raw_l, raw_p, raw_e),
        "v3_raw_idx0": (raw0_l, raw0_p, raw0_e),
        "v3_masked_multi": (msk_l, msk_p, msk_e),
        "v3_raw_plus_masked": (ens_l, ens_p, ens_e),
    }

    report: dict[str, Any] = {"cohorts": {}}
    for cname, cdf in cohorts.items():
        print(f"\n==================== COHORT: {cname} ({cdf['clutch_id'].nunique()} clutches, {len(cdf)} listings) ====================")
        report["cohorts"][cname] = {}
        for mname, (ml, mp, me) in models.items():
            cls_res = eval_multilabel_classification(cdf, labels, mp, thresholds)
            scr_res = eval_real_clutch_screening(cdf, labels, ml, me)
            report["cohorts"][cname][mname] = {
                "classification": cls_res,
                "screening": scr_res,
            }
            tb = scr_res["task_b_delta1_pairs"]
            tc = scr_res["task_c_clutch_ranking"]
            td = scr_res["task_d_null_calibration"]
            print(
                f"  {mname:<19} | mAP={cls_res['macro_mAP']:.4f} F1={cls_res['micro_f1']:.4f} | "
                f"+1 PairAcc={tb['overall_pair_acc']*100:5.1f}% (3+={tb['clutch_macro_3plus_pair_acc']*100 if tb['clutch_macro_3plus_pair_acc'] else 0:5.1f}%) | "
                f"ClutchAUC={tc['mean_within_clutch_auroc']*100:5.1f}% Top1={tc['mean_top1_prec']*100:5.1f}% Hit@2={tc['mean_hit_at_2']*100:5.1f}% | "
                f"NullAUC={td['macro_per_morph_null_auroc']*100:5.1f}%"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "real_clutch_v3_baseline.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Export clean per-morph CSV table for all_v3_clean (raw vs masked vs ensemble)
    pm_rows = []
    pm_raw = report["cohorts"]["all_v3_clean"]["v3_raw_multi"]["screening"]["per_morph"]
    pm_msk = report["cohorts"]["all_v3_clean"]["v3_masked_multi"]["screening"]["per_morph"]
    pm_ens = report["cohorts"]["all_v3_clean"]["v3_raw_plus_masked"]["screening"]["per_morph"]
    ap_raw = report["cohorts"]["all_v3_clean"]["v3_raw_multi"]["classification"]["per_morph_ap"]
    for m in sorted(pm_raw):
        r0 = pm_raw[m]
        rm = pm_msk[m]
        re_ = pm_ens[m]
        pm_rows.append({
            "morph": m,
            "n_seg_clutches": r0["n_segregating_clutches"],
            "n_delta1_pairs": r0["n_delta1_pairs"],
            "n_delta1_3plus_pairs": r0["n_delta1_3plus_pairs"],
            "listing_ap_raw": ap_raw.get(m, {}).get("ap"),
            "clutch_auroc_raw": r0["clutch_auroc"],
            "clutch_auroc_masked": rm["clutch_auroc"],
            "clutch_auroc_ens": re_["clutch_auroc"],
            "delta1_acc_raw": r0["delta1_pairwise_acc"],
            "delta1_acc_masked": rm["delta1_pairwise_acc"],
            "delta1_acc_ens": re_["delta1_pairwise_acc"],
            "delta1_3plus_acc_raw": r0["delta1_3plus_acc"],
            "clutch_hit2_raw": r0["clutch_hit_at_2"],
            "null_auroc_raw": r0["null_clutch_auroc"],
        })
    pd.DataFrame(pm_rows).sort_values("clutch_auroc_raw").to_csv(
        args.out_dir / "per_morph_real_clutch_scorecard.csv", index=False
    )

    make_figures(report, args.out_dir)
    print(f"\nSaved {out_json}, per_morph_real_clutch_scorecard.csv, and 2 PNG figures in {args.out_dir}")


if __name__ == "__main__":
    main()
