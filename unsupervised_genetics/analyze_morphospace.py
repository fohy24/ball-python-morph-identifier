"""Complete CPU statistical analysis & visualization suite for the ball python visual-genetic morphospace.

Runs 100% offline using cached `.npz` embeddings from `extract_embeddings.py`
and the locally bundled `data/morph_genetics_metadata.json`. Evaluates all four
hypotheses (H1–H4) strictly at the listing level:

  H1: Allelic Complex Recovery (AUROC, Mann-Whitney U, 10k-permutation test,
      per-complex NN ranks, Spider divergence, Mahogany<->Stranger probe)
  H2: Pathway/GO/STRING vs. Raw Protein Sequence RSA (Mantel tests at 10-morph,
      8-gene deduplicated, and 7-gene excl-Axanthic granularities) + Pastel
      dosage & EDNRB2 variant severity bootstrap tests
  H3: Unsupervised Morph Visibility vs. Supervised v3 Test AP + 2-Gene Vector
      Additivity vs. Epistasis Atlas + Multi-Gene Genotype RSA
  H4: Color vs. Pattern Disentanglement, Unsupervised Clustering (k-Means, Ward,
      HDBSCAN, 1-NN/10-NN), Raw-vs-Segmented Background Confounder Audit, and
      publication-grade static + interactive UMAP figures.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, pearsonr, spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from unsupervised_genetics.genetics import MorphGeneticsReference

REPRESENTATION_FILES = [
    ("dinov2_seg_rgb_patch", "dinov2_seg_rgb_patch.npz"),
    ("dinov2_seg_rgb_cls", "dinov2_seg_rgb_cls.npz"),
    ("dinov2_seg_gray_patch", "dinov2_seg_gray_patch.npz"),
    ("dinov2_raw_rgb_cls", "dinov2_raw_rgb_cls.npz"),
    ("bioclip_seg_rgb", "bioclip_seg_rgb.npz"),
    ("cielab_fg_color", "cielab_fg_color.npz"),
    ("v3_convnext_ref", "v3_convnext_ref.npz"),
]

COMPLEX_COLORS = {
    "EDNRB2_Yellowbelly": "#e69f00",
    "BEL_BlueEyedLeucistic": "#56b4e9",
    "Spider": "#d55e00",
    "8Ball_BlackPastel": "#332288",
    "BlEL_BlackEyedLeucistic": "#f0e442",
    "Pastel_Locus": "#009e73",
    "Mahogany": "#cc79a7",
    "TYR_Albino": "#ee3377",
    "MC1R_Clown": "#0072b2",
    "Independent / Other": "#888888",
}


def l2_normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_distance_matrix(x: np.ndarray) -> np.ndarray:
    xn = l2_normalize(x.astype(np.float64))
    sim = np.clip(xn @ xn.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return dist


def pool_by_listing(
    manifest: pd.DataFrame,
    embeddings: np.ndarray,
    probs: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """L2-normalize image embeddings and pool strictly by unique `listing_id`."""
    lids = manifest["listing_id"].astype(str).to_numpy()
    unique_lids, first_idx, inv = np.unique(lids, return_index=True, return_inverse=True)
    # Preserve deterministic sorted listing_id order
    n_groups = len(unique_lids)
    emb_n = l2_normalize(embeddings.astype(np.float32))
    d = emb_n.shape[1]

    pooled = np.zeros((n_groups, d), dtype=np.float64)
    np.add.at(pooled, inv, emb_n)
    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)[:, None]
    pooled /= counts
    pooled = l2_normalize(pooled).astype(np.float32)

    pooled_probs = None
    if probs is not None:
        p_sum = np.zeros((n_groups, probs.shape[1]), dtype=np.float64)
        np.add.at(p_sum, inv, probs.astype(np.float64))
        pooled_probs = (p_sum / counts).astype(np.float32)

    listing_df = manifest.iloc[first_idx].copy().reset_index(drop=True)
    listing_df["n_photos"] = counts.ravel().astype(int)
    return listing_df, pooled, pooled_probs


def compute_morph_centroids(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    morph_names: Sequence[str],
    trim_fraction: float = 0.0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute L2-normalized centroid per single-gene morph (optional outlier trimming)."""
    d = emb.shape[1]
    centroids = np.zeros((len(morph_names), d), dtype=np.float64)
    counts: dict[str, int] = {}
    is_single = (listing_df["cohort"] == "single_gene").to_numpy()
    prim = listing_df["primary_morph"].to_numpy()

    for i, m in enumerate(morph_names):
        mask = is_single & (prim == m)
        vecs = emb[mask].astype(np.float64)
        counts[m] = int(len(vecs))
        if len(vecs) == 0:
            continue
        mu = l2_normalize(vecs.mean(axis=0, keepdims=True))[0]
        if trim_fraction > 0.0 and len(vecs) >= 10:
            sims = vecs @ mu
            k_keep = max(5, int(math.ceil(len(vecs) * (1.0 - trim_fraction))))
            keep_idx = np.argsort(sims)[-k_keep:]
            mu = l2_normalize(vecs[keep_idx].mean(axis=0, keepdims=True))[0]
        centroids[i] = mu
    return centroids, counts


def mantel_test(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
    method: str = "spearman",
) -> dict[str, float]:
    """Matrix permutation Mantel test (two-sided + one-sided positive correlation p-value)."""
    n = dist_a.shape[0]
    iu = np.triu_indices(n, k=1)
    va = dist_a[iu]
    vb = dist_b[iu]
    if np.std(va) < 1e-12 or np.std(vb) < 1e-12:
        return {"r": 0.0, "p_perm_greater": 1.0, "p_perm_two_sided": 1.0, "n_items": int(n), "n_pairs": int(len(va))}

    if method == "spearman":
        # Rank-transform upper triangle once; Pearson on ranks == Spearman (exact & 10x faster!)
        ra = pd.Series(va).rank().to_numpy(dtype=np.float64)
        rb = pd.Series(vb).rank().to_numpy(dtype=np.float64)
        A = np.zeros((n, n), dtype=np.float64)
        A[iu] = ra
        A = A + A.T
        vb_z = (rb - rb.mean()) / max(rb.std(), 1e-12)
        va_z = (ra - ra.mean()) / max(ra.std(), 1e-12)
        obs = float(np.mean(va_z * vb_z))
    else:
        A = dist_a.astype(np.float64)
        vb_z = (vb - vb.mean()) / max(vb.std(), 1e-12)
        va_z = (va - va.mean()) / max(va.std(), 1e-12)
        obs = float(np.mean(va_z * vb_z))

    rng = np.random.default_rng(seed)
    ge_count = 0
    abs_ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        vp = A[perm[:, None], perm[None, :]][iu]
        vp_z = (vp - vp.mean()) / max(vp.std(), 1e-12)
        r_p = float(np.mean(vp_z * vb_z))
        if r_p >= obs:
            ge_count += 1
        if abs(r_p) >= abs(obs):
            abs_ge_count += 1

    return {
        "r": round(obs, 4),
        "p_perm_greater": round((ge_count + 1) / (n_perm + 1), 5),
        "p_perm_two_sided": round((abs_ge_count + 1) / (n_perm + 1), 5),
        "n_items": int(n),
        "n_pairs": int(len(va)),
    }


def evaluate_h1_allelic(
    dist_mat: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """H1: Do same-locus allelic complexes cluster closer than non-allelic pairs?"""
    n = len(morph_names)
    iu = np.triu_indices(n, k=1)

    def _score_subset(exclude_complexes: Sequence[str]) -> dict[str, Any]:
        g_sim = ref.locus_similarity_matrix(morph_names, exclude_complexes=exclude_complexes)
        y = (g_sim[iu] > 0.5).astype(np.int32)
        d = dist_mat[iu]
        # Negative distance as similarity score (higher = closer)
        within = d[y == 1]
        between = d[y == 0]
        if len(within) == 0 or len(between) == 0:
            return {"n_within": 0, "auroc": float("nan")}
        auroc = float(roc_auc_score(y, -d))
        u_stat, u_p = mannwhitneyu(within, between, alternative="less")
        pooled_sd = math.sqrt(((len(within) - 1) * np.var(within, ddof=1) + (len(between) - 1) * np.var(between, ddof=1)) / max(len(within) + len(between) - 2, 1))
        cohens_d = float((between.mean() - within.mean()) / max(pooled_sd, 1e-12))

        # Exact matrix-permutation p-value (shuffles morph labels across distance matrix)
        rng = np.random.default_rng(seed)
        obs_diff = float(between.mean() - within.mean())
        ge = 0
        for _ in range(n_perm):
            p = rng.permutation(n)
            dp = dist_mat[p[:, None], p[None, :]][iu]
            diff = float(dp[y == 0].mean() - dp[y == 1].mean())
            if diff >= obs_diff:
                ge += 1
        p_perm = (ge + 1) / (n_perm + 1)

        return {
            "n_within_pairs": int(len(within)),
            "n_between_pairs": int(len(between)),
            "mean_within_dist": round(float(within.mean()), 4),
            "mean_between_dist": round(float(between.mean()), 4),
            "cohens_d": round(cohens_d, 4),
            "auroc": round(auroc, 4),
            "mannwhitney_p": float(u_p),
            "perm_p": round(float(p_perm), 5),
        }

    all_confirmed = _score_subset(exclude_complexes=())
    excl_spider = _score_subset(exclude_complexes=("Spider",))
    spider_only_excl = [c for c in ref.complexes if c != "Spider"]
    spider_only = _score_subset(exclude_complexes=spider_only_excl)

    # Exact nearest-neighbor rank table for every allelic pair + Mahogany<->Stranger
    name_to_idx = {m: i for i, m in enumerate(morph_names)}
    nn_rows = []

    def _pair_ranks(a: str, b: str, group_label: str) -> dict[str, Any]:
        ia, ib = name_to_idx[a], name_to_idx[b]
        order_a = np.argsort(dist_mat[ia])
        rank_b_from_a = int(np.flatnonzero(order_a == ib)[0])  # 1 = closest non-self!
        order_b = np.argsort(dist_mat[ib])
        rank_a_from_b = int(np.flatnonzero(order_b == ia)[0])
        return {
            "group": group_label,
            "morph_a": a,
            "morph_b": b,
            "cosine_dist": round(float(dist_mat[ia, ib]), 4),
            "rank_b_from_a": rank_b_from_a,
            "rank_a_from_b": rank_a_from_b,
            "mean_rank_of_36": round(0.5 * (rank_b_from_a + rank_a_from_b), 2),
        }

    for cname, info in ref.complexes.items():
        members = [m for m in info["members_in_top37"] if m in name_to_idx]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                nn_rows.append(_pair_ranks(members[i], members[j], cname))
    for item in ref.meta.get("exploratory_debated_pairs", []):
        a, b = item["pair"]
        if a in name_to_idx and b in name_to_idx:
            nn_rows.append(_pair_ranks(a, b, "EXPLORATORY_Mahogany_Stranger"))

    return {
        "all_confirmed_complexes": all_confirmed,
        "confirmed_excl_spider": excl_spider,
        "spider_complex_only": spider_only,
        "pair_nearest_neighbor_ranks": nn_rows,
    }


def evaluate_h2_molecular_and_dosage(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    centroids: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """H2: Pathway/GO/STRING vs. Protein Sequence Mantel RSA + Dosage/Severity tests."""
    name_to_idx = {m: i for i, m in enumerate(morph_names)}
    gene_mats = ref.sequenced_gene_matrices()
    gene_order = gene_mats["genes"]
    matrix_keys = [
        "blosum62_sw_norm",
        "kmer3_cosine",
        "go_danio_jaccard",
        "go_human_jaccard",
        "string_danio",
        "string_human",
        "pathway_curated",
        "pathway_composite",
    ]

    # Granularity 1: 10 sequenced morphs (includes 3 EDNRB2 alleles)
    morphs_10, _ = ref.lift_gene_matrix_to_morphs(gene_mats["pathway_curated"], gene_order, include_axanthic_vpi=True)
    idx_10 = [name_to_idx[m] for m in morphs_10]
    vis_10 = cosine_distance_matrix(centroids[idx_10])
    rsa_10: dict[str, Any] = {}
    for k in matrix_keys:
        _, g_sim = ref.lift_gene_matrix_to_morphs(gene_mats[k], gene_order, include_axanthic_vpi=True)
        rsa_10[k] = mantel_test(vis_10, 1.0 - g_sim, n_perm=n_perm, seed=seed)

    # Granularity 2: 8 unique genes (EDNRB2 alleles pooled into single locus centroid -> pure cross-gene)
    is_single = (listing_df["cohort"] == "single_gene").to_numpy()
    prim = listing_df["primary_morph"].to_numpy()
    gene_centroids = np.zeros((len(gene_order), emb.shape[1]), dtype=np.float64)
    for gi, gname in enumerate(gene_order):
        m_list = [m for m, info in ref.morphs.items() if info.get("mapped_gene") == gname]
        # Equal weight per morph in gene centroid (so YB doesn't drown out Gravel/Asphalt)
        c_sub = np.stack([centroids[name_to_idx[m]] for m in m_list], axis=0)
        gene_centroids[gi] = l2_normalize(c_sub.mean(axis=0, keepdims=True))[0]

    vis_8 = cosine_distance_matrix(gene_centroids)
    rsa_8: dict[str, Any] = {}
    for k in matrix_keys:
        rsa_8[k] = mantel_test(vis_8, 1.0 - gene_mats[k], n_perm=n_perm, seed=seed)

    # Granularity 3: 7 unique genes excluding GCH2 / Axanthic (VPI) sensitivity check
    keep_7 = [i for i, g in enumerate(gene_order) if g != "GCH2"]
    vis_7 = vis_8[np.ix_(keep_7, keep_7)]
    rsa_7: dict[str, Any] = {}
    for k in matrix_keys:
        gm7 = gene_mats[k][np.ix_(keep_7, keep_7)]
        rsa_7[k] = mantel_test(vis_7, 1.0 - gm7, n_perm=n_perm, seed=seed)

    # Dosage test: Normal (0) -> Pastel (1) -> Super Pastel (2)
    rng = np.random.default_rng(seed)
    mu_wt = centroids[name_to_idx["Normal"]]

    def _get_vecs_single(m: str) -> np.ndarray:
        return emb[is_single & (prim == m)].astype(np.float64)

    def _get_vecs_pair(pair_key: str) -> np.ndarray:
        return emb[(listing_df["cohort"] == "two_gene").to_numpy() & (listing_df["pair_key"] == pair_key).to_numpy()].astype(np.float64)

    dosage_pastel: dict[str, Any] = {}
    v_wt = _get_vecs_single("Normal")
    v_p1 = _get_vecs_single("Pastel")
    v_p2 = _get_vecs_single("Super Pastel")
    if len(v_wt) > 5 and len(v_p1) > 5 and len(v_p2) > 5:
        d1 = centroids[name_to_idx["Pastel"]] - mu_wt
        d2 = centroids[name_to_idx["Super Pastel"]] - mu_wt
        n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        cos12 = float(np.dot(d1, d2) / max(n1 * n2, 1e-12))
        # Bootstrap over listings
        greater_cnt = 0
        cos_boots = []
        ratio_boots = []
        for _ in range(n_boot):
            b0 = l2_normalize(v_wt[rng.integers(0, len(v_wt), size=len(v_wt))].mean(axis=0, keepdims=True))[0]
            b1 = l2_normalize(v_p1[rng.integers(0, len(v_p1), size=len(v_p1))].mean(axis=0, keepdims=True))[0]
            b2 = l2_normalize(v_p2[rng.integers(0, len(v_p2), size=len(v_p2))].mean(axis=0, keepdims=True))[0]
            bd1, bd2 = b1 - b0, b2 - b0
            bn1, bn2 = float(np.linalg.norm(bd1)), float(np.linalg.norm(bd2))
            if bn2 > bn1:
                greater_cnt += 1
            ratio_boots.append(bn2 / max(bn1, 1e-12))
            cos_boots.append(float(np.dot(bd1, bd2) / max(bn1 * bn2, 1e-12)))
        dosage_pastel = {
            "dist_normal_to_pastel": round(n1, 4),
            "dist_normal_to_super_pastel": round(n2, 4),
            "norm_ratio_super_over_het": round(n2 / max(n1, 1e-12), 4),
            "norm_ratio_ci95": [round(float(np.percentile(ratio_boots, 2.5)), 4), round(float(np.percentile(ratio_boots, 97.5)), 4)],
            "direction_cosine_het_vs_super": round(cos12, 4),
            "direction_cosine_ci95": [round(float(np.percentile(cos_boots, 2.5)), 4), round(float(np.percentile(cos_boots, 97.5)), 4)],
            "boot_p_super_gt_het": round(1.0 - greater_cnt / n_boot, 5),
        }

    # EDNRB2 variant severity ladder: Normal -> Gravel/Asphalt (splice-donor) -> Yellow Belly (frameshift) -> Compounds (Highway/Freeway)
    ednrb2_series: dict[str, Any] = {}
    for label, vecs in [
        ("Gravel (splice-donor het)", _get_vecs_single("Gravel")),
        ("Asphalt (splice-donor het)", _get_vecs_single("Asphalt")),
        ("Yellow Belly (frameshift het)", _get_vecs_single("Yellow Belly")),
        ("Asphalt + Gravel (compound)", _get_vecs_pair("Asphalt + Gravel")),
        ("Asphalt + Yellow Belly (Freeway)", _get_vecs_pair("Asphalt + Yellow Belly")),
        ("Gravel + Yellow Belly (Highway)", _get_vecs_pair("Gravel + Yellow Belly")),
    ]:
        if len(vecs) >= 5:
            mu = l2_normalize(vecs.mean(axis=0, keepdims=True))[0]
            dist = float(np.linalg.norm(mu - mu_wt))
            ednrb2_series[label] = {"n_listings": int(len(vecs)), "l2_shift_from_normal": round(dist, 4)}

    return {
        "rsa_10_sequenced_morphs": rsa_10,
        "rsa_8_unique_genes": rsa_8,
        "rsa_7_genes_excl_gch2": rsa_7,
        "dosage_pastel_series": dosage_pastel,
        "ednrb2_severity_series": ednrb2_series,
    }


def evaluate_h3_visibility_and_epistasis(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    centroids: np.ndarray,
    morph_names: Sequence[str],
    v3_test_ap: dict[str, float] | None = None,
    min_pair_listings: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """H3: Unsupervised morph visibility vs. v3 test AP + 2-gene additivity vs. epistasis."""
    name_to_idx = {m: i for i, m in enumerate(morph_names)}
    mu_wt = centroids[name_to_idx["Normal"]]
    is_single = (listing_df["cohort"] == "single_gene").to_numpy()
    prim = listing_df["primary_morph"].to_numpy()
    wt_vecs = emb[is_single & (prim == "Normal")].astype(np.float64)

    # 3a. Morph Visibility (shift from Normal + exact vectorized LOO prototype AUROC vs Normal)
    wt_sum = wt_vecs.sum(axis=0, keepdims=True)
    wt_n = len(wt_vecs)
    vis_rows = []
    for i, m in enumerate(morph_names):
        if m == "Normal":
            continue
        mu_m = centroids[i]
        delta = mu_m - mu_wt
        shift_l2 = float(np.linalg.norm(delta))
        shift_cos = float(1.0 - np.dot(mu_m, mu_wt))
        m_vecs = emb[is_single & (prim == m)].astype(np.float64)
        # Exact leave-one-listing-out cosine prototype score (zero small-sample optimism!)
        if len(m_vecs) > 2 and wt_n > 2:
            m_sum = m_vecs.sum(axis=0, keepdims=True)
            loo_mu_m = l2_normalize(m_sum - m_vecs)              # (Nm, D)
            pos_scores = np.sum(m_vecs * (loo_mu_m - mu_wt[None, :]), axis=1)
            loo_mu_wt = l2_normalize(wt_sum - wt_vecs)           # (Nwt, D)
            neg_scores = np.sum(wt_vecs * (mu_m[None, :] - loo_mu_wt), axis=1)
            scores = np.concatenate([pos_scores, neg_scores])
            y = np.concatenate([np.ones(len(m_vecs)), np.zeros(wt_n)])
            auroc_vs_normal = float(roc_auc_score(y, scores))
        else:
            auroc_vs_normal = float("nan")
        row = {
            "morph": m,
            "n_listings": int(len(m_vecs)),
            "shift_l2_from_normal": round(shift_l2, 4),
            "cosine_dist_from_normal": round(shift_cos, 4),
            "unsupervised_auroc_vs_normal": round(auroc_vs_normal, 4),
            "v3_test_ap": round(float(v3_test_ap[m]), 4) if (v3_test_ap and m in v3_test_ap) else float("nan"),
        }
        vis_rows.append(row)
    vis_df = pd.DataFrame(vis_rows).sort_values("shift_l2_from_normal", ascending=False).reset_index(drop=True)

    vis_vs_v3_stats: dict[str, Any] = {}
    if v3_test_ap:
        valid = vis_df.dropna(subset=["v3_test_ap"])
        if len(valid) >= 5:
            rho, p_rho = spearmanr(valid["shift_l2_from_normal"], valid["v3_test_ap"])
            r_p, p_r = pearsonr(valid["shift_l2_from_normal"], valid["v3_test_ap"])
            rho_auc, p_auc = spearmanr(valid["unsupervised_auroc_vs_normal"], valid["v3_test_ap"])
            vis_vs_v3_stats = {
                "n_morphs": int(len(valid)),
                "spearman_shift_vs_v3_ap": round(float(rho), 4),
                "spearman_p": float(p_rho),
                "pearson_shift_vs_v3_ap": round(float(r_p), 4),
                "pearson_p": float(p_r),
                "spearman_auroc_vs_v3_ap": round(float(rho_auc), 4),
                "spearman_auroc_p": float(p_auc),
            }

    # 3b. 2-Gene Vector Additivity vs. Epistasis
    two_df = listing_df[listing_df["cohort"] == "two_gene"]
    epi_rows = []
    for pair_key, grp in two_df.groupby("pair_key"):
        if len(grp) < min_pair_listings:
            continue
        a = str(grp["gene_a"].iloc[0])
        b = str(grp["gene_b"].iloc[0])
        if a not in name_to_idx or b not in name_to_idx:
            continue
        idxs = grp.index.to_numpy()
        mu_ab = l2_normalize(emb[idxs].astype(np.float64).mean(axis=0, keepdims=True))[0]
        mu_a = centroids[name_to_idx[a]]
        mu_b = centroids[name_to_idx[b]]
        da = mu_a - mu_wt
        db = mu_b - mu_wt
        d_obs = mu_ab - mu_wt
        d_lin = da + db
        pred_ab = l2_normalize((mu_wt + d_lin)[None, :])[0]

        raw_residual = float(np.linalg.norm(mu_ab - pred_ab))
        norm_epistasis = float(raw_residual / max(np.linalg.norm(da) + np.linalg.norm(db), 1e-8))
        cos_dir_dev = float(1.0 - np.dot(d_obs, d_lin) / max(np.linalg.norm(d_obs) * np.linalg.norm(d_lin), 1e-8))
        dist_best_parent = float(min(np.linalg.norm(mu_ab - mu_a), np.linalg.norm(mu_ab - mu_b)))
        additivity_gain = float(dist_best_parent - raw_residual)  # >0 means A+B vector addition beats either single parent!

        is_allelic = bool(grp["is_allelic_compound"].iloc[0])
        is_masking = bool(grp["is_masking_pair"].iloc[0])
        category = "allelic_compound" if is_allelic else ("masking_recessive" if is_masking else "independent_2gene")
        epi_rows.append({
            "pair_key": str(pair_key),
            "gene_a": a,
            "gene_b": b,
            "n_listings": int(len(grp)),
            "category": category,
            "allelic_complex": str(grp["allelic_complex"].iloc[0]),
            "raw_residual_l2": round(raw_residual, 4),
            "normalized_epistasis": round(norm_epistasis, 4),
            "direction_cosine_dev": round(cos_dir_dev, 4),
            "dist_to_best_parent": round(dist_best_parent, 4),
            "additivity_gain": round(additivity_gain, 4),
            "obs_shift_from_normal": round(float(np.linalg.norm(d_obs)), 4),
        })

    epi_df = pd.DataFrame(epi_rows).sort_values("normalized_epistasis", ascending=False).reset_index(drop=True)
    epi_summary: dict[str, Any] = {"n_pairs_evaluated": int(len(epi_df))}
    if len(epi_df) > 0:
        ind = epi_df[epi_df["category"] == "independent_2gene"]
        all_c = epi_df[epi_df["category"] == "allelic_compound"]
        msk = epi_df[epi_df["category"] == "masking_recessive"]
        epi_summary["independent_mean_epistasis"] = round(float(ind["normalized_epistasis"].mean()), 4) if len(ind) else None
        epi_summary["independent_frac_positive_additivity_gain"] = round(float((ind["additivity_gain"] > 0).mean()), 4) if len(ind) else None
        epi_summary["allelic_mean_epistasis"] = round(float(all_c["normalized_epistasis"].mean()), 4) if len(all_c) else None
        epi_summary["allelic_n_pairs"] = int(len(all_c))
        epi_summary["masking_mean_epistasis"] = round(float(msk["normalized_epistasis"].mean()), 4) if len(msk) else None
        epi_summary["masking_n_pairs"] = int(len(msk))
        if len(all_c) >= 3 and len(ind) >= 5:
            _, p_all = mannwhitneyu(all_c["normalized_epistasis"], ind["normalized_epistasis"], alternative="greater")
            _, p_raw = mannwhitneyu(all_c["raw_residual_l2"], ind["raw_residual_l2"], alternative="greater")
            epi_summary["allelic_vs_independent_norm_p"] = float(p_all)
            epi_summary["allelic_vs_independent_raw_p"] = float(p_raw)
        if len(msk) >= 3 and len(ind) >= 5:
            _, p_msk = mannwhitneyu(msk["raw_residual_l2"], ind["raw_residual_l2"], alternative="greater")
            epi_summary["masking_vs_independent_raw_p"] = float(p_msk)

    return vis_df, epi_df, {"visibility_vs_v3": vis_vs_v3_stats, "epistasis_summary": epi_summary}


def evaluate_multigene_genotype_rsa(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    max_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Listing-level RSA between pairwise visual cosine similarity and multi-gene genotype similarity."""
    rng = np.random.default_rng(seed)
    n = len(listing_df)
    idx = rng.choice(n, size=min(max_samples, n), replace=False) if n > max_samples else np.arange(n)
    sub_df = listing_df.iloc[idx]
    sub_emb = l2_normalize(emb[idx].astype(np.float64))
    geno_bin = sub_df[list(morph_names)].to_numpy(dtype=np.float32)
    geno_locus = ref.build_locus_collapsed_vectors(geno_bin, morph_names)

    vis_sim = sub_emb @ sub_emb.T
    # Cosine similarity on binary morph vectors and locus-collapsed vectors
    g_bin_n = l2_normalize(geno_bin.astype(np.float64))
    g_loc_n = l2_normalize(geno_locus.astype(np.float64))
    sim_bin = g_bin_n @ g_bin_n.T
    sim_loc = g_loc_n @ g_loc_n.T
    # Exact Jaccard on binary morph vectors
    inter = geno_bin @ geno_bin.T
    sums = geno_bin.sum(axis=1)
    union = sums[:, None] + sums[None, :] - inter
    sim_jac = inter / np.maximum(union, 1e-8)

    iu = np.triu_indices(len(idx), k=1)
    rho_jac, p_jac = spearmanr(vis_sim[iu], sim_jac[iu])
    rho_bin, p_bin = spearmanr(vis_sim[iu], sim_bin[iu])
    rho_loc, p_loc = spearmanr(vis_sim[iu], sim_loc[iu])
    return {
        "n_listings_sampled": int(len(idx)),
        "spearman_vis_vs_jaccard": round(float(rho_jac), 4),
        "p_jaccard": float(p_jac),
        "spearman_vis_vs_binary_cosine": round(float(rho_bin), 4),
        "spearman_vis_vs_locus_collapsed_cosine": round(float(rho_loc), 4),
        "p_locus_collapsed": float(p_loc),
    }


def evaluate_h4_clustering_and_knn(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    restrict_to_test: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Unsupervised clustering (k-Means, Ward, optional HDBSCAN) & leave-one-out k-NN purity."""
    mask = (listing_df["cohort"] == "single_gene").to_numpy()
    if restrict_to_test:
        mask = mask & (listing_df["split"] == "test").to_numpy()
    else:
        mask = mask & listing_df["in_balanced_single"].to_numpy()

    sub_df = listing_df.loc[mask].reset_index(drop=True)
    X = l2_normalize(emb[mask].astype(np.float32))
    labels = sub_df["primary_morph"].to_numpy()
    uniq, y_true = np.unique(labels, return_inverse=True)
    n_classes = len(uniq)
    n = len(X)
    if n < n_classes * 2:
        return {"n_listings": int(n), "skipped": True}

    # Cosine similarity matrix for exact leave-one-listing-out 1-NN and 10-NN
    sim = (X @ X.T).astype(np.float32)
    np.fill_diagonal(sim, -2.0)
    top1 = np.argmax(sim, axis=1)
    acc_1nn = float(np.mean(y_true[top1] == y_true))

    k = min(10, n - 1)
    topk = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    # Majority vote across top-k neighbors
    preds_10nn = np.empty(n, dtype=np.int64)
    for i in range(n):
        preds_10nn[i] = int(np.bincount(y_true[topk[i]], minlength=n_classes).argmax())
    acc_10nn = float(np.mean(preds_10nn == y_true))

    # Complex-level 1-NN accuracy (treating same-complex morphs as a match)
    complex_id = np.array([
        ref.morphs[m]["allelic_complex"] or m for m in labels
    ])
    acc_1nn_complex = float(np.mean(complex_id[top1] == complex_id))

    # PCA-50 for clean, fast spherical k-Means & Ward clustering
    n_pca = min(50, X.shape[1], n - 1)
    X_pca = l2_normalize(PCA(n_components=n_pca, random_state=seed).fit_transform(X))

    km_labels = KMeans(n_clusters=n_classes, n_init=10, random_state=seed).fit_predict(X_pca)
    ward_labels = AgglomerativeClustering(n_clusters=n_classes, linkage="ward").fit_predict(X_pca)

    out: dict[str, Any] = {
        "n_listings": int(n),
        "n_morphs": int(n_classes),
        "restricted_to_test": bool(restrict_to_test),
        "loo_1nn_acc": round(acc_1nn, 4),
        "loo_10nn_acc": round(acc_10nn, 4),
        "loo_1nn_complex_acc": round(acc_1nn_complex, 4),
        "kmeans_ami": round(float(adjusted_mutual_info_score(y_true, km_labels)), 4),
        "kmeans_nmi": round(float(normalized_mutual_info_score(y_true, km_labels)), 4),
        "kmeans_ari": round(float(adjusted_rand_score(y_true, km_labels)), 4),
        "ward_ami": round(float(adjusted_mutual_info_score(y_true, ward_labels)), 4),
        "ward_nmi": round(float(normalized_mutual_info_score(y_true, ward_labels)), 4),
        "ward_ari": round(float(adjusted_rand_score(y_true, ward_labels)), 4),
    }

    try:
        import hdbscan
        hdb = hdbscan.HDBSCAN(min_cluster_size=25, min_samples=10, metric="euclidean").fit(X_pca[:, :20])
        h_lbl = hdb.labels_
        non_noise = h_lbl >= 0
        out["hdbscan_n_clusters"] = int(len(set(h_lbl[non_noise])))
        out["hdbscan_noise_frac"] = round(float(np.mean(~non_noise)), 4)
        if non_noise.sum() > 50 and out["hdbscan_n_clusters"] >= 2:
            out["hdbscan_ami_non_noise"] = round(
                float(adjusted_mutual_info_score(y_true[non_noise], h_lbl[non_noise])), 4
            )
    except Exception:
        pass

    return out


def flag_unsupervised_outliers(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    centroids: np.ndarray,
    morph_names: Sequence[str],
    top_k_per_morph: int = 10,
) -> pd.DataFrame:
    """Flag listings farthest from their own morph centroid (independent label-noise audit)."""
    name_to_idx = {m: i for i, m in enumerate(morph_names)}
    is_single = (listing_df["cohort"] == "single_gene").to_numpy()
    rows = []
    for m in morph_names:
        sub = listing_df[is_single & (listing_df["primary_morph"] == m)]
        if len(sub) < 10:
            continue
        idxs = sub.index.to_numpy()
        vecs = l2_normalize(emb[idxs].astype(np.float64))
        sims_all = vecs @ centroids.T  # (M, 37)
        own_i = name_to_idx[m]
        own_sim = sims_all[:, own_i]
        nearest_i = np.argmax(sims_all, axis=1)
        nearest_sim = sims_all[np.arange(len(idxs)), nearest_i]
        # Rank by worst own-similarity
        order = np.argsort(own_sim)[:top_k_per_morph]
        for k in order:
            r = sub.iloc[k]
            rows.append({
                "listing_id": r["listing_id"],
                "labeled_morph": m,
                "nearest_centroid_morph": morph_names[int(nearest_i[k])],
                "own_centroid_cos_sim": round(float(own_sim[k]), 4),
                "nearest_centroid_cos_sim": round(float(nearest_sim[k]), 4),
                "sim_gap": round(float(nearest_sim[k] - own_sim[k]), 4),
                "url": r.get("url", ""),
            })
    return pd.DataFrame(rows).sort_values("sim_gap", ascending=False).reset_index(drop=True)


# -------------------- Publication-Grade Figures --------------------

def plot_fig1_dendrogram(
    dist_mat: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    out_path: str,
    title_prefix: str = "DINOv2-Large (Segmented Foreground Patches)",
) -> None:
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="ward")
    fig, (ax_den, ax_hm) = plt.subplots(1, 2, figsize=(16, 10), gridspec_kw={"width_ratios": [1.0, 1.35]}, dpi=160)

    dend = dendrogram(Z, labels=list(morph_names), orientation="left", ax=ax_den, leaf_font_size=9, color_threshold=0)
    order = dend["leaves"]
    # Color leaf labels by confirmed allelic complex
    for tick in ax_den.get_ymajorticklabels():
        m = tick.get_text()
        c = ref.morphs[m].get("allelic_complex") or "Independent / Other"
        tick.set_color(COMPLEX_COLORS.get(c, "#333333"))
        if c != "Independent / Other":
            tick.set_fontweight("bold")
    ax_den.set_title(f"Ward Dendrogram (Colored by Allelic Complex)\n{title_prefix}", fontsize=11)
    ax_den.set_xlabel("Ward Distance")

    # Reorder similarity matrix to match dendrogram leaf order (bottom->top == leaves[::-1] for imshow top->bottom)
    rev_order = order[::-1]
    sim_ord = (1.0 - dist_mat)[np.ix_(rev_order, rev_order)]
    im = ax_hm.imshow(sim_ord, cmap="viridis", vmin=float(np.percentile(sim_ord, 5)), vmax=1.0)
    ordered_labels = [morph_names[i] for i in rev_order]
    ax_hm.set_xticks(range(len(ordered_labels)))
    ax_hm.set_xticklabels(ordered_labels, rotation=90, fontsize=8)
    ax_hm.set_yticks(range(len(ordered_labels)))
    ax_hm.set_yticklabels(ordered_labels, fontsize=8)
    ax_hm.set_title("Pairwise Unsupervised Cosine Similarity (37 Single-Gene Centroids)", fontsize=11)
    plt.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Cosine Similarity")

    # Legend for complexes
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=col, markersize=8, label=name)
        for name, col in COMPLEX_COLORS.items()
    ]
    ax_den.legend(handles=handles, loc="lower left", fontsize=7.5, framealpha=0.9, title="Allelic Complex")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_genetic_vs_visual(
    centroids: np.ndarray,
    morph_names: Sequence[str],
    ref: MorphGeneticsReference,
    h2_stats: dict[str, Any],
    out_path: str,
) -> None:
    name_to_idx = {m: i for i, m in enumerate(morph_names)}
    gene_mats = ref.sequenced_gene_matrices()
    genes = gene_mats["genes"]

    # Deduplicated 8-gene centroids
    g_vecs = []
    for g in genes:
        ms = [m for m, info in ref.morphs.items() if info.get("mapped_gene") == g]
        g_vecs.append(l2_normalize(centroids[[name_to_idx[m] for m in ms]].mean(axis=0, keepdims=True))[0])
    vis_sim = 1.0 - cosine_distance_matrix(np.stack(g_vecs, axis=0))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    panels = [
        ("Protein Sequence (BLOSUM62 SW)", gene_mats["blosum62_sw_norm"], h2_stats["rsa_8_unique_genes"]["blosum62_sw_norm"]),
        ("Gene Ontology BP+CC (Danio rerio)", gene_mats["go_danio_jaccard"], h2_stats["rsa_8_unique_genes"]["go_danio_jaccard"]),
        ("Composite Pathway (Curated+GO+STRING)", gene_mats["pathway_composite"], h2_stats["rsa_8_unique_genes"]["pathway_composite"]),
    ]
    iu = np.triu_indices(len(genes), k=1)
    for ax, (title, gmat, stat) in zip(axes, panels):
        x = gmat[iu]
        y = vis_sim[iu]
        ax.scatter(x, y, s=55, alpha=0.85, color="#0072b2", edgecolor="white", linewidth=0.5)
        for idx_p in range(len(iu[0])):
            i, j = iu[0][idx_p], iu[1][idx_p]
            # Annotate notable biological pairs
            pair_set = {genes[i], genes[j]}
            if pair_set in ({"TYR", "TYRP1"}, {"TYR", "OCA2"}, {"OCA2", "TYRP1"}, {"EDNRB2", "TFEC"}, {"EDNRB2", "MC1R"}, {"TYR", "GCH2"}, {"MLPH", "OCA2"}):
                ax.annotate(f"{genes[i]}-{genes[j]}", (x[idx_p], y[idx_p]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
        ax.set_title(f"{title}\nMantel Spearman rho={stat['r']:.3f} (p={stat['p_perm_greater']:.4f})", fontsize=10)
        ax.set_xlabel("Biological / Genetic Similarity")
        ax.set_ylabel("Unsupervised Visual Cosine Similarity")
        ax.grid(alpha=0.25)

    fig.suptitle("H2: Unsupervised Visual Similarity vs. Protein Sequence vs. Functional Pathway (8 Sequenced Genes)", fontsize=12, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_visibility_and_epistasis(
    vis_df: pd.DataFrame,
    epi_df: pd.DataFrame,
    h3_summary: dict[str, Any],
    out_path: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=160)

    # Panel A: Unsupervised Visibility vs Supervised v3 Test AP
    valid = vis_df.dropna(subset=["v3_test_ap"])
    if len(valid) >= 5:
        ax1.scatter(valid["shift_l2_from_normal"], valid["v3_test_ap"], s=65, color="#009e73", edgecolor="black", linewidth=0.5)
        for _, r in valid.iterrows():
            ax1.annotate(r["morph"], (r["shift_l2_from_normal"], r["v3_test_ap"]), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
        st = h3_summary.get("visibility_vs_v3", {})
        ax1.set_title(
            f"H3a: Unsupervised Morph Visibility vs. Supervised v3 Test AP\n"
            f"Spearman rho={st.get('spearman_shift_vs_v3_ap', float('nan')):.3f} (p={st.get('spearman_p', float('nan')):.4g})",
            fontsize=10.5,
        )
        ax1.set_xlabel("Unsupervised Shift from Normal ||mu_m - mu_Normal||_2")
        ax1.set_ylabel("Supervised v3 ConvNeXt-Large Held-Out Test AP")
    else:
        top_v = vis_df.head(20)
        ax1.barh(top_v["morph"][::-1], top_v["shift_l2_from_normal"][::-1], color="#009e73")
        ax1.set_title("H3a: Top-20 Morphs by Unsupervised Shift from Normal", fontsize=10.5)
        ax1.set_xlabel("||mu_m - mu_Normal||_2")
    ax1.grid(alpha=0.25)

    # Panel B: Top-12 Epistatic vs Top-8 Most Additive 2-Gene Combos
    if len(epi_df) > 0:
        top_epi = epi_df.head(14)
        bot_epi = epi_df.tail(8)
        show = pd.concat([top_epi, bot_epi], ignore_index=True).drop_duplicates("pair_key")
        show = show.sort_values("normalized_epistasis", ascending=True)
        cat_colors = {
            "allelic_compound": "#d55e00",
            "masking_recessive": "#cc79a7",
            "independent_2gene": "#56b4e9",
        }
        cols = [cat_colors.get(c, "#888888") for c in show["category"]]
        ax2.barh(show["pair_key"], show["normalized_epistasis"], color=cols, edgecolor="black", linewidth=0.4)
        es = h3_summary.get("epistasis_summary", {})
        p_txt = f"allelic vs indep p={es['allelic_vs_independent_norm_p']:.4g}" if "allelic_vs_independent_norm_p" in es else ""
        ax2.set_title(f"H3b: 2-Gene Epistasis Residual (Top Non-Linear vs Most Additive)\n{p_txt}", fontsize=10.5)
        ax2.set_xlabel("Normalized Epistasis Residual ||mu_AB - mu_hat_AB|| / (||dA|| + ||dB||)")
        handles = [
            plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=col, markersize=9, label=lbl)
            for lbl, col in [
                ("Allelic Compound", "#d55e00"),
                ("Masking Recessive", "#cc79a7"),
                ("Independent 2-Gene", "#56b4e9"),
            ]
        ]
        ax2.legend(handles=handles, loc="lower right", fontsize=8.5)
        ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_color_vs_pattern(
    color_vis_df: pd.DataFrame,
    pattern_vis_df: pd.DataFrame,
    ref: MorphGeneticsReference,
    out_path: str,
) -> None:
    m = color_vis_df[["morph", "shift_l2_from_normal"]].rename(columns={"shift_l2_from_normal": "color_shift"}).merge(
        pattern_vis_df[["morph", "shift_l2_from_normal"]].rename(columns={"shift_l2_from_normal": "pattern_shift"}),
        on="morph",
    )
    vis_class_colors = {
        "color_dominant": "#e69f00",
        "pattern_dominant": "#0072b2",
        "white_spotting": "#cc79a7",
        "color_and_pattern": "#009e73",
        "subtle_modifier": "#888888",
    }
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=160)
    for vc, col in vis_class_colors.items():
        sub = m[m["morph"].map(lambda x: ref.morphs[x]["visual_class"] == vc)]
        if len(sub) == 0:
            continue
        ax.scatter(sub["color_shift"], sub["pattern_shift"], s=80, color=col, label=vc.replace("_", " ").title(), edgecolor="black", linewidth=0.5)
    for _, r in m.iterrows():
        mg = ref.morphs[r["morph"]].get("mapped_gene")
        lbl = f"{r['morph']} ({mg})" if mg else r["morph"]
        ax.annotate(lbl, (r["color_shift"], r["pattern_shift"]), fontsize=8, xytext=(4, 3), textcoords="offset points")

    ax.set_xlabel("Color Shift from Normal (Masked CIELAB+HSV Foreground Distance)", fontsize=10.5)
    ax.set_ylabel("Pattern Shift from Normal (Segmented Grayscale DINOv2 Distance)", fontsize=10.5)
    ax.set_title("H4: Unsupervised Color vs. Pattern Disentanglement Across All 36 Ball Python Morphs", fontsize=12)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_umap(
    listing_df: pd.DataFrame,
    emb: np.ndarray,
    ref: MorphGeneticsReference,
    out_png: str,
    out_html: str | None = None,
    seed: int = 42,
) -> None:
    mask = (listing_df["cohort"] == "single_gene").to_numpy() & listing_df["in_balanced_single"].to_numpy()
    sub = listing_df.loc[mask].reset_index(drop=True)
    X = l2_normalize(emb[mask].astype(np.float32))
    n_pca = min(50, X.shape[1], len(X) - 1)
    X_pca = PCA(n_components=n_pca, random_state=seed).fit_transform(X)

    try:
        import umap
        coords = umap.UMAP(n_neighbors=25, min_dist=0.2, metric="cosine", random_state=seed).fit_transform(X_pca)
        method_name = "UMAP"
    except Exception:
        from sklearn.manifold import TSNE
        coords = TSNE(n_components=2, perplexity=35, metric="cosine", init="pca", random_state=seed).fit_transform(X_pca)
        method_name = "t-SNE"

    sub["x"] = coords[:, 0]
    sub["y"] = coords[:, 1]
    sub["complex_group"] = sub["primary_morph"].map(lambda m: ref.morphs[m].get("allelic_complex") or "Independent / Other")
    sub["pathway_group"] = sub["primary_morph"].map(lambda m: ref.morphs[m].get("pathway_group") or "unmapped")

    fig, ax = plt.subplots(figsize=(12, 9), dpi=160)
    # Plot independent background first
    bg = sub[sub["complex_group"] == "Independent / Other"]
    ax.scatter(bg["x"], bg["y"], s=6, alpha=0.22, color="#999999", label="Independent / Other", rasterized=True)
    for cname, col in COMPLEX_COLORS.items():
        if cname == "Independent / Other":
            continue
        grp = sub[sub["complex_group"] == cname]
        if len(grp) > 0:
            ax.scatter(grp["x"], grp["y"], s=11, alpha=0.65, color=col, label=cname, rasterized=True)

    # Annotate median 2D coordinates of each morph
    for m, grp in sub.groupby("primary_morph"):
        mx, my = float(grp["x"].median()), float(grp["y"].median())
        ax.text(mx, my, str(m), fontsize=7.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="gray", alpha=0.78))

    ax.set_title(f"{method_name} of Balanced Single-Gene Snakes ({len(sub):,} Unique Listings) — DINOv2 Segmented Patches", fontsize=12)
    ax.set_xlabel(f"{method_name}-1")
    ax.set_ylabel(f"{method_name}-2")
    ax.legend(loc="best", fontsize=8, markerscale=2.0, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    if out_html:
        try:
            import plotly.express as px
            fig_pl = px.scatter(
                sub,
                x="x",
                y="y",
                color="complex_group",
                hover_data=["listing_id", "primary_morph", "pathway_group", "price", "birth"],
                title=f"Interactive Ball Python Unsupervised Morphospace ({method_name}, {len(sub):,} listings)",
                opacity=0.65,
            )
            fig_pl.update_traces(marker=dict(size=5))
            fig_pl.write_html(out_html)
        except Exception:
            pass


def plot_fig6_backbone_comparison(summary_rows: list[dict[str, Any]], out_path: str) -> None:
    df = pd.DataFrame(summary_rows)
    if len(df) == 0:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    metrics = [
        ("h1_auroc_excl_spider", "H1: Allelic Complex AUROC\n(Confirmed Excl. Spider)"),
        ("h2_pathway_8gene_rho", "H2: Pathway Composite Mantel rho\n(8 Unique Sequenced Genes)"),
        ("h4_loo_10nn_acc", "H4: Unsupervised 10-NN Morph Acc\n(Balanced Single-Gene Listings)"),
    ]
    colors = ["#0072b2", "#56b4e9", "#009e73", "#e69f00", "#cc79a7", "#d55e00", "#332288"]
    for ax, (col, title) in zip(axes, metrics):
        vals = df[col].fillna(0.0).to_numpy()
        bars = ax.barh(df["representation"], vals, color=colors[: len(df)], edgecolor="black", linewidth=0.4)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    results: dict[str, Any],
    primary_rep: str,
    out_md: str,
) -> None:
    lines = [
        "# Unsupervised Visual-Genetic Morphospace Results Summary",
        "",
        f"- **Primary Unsupervised Representation:** `{primary_rep}`",
        f"- **Unique Listings Analyzed:** {results['dataset']['total_listings']:,} "
        f"(Cohort A single-gene: {results['dataset']['single_gene_listings']:,}; "
        f"Cohort B 2-gene: {results['dataset']['two_gene_listings']:,})",
        "",
        "## 1. Cross-Backbone Benchmark (H1 / H2 / H4)",
        "",
        "| Representation | H1 Allelic AUROC (All) | H1 Allelic AUROC (Excl. Spider) | H1 Perm p | H2 Seq BLOSUM rho (8g) | H2 Pathway rho (8g) | H2 Pathway p (8g) | H4 1-NN | H4 10-NN | H4 k-Means AMI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results["backbone_comparison"]:
        lines.append(
            f"| `{r['representation']}` | {r['h1_auroc_all']:.3f} | {r['h1_auroc_excl_spider']:.3f} | "
            f"{r['h1_perm_p_excl_spider']:.4f} | {r['h2_seq_8gene_rho']:.3f} | {r['h2_pathway_8gene_rho']:.3f} | "
            f"{r['h2_pathway_8gene_p']:.4f} | {r['h4_loo_1nn_acc']:.3f} | {r['h4_loo_10nn_acc']:.3f} | {r['h4_kmeans_ami']:.3f} |"
        )

    p = results["per_representation"][primary_rep]
    lines += [
        "",
        f"## 2. H1 Allelic Pair Nearest-Neighbor Ranks (`{primary_rep}`)",
        "",
        "| Complex / Group | Morph A | Morph B | Cosine Dist | Rank B from A (/36) | Rank A from B (/36) | Mean Rank |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(p["h1_allelic"]["pair_nearest_neighbor_ranks"], key=lambda x: x["mean_rank_of_36"]):
        lines.append(
            f"| {row['group']} | {row['morph_a']} | {row['morph_b']} | {row['cosine_dist']:.4f} | "
            f"{row['rank_b_from_a']} | {row['rank_a_from_b']} | {row['mean_rank_of_36']:.1f} |"
        )

    lines += [
        "",
        f"## 3. H2 Dosage & EDNRB2 Severity Series (`{primary_rep}`)",
        "",
        "### Pastel Dosage (`Normal -> Pastel -> Super Pastel`)",
        f"```json\n{json.dumps(p['h2_molecular']['dosage_pastel_series'], indent=2)}\n```",
        "### EDNRB2 Variant Severity Series",
        f"```json\n{json.dumps(p['h2_molecular']['ednrb2_severity_series'], indent=2)}\n```",
        "",
        f"## 4. H3 Morph Visibility & 2-Gene Epistasis (`{primary_rep}`)",
        f"```json\n{json.dumps(p['h3_visibility_epistasis'], indent=2)}\n```",
        "",
        f"## 5. Multi-Gene Genotype RSA (`{primary_rep}`)",
        f"```json\n{json.dumps(p['multigene_rsa'], indent=2)}\n```",
    ]
    if "background_confounder_audit" in results:
        lines += [
            "",
            "## 6. Background & Framing Confounder Audit",
            f"```json\n{json.dumps(results['background_confounder_audit'], indent=2)}\n```",
        ]

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--embed-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--metadata", default="unsupervised_genetics/morph_genetics_metadata.json")
    p.add_argument("--mask-meta", default=None, help="Optional mask_metadata.parquet for framing confounder audit")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ref = MorphGeneticsReference(args.metadata)
    manifest = pd.read_csv(args.manifest, dtype={"index": str, "listing_id": str}, low_memory=False)
    morph_names = [c for c in manifest.columns if c in ref.morphs]
    print(f"Loaded manifest: {len(manifest):,} images | {manifest['listing_id'].nunique():,} listings | {len(morph_names)} morphs", flush=True)

    # First compute held-out test per-morph AP from v3_convnext_ref if present
    v3_test_ap: dict[str, float] | None = None
    v3_path = os.path.join(args.embed_dir, "v3_convnext_ref.npz")
    if os.path.exists(v3_path):
        z_v3 = np.load(v3_path, allow_pickle=False)
        if "probs" in z_v3 and "labels" in z_v3:
            v3_labels = [str(x) for x in z_v3["labels"]]
            l_df, _, l_probs = pool_by_listing(manifest, z_v3["embeddings"], probs=z_v3["probs"])
            test_mask = (l_df["split"] == "test").to_numpy()
            if test_mask.sum() > 100 and l_probs is not None:
                v3_test_ap = {}
                for j, lbl in enumerate(v3_labels):
                    if lbl in l_df.columns:
                        y_t = l_df.loc[test_mask, lbl].to_numpy(dtype=np.int32)
                        if y_t.sum() > 0:
                            v3_test_ap[lbl] = float(average_precision_score(y_t, l_probs[test_mask, j]))
                print(f"Computed held-out test listing AP for {len(v3_test_ap)} morphs from v3 reference.", flush=True)

    per_rep_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    cached_for_plots: dict[str, Any] = {}

    for rep_name, fname in REPRESENTATION_FILES:
        fpath = os.path.join(args.embed_dir, fname)
        if not os.path.exists(fpath):
            print(f"Skipping missing representation: {rep_name} ({fname})", flush=True)
            continue

        print(f"\n=== Analyzing representation: {rep_name} ===", flush=True)
        z = np.load(fpath, allow_pickle=False)
        emb_img = z["embeddings"]
        if len(emb_img) != len(manifest):
            raise ValueError(f"Row mismatch for {rep_name}: {len(emb_img)} vs manifest {len(manifest)}")

        listing_df, emb_list, _ = pool_by_listing(manifest, emb_img)
        is_v3 = rep_name == "v3_convnext_ref"

        # Strictly restrict supervised v3 reference to unseen test split to avoid train memorization
        if is_v3 and (listing_df["split"] == "test").sum() > 500:
            eval_mask = (listing_df["split"] == "test").to_numpy()
            eval_df = listing_df.loc[eval_mask].reset_index(drop=True)
            eval_emb = emb_list[eval_mask]
            print(f"  (Restricted supervised v3 strictly to held-out test split: {len(eval_df):,} listings)", flush=True)
        else:
            eval_df = listing_df
            eval_emb = emb_list

        centroids, morph_counts = compute_morph_centroids(eval_df, eval_emb, morph_names, trim_fraction=0.0)
        centroids_trim, _ = compute_morph_centroids(eval_df, eval_emb, morph_names, trim_fraction=0.10)
        dist_mat = cosine_distance_matrix(centroids)
        dist_mat_trim = cosine_distance_matrix(centroids_trim)

        h1 = evaluate_h1_allelic(dist_mat, morph_names, ref, n_perm=args.n_perm, seed=args.seed)
        h1_trim = evaluate_h1_allelic(dist_mat_trim, morph_names, ref, n_perm=min(args.n_perm, 2000), seed=args.seed)
        h2 = evaluate_h2_molecular_and_dosage(
            eval_df, eval_emb, centroids, morph_names, ref, n_perm=args.n_perm, n_boot=args.n_boot, seed=args.seed
        )
        vis_df, epi_df, h3_stats = evaluate_h3_visibility_and_epistasis(
            eval_df, eval_emb, centroids, morph_names, v3_test_ap=v3_test_ap
        )
        mg_rsa = evaluate_multigene_genotype_rsa(eval_df, eval_emb, morph_names, ref, seed=args.seed)
        h4 = evaluate_h4_clustering_and_knn(eval_df, eval_emb, morph_names, ref, restrict_to_test=is_v3, seed=args.seed)

        # Save per-representation tables
        vis_df.to_csv(os.path.join(args.out_dir, f"visibility_{rep_name}.csv"), index=False)
        epi_df.to_csv(os.path.join(args.out_dir, f"epistasis_{rep_name}.csv"), index=False)

        per_rep_results[rep_name] = {
            "h1_allelic": h1,
            "h1_allelic_trimmed10": {
                "all_confirmed_auroc": h1_trim["all_confirmed_complexes"]["auroc"],
                "excl_spider_auroc": h1_trim["confirmed_excl_spider"]["auroc"],
            },
            "h2_molecular": h2,
            "h3_visibility_epistasis": h3_stats,
            "multigene_rsa": mg_rsa,
            "h4_clustering_knn": h4,
        }
        summary_rows.append({
            "representation": rep_name,
            "h1_auroc_all": h1["all_confirmed_complexes"]["auroc"],
            "h1_auroc_excl_spider": h1["confirmed_excl_spider"]["auroc"],
            "h1_perm_p_excl_spider": h1["confirmed_excl_spider"]["perm_p"],
            "h1_spider_only_auroc": h1["spider_complex_only"]["auroc"],
            "h2_seq_8gene_rho": h2["rsa_8_unique_genes"]["blosum62_sw_norm"]["r"],
            "h2_go_8gene_rho": h2["rsa_8_unique_genes"]["go_danio_jaccard"]["r"],
            "h2_pathway_8gene_rho": h2["rsa_8_unique_genes"]["pathway_composite"]["r"],
            "h2_pathway_8gene_p": h2["rsa_8_unique_genes"]["pathway_composite"]["p_perm_greater"],
            "h2_pathway_10morph_rho": h2["rsa_10_sequenced_morphs"]["pathway_composite"]["r"],
            "h3_vis_vs_v3_rho": h3_stats["visibility_vs_v3"].get("spearman_shift_vs_v3_ap", float("nan")),
            "h4_loo_1nn_acc": h4.get("loo_1nn_acc", float("nan")),
            "h4_loo_10nn_acc": h4.get("loo_10nn_acc", float("nan")),
            "h4_kmeans_ami": h4.get("kmeans_ami", float("nan")),
        })
        cached_for_plots[rep_name] = {
            "listing_df": eval_df,
            "emb": eval_emb,
            "centroids": centroids,
            "dist_mat": dist_mat,
            "vis_df": vis_df,
            "epi_df": epi_df,
            "h2": h2,
            "h3": h3_stats,
        }
        print(
            f"  H1 AUROC (all / excl Spider): {h1['all_confirmed_complexes']['auroc']:.3f} / "
            f"{h1['confirmed_excl_spider']['auroc']:.3f} (p={h1['confirmed_excl_spider']['perm_p']:.4f}) | "
            f"H2 8g Pathway rho={h2['rsa_8_unique_genes']['pathway_composite']['r']:.3f} vs Seq rho={h2['rsa_8_unique_genes']['blosum62_sw_norm']['r']:.3f} | "
            f"H4 10-NN={h4.get('loo_10nn_acc', float('nan')):.3f}",
            flush=True,
        )

    if not per_rep_results:
        raise RuntimeError(f"No embedding .npz files found in {args.embed_dir}")

    primary_rep = "dinov2_seg_rgb_patch" if "dinov2_seg_rgb_patch" in per_rep_results else next(iter(per_rep_results))
    prim_obj = cached_for_plots[primary_rep]

    # Unsupervised outlier audit (independent label-noise check)
    outliers_df = flag_unsupervised_outliers(prim_obj["listing_df"], prim_obj["emb"], prim_obj["centroids"], morph_names)
    outliers_df.to_csv(os.path.join(args.out_dir, "unsupervised_outlier_listings.csv"), index=False)

    # Background / foreground-area confounder audit
    confounder_audit: dict[str, Any] = {}
    if "dinov2_seg_rgb_patch" in per_rep_results and "dinov2_raw_rgb_cls" in per_rep_results:
        seg_p = per_rep_results["dinov2_seg_rgb_patch"]
        raw_c = per_rep_results["dinov2_raw_rgb_cls"]
        confounder_audit["delta_seg_patch_minus_raw_cls"] = {
            "h1_auroc_excl_spider": round(seg_p["h1_allelic"]["confirmed_excl_spider"]["auroc"] - raw_c["h1_allelic"]["confirmed_excl_spider"]["auroc"], 4),
            "h2_pathway_8gene_rho": round(seg_p["h2_molecular"]["rsa_8_unique_genes"]["pathway_composite"]["r"] - raw_c["h2_molecular"]["rsa_8_unique_genes"]["pathway_composite"]["r"], 4),
            "h4_loo_10nn_acc": round(seg_p["h4_clustering_knn"]["loo_10nn_acc"] - raw_c["h4_clustering_knn"]["loo_10nn_acc"], 4),
            "h4_kmeans_ami": round(seg_p["h4_clustering_knn"]["kmeans_ami"] - raw_c["h4_clustering_knn"]["kmeans_ami"], 4),
        }
    if args.mask_meta and os.path.exists(args.mask_meta):
        mm = pd.read_parquet(args.mask_meta)
        m_fg = manifest[["index", "cohort", "primary_morph"]].merge(mm[["index", "fg_fraction", "mask_fallback"]], on="index", how="inner")
        m_fg = m_fg[m_fg["cohort"] == "single_gene"].groupby("primary_morph").agg(
            mean_fg=("fg_fraction", "mean"),
            fallback_rate=("mask_fallback", "mean"),
        ).reset_index().rename(columns={"primary_morph": "morph"})
        v_fg = prim_obj["vis_df"].merge(m_fg, on="morph", how="inner")
        if len(v_fg) >= 5:
            rho_fg, p_fg = spearmanr(v_fg["mean_fg"], v_fg["shift_l2_from_normal"])
            confounder_audit["fg_fraction_vs_visibility_spearman"] = {"rho": round(float(rho_fg), 4), "p": float(p_fg)}

    # Generate all 6 figures
    print("\nGenerating publication-ready figures...", flush=True)
    plot_fig1_dendrogram(prim_obj["dist_mat"], morph_names, ref, os.path.join(args.out_dir, "fig1_allelic_dendrogram_heatmap.png"))
    plot_fig2_genetic_vs_visual(prim_obj["centroids"], morph_names, ref, prim_obj["h2"], os.path.join(args.out_dir, "fig2_genetic_vs_visual_rsa.png"))
    plot_fig3_visibility_and_epistasis(prim_obj["vis_df"], prim_obj["epi_df"], prim_obj["h3"], os.path.join(args.out_dir, "fig3_visibility_and_epistasis.png"))
    if "cielab_fg_color" in cached_for_plots and "dinov2_seg_gray_patch" in cached_for_plots:
        plot_fig4_color_vs_pattern(
            cached_for_plots["cielab_fg_color"]["vis_df"],
            cached_for_plots["dinov2_seg_gray_patch"]["vis_df"],
            ref,
            os.path.join(args.out_dir, "fig4_color_vs_pattern_morphospace.png"),
        )
    plot_fig5_umap(
        prim_obj["listing_df"],
        prim_obj["emb"],
        ref,
        out_png=os.path.join(args.out_dir, "fig5_umap_morphospace.png"),
        out_html=os.path.join(args.out_dir, "fig5_umap_interactive.html"),
        seed=args.seed,
    )
    plot_fig6_backbone_comparison(summary_rows, os.path.join(args.out_dir, "fig6_backbone_comparison.png"))

    pd.DataFrame(summary_rows).to_csv(os.path.join(args.out_dir, "backbone_comparison.csv"), index=False)

    full_results = {
        "dataset": {
            "total_images": int(len(manifest)),
            "total_listings": int(manifest["listing_id"].nunique()),
            "single_gene_listings": int(manifest.loc[manifest["cohort"] == "single_gene", "listing_id"].nunique()),
            "two_gene_listings": int(manifest.loc[manifest["cohort"] == "two_gene", "listing_id"].nunique()),
            "num_morphs": int(len(morph_names)),
        },
        "primary_representation": primary_rep,
        "backbone_comparison": summary_rows,
        "background_confounder_audit": confounder_audit,
        "per_representation": per_rep_results,
    }
    with open(os.path.join(args.out_dir, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)
    write_markdown_report(full_results, primary_rep, os.path.join(args.out_dir, "results_summary.md"))
    print(f"\nAnalysis complete! Summary -> {os.path.join(args.out_dir, 'results_summary.md')}", flush=True)


if __name__ == "__main__":
    main()
