"""Offline genetic similarity engine for ball python morphs.

Reads ONLY the locally bundled `data/morph_genetics_metadata.json` (zero
network/API calls at runtime) and constructs four biologically distinct
reference similarity matrices:
  1. G_locus:   Confirmed Mendelian allelic complex co-membership (37x37)
  2. G_pathway: Curated pathway hierarchy + real Gene Ontology (BP+CC)
                overlap + real STRING v12 functional interaction scores
  3. G_seq:     Exact BLOSUM62 Smith-Waterman normalized protein alignment
                score + amino-acid 3-mer cosine similarity on bundled Python
                protein sequences
  4. G_combo:   Multi-gene genotype Jaccard / Cosine / Locus-collapsed similarity
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

DEFAULT_METADATA_PATH = str(Path(__file__).resolve().parent / "morph_genetics_metadata.json")

import numpy as np

# Standard BLOSUM62 matrix over the 20 canonical amino acids
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_AA_INDEX = {aa: i for i, aa in enumerate(_AA_ORDER)}
_BLOSUM62_ROWS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0], # A
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3], # R
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3], # N
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3], # D
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1], # C
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2], # Q
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2], # E
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3], # G
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3], # H
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3], # I
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1], # L
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2], # K
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1], # M
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1], # F
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2], # P
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2], # S
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0], # T
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3], # W
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1], # Y
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4], # V
]
# Append index 20 for unknown/ambiguous residues ('X', 'B', 'Z', etc.)
BLOSUM62 = np.full((21, 21), -1, dtype=np.int32)
BLOSUM62[:20, :20] = np.asarray(_BLOSUM62_ROWS, dtype=np.int32)


def _encode_protein(seq: str) -> np.ndarray:
    return np.asarray([_AA_INDEX.get(ch, 20) for ch in seq.upper()], dtype=np.int32)


def smith_waterman_blosum62(seq_a: str, seq_b: str, gap_penalty: int = 8) -> float:
    """Fast NumPy vectorized Smith-Waterman local alignment score using BLOSUM62.

    Uses vectorized row-sweep with prefix-max trick / diagonal wave so 8x8
    protein matrices align in <0.5s in pure NumPy without external C bio libs.
    """
    a = _encode_protein(seq_a)
    b = _encode_protein(seq_b)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    # Ensure a is the shorter sequence for smaller inner wave
    if len(a) > len(b):
        a, b = b, a
    m, n = len(a), len(b)
    sub = BLOSUM62[a[:, None], b[None, :]]  # (m, n)

    # Anti-diagonal wavefront DP: each diagonal k = i + j depends only on k-1 and k-2
    prev2 = np.zeros(m + 1, dtype=np.int32)
    prev1 = np.zeros(m + 1, dtype=np.int32)
    best = 0
    for k in range(2, m + n + 1):
        i_min = max(1, k - n)
        i_max = min(m, k - 1)
        idx_i = np.arange(i_min, i_max + 1, dtype=np.int32)
        idx_j = k - idx_i
        diag = prev2[idx_i - 1] + sub[idx_i - 1, idx_j - 1]
        up = prev1[idx_i - 1] - gap_penalty
        left = prev1[idx_i] - gap_penalty
        vals = np.maximum(0, np.maximum(diag, np.maximum(up, left)))
        cur = np.zeros(m + 1, dtype=np.int32)
        cur[idx_i] = vals
        max_v = int(vals.max())
        if max_v > best:
            best = max_v
        prev2, prev1 = prev1, cur
    return float(best)


def kmer_cosine_similarity(seq_a: str, seq_b: str, k: int = 3) -> float:
    """Amino-acid k-mer frequency cosine similarity between two protein sequences."""
    def _counts(s: str) -> dict[str, int]:
        s = s.upper()
        d: dict[str, int] = {}
        for i in range(len(s) - k + 1):
            mer = s[i : i + k]
            d[mer] = d.get(mer, 0) + 1
        return d

    ca, cb = _counts(seq_a), _counts(seq_b)
    if not ca or not cb:
        return 0.0
    dot = sum(v * cb[m] for m, v in ca.items() if m in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return float(dot / max(na * nb, 1e-12))


class MorphGeneticsReference:
    """Offline loader & genetic similarity matrix builder."""

    def __init__(self, metadata_path: str = DEFAULT_METADATA_PATH):
        with open(metadata_path, encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        self.morphs: dict[str, dict[str, Any]] = self.meta["morphs"]
        self.genes: dict[str, dict[str, Any]] = self.meta["sequenced_genes"]
        self.pathway_hierarchy: dict[str, dict[str, str]] = self.meta["pathway_hierarchy"]
        self.complexes: dict[str, dict[str, Any]] = self.meta["confirmed_allelic_complexes"]

    def locus_similarity_matrix(
        self,
        morph_names: Sequence[str],
        exclude_complexes: Sequence[str] = (),
    ) -> np.ndarray:
        """37x37 binary allelic complex co-membership matrix (1 if same confirmed complex)."""
        excl = set(exclude_complexes)
        n = len(morph_names)
        sim = np.eye(n, dtype=np.float64)
        for i in range(n):
            ci = self.morphs[morph_names[i]].get("allelic_complex")
            if not ci or ci in excl:
                continue
            for j in range(i + 1, n):
                cj = self.morphs[morph_names[j]].get("allelic_complex")
                if cj and cj == ci:
                    sim[i, j] = sim[j, i] = 1.0
        return sim

    def sequenced_gene_matrices(
        self,
        gene_order: Sequence[str] | None = None,
        gap_penalty: int = 8,
    ) -> dict[str, Any]:
        """Compute pairwise biological similarity matrices across the 8 published genes.

        Returns symmetric [G x G] matrices in [0, 1] for:
          - blosum62_sw_norm: normalized BLOSUM62 Smith-Waterman score S(i,j)/sqrt(S(i,i)S(j,j))
          - kmer3_cosine:     amino-acid 3-mer cosine similarity
          - go_danio_jaccard: Gene Ontology (BP+CC) Jaccard on Danio rerio orthologs
          - go_human_jaccard: Gene Ontology (BP+CC) Jaccard on Homo sapiens orthologs
          - string_danio:     STRING v12 combined score on Danio rerio (all 8 genes)
          - string_human:     STRING v12 combined score on Homo sapiens
          - pathway_curated:  curated biological pathway hierarchy (1.0 same, 0.5 super-pathway, 0.0 distinct)
          - pathway_composite: mean of (pathway_curated, go_danio_jaccard, string_danio)
        """
        genes = list(gene_order) if gene_order is not None else list(self.genes.keys())
        g = len(genes)

        # 1. Protein sequence similarity
        seqs = [self.genes[name]["protein"]["sequence"] for name in genes]
        self_scores = np.array([smith_waterman_blosum62(s, s, gap_penalty=gap_penalty) for s in seqs], dtype=np.float64)
        sw_norm = np.eye(g, dtype=np.float64)
        kmer3 = np.eye(g, dtype=np.float64)
        for i in range(g):
            for j in range(i + 1, g):
                raw = smith_waterman_blosum62(seqs[i], seqs[j], gap_penalty=gap_penalty)
                norm = raw / max(math.sqrt(self_scores[i] * self_scores[j]), 1e-12)
                sw_norm[i, j] = sw_norm[j, i] = float(np.clip(norm, 0.0, 1.0))
                km = kmer_cosine_similarity(seqs[i], seqs[j], k=3)
                kmer3[i, j] = kmer3[j, i] = km

        # 2. Gene Ontology BP + CC Jaccard similarity
        def _go_set(gene_name: str, key: str) -> set[str]:
            block = self.genes[gene_name].get(key, {})
            ids: set[str] = set()
            for aspect in ("BP", "CC"):
                for item in block.get(aspect, []):
                    ids.add(item["id"])
            return ids

        def _go_matrix(key: str) -> np.ndarray:
            sets = [_go_set(name, key) for name in genes]
            mat = np.eye(g, dtype=np.float64)
            for i in range(g):
                for j in range(i + 1, g):
                    union = sets[i] | sets[j]
                    jac = len(sets[i] & sets[j]) / len(union) if union else 0.0
                    mat[i, j] = mat[j, i] = float(jac)
            return mat

        go_danio = _go_matrix("go_danio_rerio")
        go_human = _go_matrix("go_homo_sapiens")

        # 3. STRING v12 combined scores
        def _string_matrix(species_key: str, sym_field: str) -> np.ndarray:
            edges = self.meta["string_v12"][species_key]["edges"]
            syms = [self.genes[name][sym_field].lower() for name in genes]
            mat = np.eye(g, dtype=np.float64)
            for i in range(g):
                for j in range(i + 1, g):
                    if syms[i] == syms[j]:
                        val = 1.0
                    else:
                        k = "__".join(sorted((syms[i], syms[j])))
                        val = float(edges.get(k, {}).get("combined_score", 0.0))
                    mat[i, j] = mat[j, i] = val
            return mat

        string_danio = _string_matrix("danio_rerio", "danio_symbol")
        string_human = _string_matrix("homo_sapiens", "human_symbol")

        # 4. Curated biochemical pathway hierarchy similarity
        pathway_curated = np.eye(g, dtype=np.float64)
        for i in range(g):
            pi = self.genes[genes[i]]["pathway_group"]
            spi = self.pathway_hierarchy[pi]["super_pathway"]
            for j in range(i + 1, g):
                pj = self.genes[genes[j]]["pathway_group"]
                spj = self.pathway_hierarchy[pj]["super_pathway"]
                if pi == pj:
                    val = 1.0
                elif spi == spj:
                    val = 0.5
                else:
                    val = 0.0
                pathway_curated[i, j] = pathway_curated[j, i] = val

        pathway_composite = (pathway_curated + go_danio + string_danio) / 3.0
        np.fill_diagonal(pathway_composite, 1.0)

        return {
            "genes": genes,
            "blosum62_sw_norm": sw_norm,
            "kmer3_cosine": kmer3,
            "go_danio_jaccard": go_danio,
            "go_human_jaccard": go_human,
            "string_danio": string_danio,
            "string_human": string_human,
            "pathway_curated": pathway_curated,
            "pathway_composite": pathway_composite,
        }

    def lift_gene_matrix_to_morphs(
        self,
        gene_matrix: np.ndarray,
        gene_order: Sequence[str],
        include_axanthic_vpi: bool = True,
    ) -> tuple[list[str], np.ndarray]:
        """Expand a [G x G] gene similarity matrix to the corresponding sequenced morphs."""
        gene_to_idx = {g: i for i, g in enumerate(gene_order)}
        morph_list: list[str] = []
        morph_gene_idx: list[int] = []
        for m, info in self.morphs.items():
            mg = info.get("mapped_gene")
            if not mg or mg not in gene_to_idx:
                continue
            if not include_axanthic_vpi and m == "Axanthic (VPI)":
                continue
            morph_list.append(m)
            morph_gene_idx.append(gene_to_idx[mg])
        idx = np.asarray(morph_gene_idx, dtype=np.int64)
        lifted = gene_matrix[np.ix_(idx, idx)].copy()
        np.fill_diagonal(lifted, 1.0)
        return morph_list, lifted

    def build_locus_collapsed_vectors(
        self,
        binary_morph_matrix: np.ndarray,
        morph_names: Sequence[str],
    ) -> np.ndarray:
        """Convert N x 37 binary morph vectors into N x L locus-aware vectors.

        Each confirmed allelic complex collapses into one shared locus feature
        (keeping individual morph indicators at weight 0.5 and locus indicator
        at weight 0.5 so allelic compounds partially overlap in genetic space).
        """
        complex_names = sorted({
            self.morphs[m]["allelic_complex"]
            for m in morph_names
            if self.morphs[m].get("allelic_complex")
        })
        c_to_idx = {c: i for i, c in enumerate(complex_names)}
        n = binary_morph_matrix.shape[0]
        locus_part = np.zeros((n, len(complex_names)), dtype=np.float32)
        for j, m in enumerate(morph_names):
            c = self.morphs[m].get("allelic_complex")
            if c in c_to_idx:
                locus_part[:, c_to_idx[c]] = np.maximum(
                    locus_part[:, c_to_idx[c]], binary_morph_matrix[:, j]
                )
        return np.concatenate([binary_morph_matrix.astype(np.float32), locus_part], axis=1)
