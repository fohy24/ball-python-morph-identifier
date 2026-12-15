"""One-time offline metadata bundler for ball python morph genetics.

Fetches real protein sequences (NCBI Entrez: Python regius where deposited,
falling back to congeneric RefSeq Python bivittatus), real STRING v12
functional interaction scores (Danio rerio multi-chromatophore vertebrate
covering all 8 genes + Homo sapiens cross-check), and real Gene Ontology (GO)
annotations (MyGene.info / UniProt), then writes a completely self-contained,
offline-reproducible `data/morph_genetics_metadata.json`.

Once `data/morph_genetics_metadata.json` is committed, NO downstream script
or Colab run ever calls external biological APIs.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

USER_AGENT = "ball-python-morph-identifier/1.0 (academic-research)"


def _http_get_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def _parse_fasta(fasta_text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header = None
    chunks: list[str] = []
    for line in fasta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header = line[1:]
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


# Canonical metadata for all 8 peer-reviewed Python regius morph genes
SEQUENCED_GENES_SPEC: dict[str, dict[str, Any]] = {
    "TYR": {
        "full_name": "Tyrosinase",
        "pathway_group": "melanin_synthesis",
        "pathway_description": "Rate-limiting enzyme in melanin biosynthesis (melanosome lumen; OCA1).",
        "omia_id": "OMIA:000202-51751",
        "citation": "Brown et al. (2022) PLOS ONE, doi:10.1371/journal.pone.0276376",
        "variant_summary": "Missense and non-coding loss-of-function variants associated with Albino (plus Candy/Toffee alleles).",
        "ncbi_queries": [
            'txid51751[Organism] AND (TYR[Gene] OR tyrosinase[Title]) NOT partial[Title]',
            'txid176946[Organism] AND TYR[Gene] AND refseq[Filter]',
            'txid176946[Organism] AND tyrosinase[Title] AND refseq[Filter]',
        ],
        "expected_len_range": (450, 620),
        "danio_symbol": "tyr",
        "human_symbol": "TYR",
    },
    "OCA2": {
        "full_name": "OCA2 melanosomal transmembrane protein (P protein)",
        "pathway_group": "melanin_synthesis",
        "pathway_description": "Melanosomal chloride/pH regulator essential for tyrosinase activity and melanin synthesis (OCA2).",
        "omia_id": "OMIA:000203-51751",
        "citation": "Brown et al. (2022) PLOS ONE, doi:10.1371/journal.pone.0276376",
        "variant_summary": "Genomic deletion associated with Lavender Albino.",
        "ncbi_queries": [
            'txid51751[Organism] AND (OCA2[Gene] OR "P protein"[Title] OR "oculocutaneous albinism"[Title]) NOT partial[Title]',
            'txid176946[Organism] AND OCA2[Gene] AND refseq[Filter]',
            'txid176946[Organism] AND "P protein"[Title] AND refseq[Filter]',
        ],
        "expected_len_range": (700, 950),
        "danio_symbol": "oca2",
        "human_symbol": "OCA2",
    },
    "TYRP1": {
        "full_name": "Tyrosinase-related protein 1",
        "pathway_group": "melanin_synthesis",
        "pathway_description": "Melanogenic enzyme stabilizing tyrosinase and catalyzing DHICA oxidation (paralog of TYR; OCA3).",
        "omia_id": "Brown_2022_TYRP1",
        "citation": "Brown et al. (2022) PLOS ONE, doi:10.1371/journal.pone.0276376",
        "variant_summary": "Missense variant (R305H) and putative exon 6-7 deletion associated with Ultramel.",
        "ncbi_queries": [
            'txid51751[Organism] AND (TYRP1[Gene] OR "tyrosinase-related protein 1"[Title]) NOT partial[Title]',
            'txid176946[Organism] AND TYRP1[Gene] AND refseq[Filter]',
            'txid176946[Organism] AND "tyrosinase-related protein 1"[Title] AND refseq[Filter]',
        ],
        "expected_len_range": (450, 620),
        "danio_symbol": "tyrp1b",
        "human_symbol": "TYRP1",
    },
    "EDNRB2": {
        "full_name": "Endothelin receptor type B2",
        "pathway_group": "neural_crest_chromatophore",
        "pathway_description": "G-protein-coupled endothelin receptor regulating neural-crest chromatophore migration and survival.",
        "omia_id": "OMIA:002701-51751",
        "genbank_nucleotide": "OP589186",
        "citation": "Dao et al. (2023) G3: Genes|Genomes|Genetics (retracted & replaced Oct 2023 as EDNRB2, jkad211)",
        "variant_summary": "Allelic series: Yellow Belly (frameshift), Spark/Specter (missense), Gravel/Asphalt (splice-donor).",
        "ncbi_nuccore_cds_acc": "OP589186",
        "ncbi_queries": [
            'txid51751[Organism] AND OP589186[Accession]',
            'txid176946[Organism] AND "endothelin receptor type B-like"[Title] AND refseq[Filter]',
        ],
        "expected_len_range": (380, 520),
        "danio_symbol": "ednrba",
        "human_symbol": "EDNRB",
    },
    "MLPH": {
        "full_name": "Melanophilin",
        "pathway_group": "melanosome_transport",
        "pathway_description": "Rab27a-Myosin Va adaptor protein mediating actin-dependent melanosome transport in melanophores.",
        "omia_id": "OMIA:002758-51751",
        "citation": "Lederer et al. (2023) microPublication Biology, doi:10.17912/micropub.biology.000896",
        "variant_summary": "5-bp coding deletion frameshift associated with Hypo / Ghost (clear shed skin / melanin dilution).",
        "ncbi_queries": [
            'txid51751[Organism] AND (MLPH[Gene] OR melanophilin[Title]) NOT partial[Title]',
            'txid176946[Organism] AND (MLPH[Gene] OR melanophilin[Title]) AND refseq[Filter]',
        ],
        "expected_len_range": (450, 750),
        "danio_symbol": "mlpha",
        "human_symbol": "MLPH",
    },
    "TFEC": {
        "full_name": "Transcription factor EC",
        "pathway_group": "neural_crest_chromatophore",
        "pathway_description": "MITF/TFE-family bHLH-Zip transcription factor essential for iridophore/chromatophore specification.",
        "omia_id": "OMIA:002761-51751",
        "citation": "Garcia-Elfring et al. (2023) Current Biology, doi:10.1016/j.cub.2023.01.004",
        "variant_summary": "Nonsense mutation causing recessive Piebald (unpigmented leucodermic white patches).",
        "ncbi_queries": [
            'txid51751[Organism] AND (TFEC[Gene] OR "transcription factor EC"[Title]) NOT partial[Title]',
            'txid176946[Organism] AND (TFEC[Gene] OR "transcription factor EC"[Title]) AND refseq[Filter]',
        ],
        "expected_len_range": (250, 450),
        "danio_symbol": "tfec",
        "human_symbol": "TFEC",
    },
    "MC1R": {
        "full_name": "Melanocortin 1 receptor",
        "pathway_group": "pattern_gpcr_signaling",
        "pathway_description": "G-protein-coupled melanocortin receptor regulating xanthophore-melanophore dorsal pattern distribution in Python regius.",
        "omia_id": "OMIA:002770-51751",
        "citation": "Garcia-Elfring et al. (2024/2025) Pigment Cell & Melanoma Research (omia.variant:1765)",
        "variant_summary": "Transmembrane missense mutation associated with recessive Clown morph.",
        "ncbi_queries": [
            'txid51751[Organism] AND (MC1R[Gene] OR "melanocortin"[Title]) NOT partial[Title]',
            'txid176946[Organism] AND (MC1R[Gene] OR "melanocortin receptor 1"[Title] OR "melanocyte-stimulating hormone receptor"[Title]) AND refseq[Filter]',
        ],
        "expected_len_range": (280, 380),
        "danio_symbol": "mc1r",
        "human_symbol": "MC1R",
    },
    "GCH2": {
        "full_name": "GTP cyclohydrolase II (riboflavin/pterin biosynthesis)",
        "pathway_group": "pterin_xanthophore_synthesis",
        "pathway_description": "Rate-limiting enzyme in pterin/riboflavin biosynthesis required for yellow/red xanthophore pigmentation.",
        "omia_id": "OMIA:002937-51751",
        "citation": "Garcia-Elfring et al. (2025) Animal Genetics 56(2):e70011 (omia.variant:1782)",
        "variant_summary": "Premature stop codon (p.Arg174*) associated with an axanthic lineage (note: multiple non-allelic axanthic lines exist in the hobby).",
        "ncbi_queries": [
            'txid51751[Organism] AND (GCH2[Gene] OR "GTP cyclohydrolase 1-like"[Title] OR "GTP cyclohydrolase II"[Title]) NOT partial[Title]',
            'txid176946[Organism] AND LOC103050242[Gene] AND refseq[Filter]',
            'txid176946[Organism] AND "GTP cyclohydrolase 1-like"[Title] AND refseq[Filter]',
            'txid176946[Organism] AND "GTP cyclohydrolase"[Title] NOT "GTP cyclohydrolase 1["[Title] AND refseq[Filter]',
        ],
        "expected_len_range": (180, 350),
        "danio_symbol": "gch2",
        "human_symbol": "GCH1",  # closest human homolog (mammals lost GCH2)
    },
}


# Complete curated metadata for all 37 morphs in data/top37_clean_df.csv
MORPHS_37_SPEC: dict[str, dict[str, Any]] = {
    "Normal": {
        "inheritance": "wild_type",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "reference",
        "variant_type": "reference",
        "pathway_group": "wild_type",
        "visual_class": "wild_type",
        "rgi_test": False,
        "notes": "Wild-type reference phenotype (reference genome GCA_062034297.1).",
    },
    "Albino": {
        "inheritance": "recessive",
        "allelic_complex": "TYR_Albino",
        "suspected_complex": None,
        "mapped_gene": "TYR",
        "sequence_confidence": "verified",
        "variant_type": "missense_and_noncoding",
        "pathway_group": "melanin_synthesis",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "OCA1 severe melanin loss (TYR; Brown et al. 2022).",
    },
    "Lavender Albino": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": "OCA2",
        "sequence_confidence": "verified",
        "variant_type": "genomic_deletion",
        "pathway_group": "melanin_synthesis",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "OCA2 moderate melanin loss with lavender/yellow tones (OCA2; Brown et al. 2022).",
    },
    "Ultramel": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": "TYRP1",
        "sequence_confidence": "verified",
        "variant_type": "missense_and_exon_deletion",
        "pathway_group": "melanin_synthesis",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "OCA3 mild melanin loss; caramel/purple tones (TYRP1; Brown et al. 2022).",
    },
    "Yellow Belly": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "EDNRB2_Yellowbelly",
        "suspected_complex": None,
        "mapped_gene": "EDNRB2",
        "sequence_confidence": "verified",
        "variant_type": "frameshift",
        "severity_rank_within_locus": 2,
        "pathway_group": "neural_crest_chromatophore",
        "visual_class": "subtle_modifier",
        "rgi_test": True,
        "notes": "EDNRB2 frameshift allele; subtle belly/flaming het, nearly all-white Ivory homozygote (Dao et al. 2023).",
    },
    "Gravel": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "EDNRB2_Yellowbelly",
        "suspected_complex": None,
        "mapped_gene": "EDNRB2",
        "sequence_confidence": "verified",
        "variant_type": "splice_donor",
        "severity_rank_within_locus": 1,
        "pathway_group": "neural_crest_chromatophore",
        "visual_class": "subtle_modifier",
        "rgi_test": True,
        "notes": "EDNRB2 splice-donor allele; milder than Yellow Belly; YB+Gravel = Highway (Dao et al. 2023).",
    },
    "Asphalt": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "EDNRB2_Yellowbelly",
        "suspected_complex": None,
        "mapped_gene": "EDNRB2",
        "sequence_confidence": "verified",
        "variant_type": "splice_donor",
        "severity_rank_within_locus": 1,
        "pathway_group": "neural_crest_chromatophore",
        "visual_class": "subtle_modifier",
        "rgi_test": True,
        "notes": "EDNRB2 splice-donor allele; milder than Yellow Belly; YB+Asphalt = Freeway (Dao et al. 2023).",
    },
    "Hypo": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": "MLPH",
        "sequence_confidence": "verified",
        "variant_type": "frameshift_5bp_deletion",
        "pathway_group": "melanosome_transport",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "Ghost / Orange Ghost hypomelanistic dilution & clear shed skin (MLPH; Lederer et al. 2023).",
    },
    "Piebald": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": "TFEC",
        "sequence_confidence": "verified",
        "variant_type": "nonsense",
        "pathway_group": "neural_crest_chromatophore",
        "visual_class": "white_spotting",
        "rgi_test": True,
        "notes": "Recessive unpigmented white patches & altered dorsal saddles (TFEC; Garcia-Elfring et al. 2023).",
    },
    "Clown": {
        "inheritance": "recessive",
        "allelic_complex": "MC1R_Clown",
        "suspected_complex": None,
        "mapped_gene": "MC1R",
        "sequence_confidence": "verified",
        "variant_type": "missense_transmembrane",
        "pathway_group": "pattern_gpcr_signaling",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Reduced side markings, distinct headstamp & dorsal tear-drop pattern (MC1R; Garcia-Elfring et al. 2024/25).",
    },
    "Axanthic (VPI)": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": "GCH2",
        "sequence_confidence": "line_caveat",
        "variant_type": "nonsense_pArg174Ter",
        "pathway_group": "pterin_xanthophore_synthesis",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "Grayscale yellow-pigment loss. GCH2 p.Arg174* mapped for an axanthic lineage (Garcia-Elfring et al. 2025); sensitivity checks run both with and without VPI->GCH2 assignment due to multiple non-allelic axanthic lines.",
    },
    "Lesser": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "BEL_BlueEyedLeucistic",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "putative_neural_crest_leucism",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "BEL complex; visually and genetically near-identical to Butter (RGI tests Lesser/Butter together).",
    },
    "Butter": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "BEL_BlueEyedLeucistic",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "putative_neural_crest_leucism",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "BEL complex; considered virtually indistinguishable from Lesser.",
    },
    "Mojave": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "BEL_BlueEyedLeucistic",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "putative_neural_crest_leucism",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "BEL complex; compound with Lesser/Butter yields all-white Blue-Eyed Leucistic.",
    },
    "Spider": {
        "inheritance": "dominant_hom_lethal",
        "allelic_complex": "Spider",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Spider complex anchor; reduced webbed dorsal pattern, high white sides, homozygous lethal / wobble pleiotropy.",
    },
    "Spotnose": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Spider",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Spider allelic complex; distinct headstamp & side patterning; homozygote = Powerball.",
    },
    "Black Head": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Spider",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Spider allelic complex; dark head & rich dark blotches (visually divergent from Spider).",
    },
    "Chocolate": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Spider",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Spider allelic complex; dark chocolate brown tones and altered saddles.",
    },
    "Cypress": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Spider",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Spider allelic complex; crisp banded/striped pattern reduction.",
    },
    "Black Pastel": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "8Ball_BlackPastel",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "8-Ball complex; darkened coloration and connected alien-head pattern; compound w/ Cinnamon = 8-Ball.",
    },
    "Cinnamon": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "8Ball_BlackPastel",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "8-Ball complex; visually very close to Black Pastel; compound = solid dark 8-Ball.",
    },
    "Fire": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "BlEL_BlackEyedLeucistic",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "subtle_modifier",
        "rgi_test": True,
        "notes": "Black-Eyed Leucistic complex; subtle brightening & headspot; homozygote = Black-Eyed Lucy.",
    },
    "Vanilla": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "BlEL_BlackEyedLeucistic",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "subtle_modifier",
        "rgi_test": False,
        "notes": "Black-Eyed Leucistic complex; allelic to Fire (Fire + Vanilla = Vanilla Cream).",
    },
    "Pastel": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Pastel_Locus",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "severity_rank_within_locus": 1,
        "pathway_group": "unmapped",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "Heterozygous Pastel (1 copy); yellow brightening and light head blushing.",
    },
    "Super Pastel": {
        "inheritance": "incomplete_dominant_hom",
        "allelic_complex": "Pastel_Locus",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "severity_rank_within_locus": 2,
        "pathway_group": "unmapped",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "Homozygous Pastel (2 copies at Pastel locus); intense yellow and heavily blushed/faded head.",
    },
    "Mahogany": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": "Mahogany",
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": False,
        "notes": "Mahogany complex (homozygote = Suma / solid dark).",
    },
    "Stranger": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": "Mahogany",
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": False,
        "notes": "Open breeder hypothesis: suspected/debated relationship to Mahogany complex (excluded from confirmed G_locus, tracked explicitly as exploratory test).",
    },
    "Enchi": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Independent locus (non-allelic to 8-Ball: Super Enchi Black Pastel is viable); golden tones and clean banded pattern.",
    },
    "Leopard": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Independent locus; busy dark speckling and high-contrast dorsal pattern.",
    },
    "Orange Dream": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Independent locus; intense orange/brightening color enhancer and banded pattern.",
    },
    "Banana": {
        "inheritance": "sex_linked_incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_dominant",
        "rgi_test": False,
        "notes": "Sex-linked (Z/W) incomplete dominant morph; purple/lavender/yellow melanin reduction with age-dependent black freckling.",
    },
    "Desert Ghost": {
        "inheritance": "recessive",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_dominant",
        "rgi_test": True,
        "notes": "Recessive high-contrast color enhancer (non-allelic to Hypo/MLPH; maintains crisp blacks and bright yellows with age).",
    },
    "Pinstripe": {
        "inheritance": "dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": False,
        "notes": "Dominant dorsal stripe and reduced thin side markings.",
    },
    "GHI": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Independent locus; dark hypermelanistic wash with narrow dorsal stripe/speckling.",
    },
    "Red Stripe": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "color_and_pattern",
        "rgi_test": True,
        "notes": "Independent locus; reddish dorsal blushing and subtle striping.",
    },
    "Calico": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "white_spotting",
        "rgi_test": False,
        "notes": "High-white lateral speckling/flushing rising from belly (allelic to Sugar, which is not in top-37).",
    },
    "Hurricane": {
        "inheritance": "incomplete_dominant",
        "allelic_complex": None,
        "suspected_complex": None,
        "mapped_gene": None,
        "sequence_confidence": "unmapped_public",
        "variant_type": "unmapped_public",
        "pathway_group": "unmapped",
        "visual_class": "pattern_dominant",
        "rgi_test": True,
        "notes": "Independent locus (allelic to Trick/Blitz, not in top-37); dark busy/swirled lateral patterning.",
    },
}


def fetch_ncbi_protein(gene_symbol: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Fetch best full-length Python protein sequence via NCBI Entrez."""
    lo, hi = spec["expected_len_range"]
    best: dict[str, Any] | None = None

    # First check explicit Python regius nuccore CDS accession if provided (e.g. OP589186)
    nuccore_acc = spec.get("ncbi_nuccore_cds_acc")
    if nuccore_acc:
        try:
            url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
                + urllib.parse.urlencode({"db": "nuccore", "id": nuccore_acc, "rettype": "fasta_cds_aa", "retmode": "text"})
            )
            fasta = _http_get_text(url)
            time.sleep(0.4)
            for header, seq in _parse_fasta(fasta):
                clean_seq = "".join(c for c in seq.upper() if c.isalpha())
                if lo <= len(clean_seq) <= hi:
                    return {
                        "accession": nuccore_acc,
                        "header": header,
                        "organism": "Python regius",
                        "length_aa": len(clean_seq),
                        "sequence": clean_seq,
                    }
        except Exception as exc:
            print(f"  (nuccore CDS lookup for {nuccore_acc} fell back: {exc})")

    for q in spec["ncbi_queries"]:
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "protein", "term": q, "retmax": 10, "retmode": "json"})
        )
        data = _http_get_json(url)
        ids = data.get("esearchresult", {}).get("idlist", [])
        time.sleep(0.4)
        if not ids:
            continue

        fetch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
            + urllib.parse.urlencode({"db": "protein", "id": ",".join(ids[:8]), "rettype": "fasta", "retmode": "text"})
        )
        fasta = _http_get_text(fetch_url)
        time.sleep(0.4)
        for header, seq in _parse_fasta(fasta):
            clean_seq = "".join(c for c in seq.upper() if c.isalpha())
            if not clean_seq:
                continue
            acc = header.split()[0]
            in_range = lo <= len(clean_seq) <= hi
            is_regius = "Python regius" in header
            score = (2 if is_regius else 1, 1 if in_range else 0, -abs(len(clean_seq) - (lo + hi) / 2))
            cand = {
                "accession": acc,
                "header": header,
                "organism": "Python regius" if is_regius else ("Python bivittatus" if "Python bivittatus" in header else "Python sp."),
                "length_aa": len(clean_seq),
                "sequence": clean_seq,
                "_score": score,
            }
            if best is None or cand["_score"] > best["_score"]:
                best = cand
        if best is not None and best["organism"] == "Python regius" and lo <= best["length_aa"] <= hi:
            break
        if best is not None and lo <= best["length_aa"] <= hi:
            break

    if best is None:
        raise RuntimeError(f"Failed to fetch NCBI protein for {gene_symbol}")
    best.pop("_score", None)
    return best


def fetch_string_network(symbols: list[str], species: int) -> dict[str, Any]:
    """Fetch pairwise STRING v12 combined functional interaction scores."""
    url = (
        "https://string-db.org/api/json/network?"
        + urllib.parse.urlencode({
            "identifiers": "\r".join(symbols),
            "species": str(species),
            "required_score": "0",
            "caller_identity": "ball_python_morph_identifier",
        })
    )
    edges = _http_get_json(url)
    time.sleep(0.4)
    pairs: dict[str, dict[str, float]] = {}
    for e in edges:
        a = str(e.get("preferredName_A", "")).lower()
        b = str(e.get("preferredName_B", "")).lower()
        key = "__".join(sorted([a, b]))
        pairs[key] = {
            "combined_score": float(e.get("score", 0.0)),
            "experimental": float(e.get("escore", 0.0)),
            "database": float(e.get("dscore", 0.0)),
            "textmining": float(e.get("tscore", 0.0)),
            "coexpression": float(e.get("ascore", 0.0)),
        }
    return {"species_taxid": species, "query_symbols": symbols, "edges": pairs}


def fetch_go_terms_mygene(symbol: str, species: str) -> dict[str, list[dict[str, str]]]:
    """Fetch curated Gene Ontology BP/CC/MF terms from MyGene.info."""
    q = f"symbol:{symbol}"
    url = (
        "https://mygene.info/v3/query?"
        + urllib.parse.urlencode({"q": q, "species": species, "fields": "symbol,name,go", "size": 5})
    )
    res = _http_get_json(url)
    time.sleep(0.3)
    hits = res.get("hits", [])
    chosen = None
    for h in hits:
        if str(h.get("symbol", "")).lower() == symbol.lower():
            chosen = h
            break
    if chosen is None and hits:
        chosen = hits[0]
    out: dict[str, list[dict[str, str]]] = {"BP": [], "CC": [], "MF": []}
    if not chosen or "go" not in chosen:
        return out
    go_block = chosen["go"]
    for aspect in ("BP", "CC", "MF"):
        raw = go_block.get(aspect, [])
        if isinstance(raw, dict):
            raw = [raw]
        seen = set()
        cleaned = []
        for item in raw:
            gid = item.get("id")
            term = item.get("term", "")
            if gid and gid not in seen:
                seen.add(gid)
                cleaned.append({"id": gid, "term": term})
        out[aspect] = sorted(cleaned, key=lambda x: x["id"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="unsupervised_genetics/morph_genetics_metadata.json")
    args = p.parse_args()

    genes_out: dict[str, Any] = {}
    for sym, spec in SEQUENCED_GENES_SPEC.items():
        print(f"Fetching NCBI protein & GO terms for {sym}...", flush=True)
        prot = fetch_ncbi_protein(sym, spec)
        print(f"  -> {prot['accession']} ({prot['organism']}, {prot['length_aa']} aa)", flush=True)
        go_danio = fetch_go_terms_mygene(spec["danio_symbol"], "7955")
        go_human = fetch_go_terms_mygene(spec["human_symbol"], "9606")
        print(
            f"  -> GO terms: Danio BP={len(go_danio['BP'])} CC={len(go_danio['CC'])} | "
            f"Human BP={len(go_human['BP'])} CC={len(go_human['CC'])}",
            flush=True,
        )
        entry = {k: v for k, v in spec.items() if k not in ("ncbi_queries", "expected_len_range")}
        entry["protein"] = prot
        entry["go_danio_rerio"] = go_danio
        entry["go_homo_sapiens"] = go_human
        genes_out[sym] = entry

    danio_syms = [SEQUENCED_GENES_SPEC[g]["danio_symbol"] for g in SEQUENCED_GENES_SPEC]
    human_syms = [SEQUENCED_GENES_SPEC[g]["human_symbol"] for g in SEQUENCED_GENES_SPEC]
    print("Fetching STRING v12 network (Danio rerio + Homo sapiens)...", flush=True)
    string_danio = fetch_string_network(danio_syms, species=7955)
    string_human = fetch_string_network(human_syms, species=9606)
    print(f"  -> STRING edges: Danio={len(string_danio['edges'])}, Human={len(string_human['edges'])}")

    payload = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "species": "Python regius",
        "taxon_id": 51751,
        "reference_genome_assembly": "GCA_062034297.1",
        "sources": [
            "NCBI Entrez Protein (Python regius / congeneric RefSeq Python bivittatus)",
            "STRING v12 functional protein association network (Danio rerio 7955 & Homo sapiens 9606)",
            "MyGene.info / Gene Ontology annotations (Danio rerio 7955 & Homo sapiens 9606)",
            "OMIA (Online Mendelian Inheritance in Animals) - Python regius (51751)",
            "Brown et al. (2022) PLOS ONE; Dao et al. (2023) G3 (jkad211); Lederer et al. (2023) microPub Biol; Garcia-Elfring et al. (2023) Current Biology, (2024/25) Pigment Cell Melanoma Res, (2025) Animal Genetics",
            "MorphMarket Morphpedia & Rare Genetics Inc. confirmed Mendelian allelic complexes",
        ],
        "pathway_hierarchy": {
            "wild_type": {"super_pathway": "wild_type", "cell_type": "all_intact"},
            "melanin_synthesis": {"super_pathway": "melanophore_melanin", "cell_type": "melanophore"},
            "melanosome_transport": {"super_pathway": "melanophore_melanin", "cell_type": "melanophore"},
            "neural_crest_chromatophore": {"super_pathway": "chromatophore_development", "cell_type": "neural_crest_multi"},
            "putative_neural_crest_leucism": {"super_pathway": "chromatophore_development", "cell_type": "neural_crest_multi"},
            "pattern_gpcr_signaling": {"super_pathway": "pattern_signaling", "cell_type": "melanophore_xanthophore"},
            "pterin_xanthophore_synthesis": {"super_pathway": "xanthophore_pterin", "cell_type": "xanthophore"},
            "unmapped": {"super_pathway": "unmapped", "cell_type": "unmapped"},
        },
        "confirmed_allelic_complexes": {
            "EDNRB2_Yellowbelly": {
                "members_in_top37": ["Yellow Belly", "Gravel", "Asphalt"],
                "mapped_gene": "EDNRB2",
                "notes": "Sequenced allelic series (Dao et al. 2023).",
            },
            "BEL_BlueEyedLeucistic": {
                "members_in_top37": ["Lesser", "Butter", "Mojave"],
                "mapped_gene": None,
                "notes": "Blue-Eyed Leucistic complex; Lesser and Butter are virtually identical alleles.",
            },
            "Spider": {
                "members_in_top37": ["Spider", "Spotnose", "Black Head", "Chocolate", "Cypress"],
                "mapped_gene": None,
                "notes": "Proven allelic complex with strong phenotypic divergence / pleiotropy.",
            },
            "8Ball_BlackPastel": {
                "members_in_top37": ["Black Pastel", "Cinnamon"],
                "mapped_gene": None,
                "notes": "8-Ball dark complex; Enchi is independent and NOT part of this locus.",
            },
            "BlEL_BlackEyedLeucistic": {
                "members_in_top37": ["Fire", "Vanilla"],
                "mapped_gene": None,
                "notes": "Black-Eyed Leucistic complex (Fire + Vanilla = Vanilla Cream).",
            },
            "Pastel_Locus": {
                "members_in_top37": ["Pastel", "Super Pastel"],
                "mapped_gene": None,
                "notes": "Single-locus dosage series (1 copy vs 2 copies).",
            },
        },
        "exploratory_debated_pairs": [
            {
                "pair": ["Mahogany", "Stranger"],
                "hypothesis": "Suspected/debated allelic relationship in Mahogany complex (unproven by molecular mapping).",
            }
        ],
        "sequenced_genes": genes_out,
        "string_v12": {
            "danio_rerio": string_danio,
            "homo_sapiens": string_human,
        },
        "morphs": MORPHS_37_SPEC,
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote self-contained genetic metadata bundle -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
