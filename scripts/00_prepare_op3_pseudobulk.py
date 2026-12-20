"""
Phase 0: Audit OP3 (GSE279945) h5ad normalization and export a compact pseudobulk bundle
with strictly fold-local `mean_delta_global` dictionaries, locked panel gene indices,
CellGemma scale/vocab comparison, and SHA-256 bundle checksums.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import (
    MODEL_ID,
    atomic_savez_compressed,
    atomic_write_text,
    compute_fold_mean_delta_global,
    sha256_file,
    top_genes,
)

DEFAULT_H5AD = Path(
    os.environ.get("OP3_H5AD_PATH", str(ROOT / "data" / "op3" / "GSE279945_sc_counts_processed.h5ad"))
)
DEFAULT_MANIFEST = Path(
    os.environ.get("OP3_MANIFEST_PATH", str(ROOT / "data" / "manifests" / "stage1_op3_manifest.json"))
)
DEFAULT_HALLMARK = Path(
    os.environ.get("OP3_HALLMARK_PATH", str(ROOT / "data" / "manifests" / "hallmark_gene_sets.json"))
)
DEFAULT_PANEL_DIR = Path(
    os.environ.get("OP3_PANEL_CHECKPOINTS_DIR", str(ROOT / "data" / "panel_checkpoints"))
)
DEFAULT_OUT = ROOT / "data" / "op3_raw_pc_pseudobulk"

DONORS = ["Donor 1", "Donor 2", "Donor 3"]
LOCKED_CELL_TYPES = ["B cells", "Myeloid cells", "NK cells", "T cells"]
EXPECTED_OP3_COUNTS = {
    "Donor 1": {"test": 487, "train": 781},
    "Donor 2": {"test": 484, "train": 784},
    "Donor 3": {"test": 508, "train": 763},
}


def _sum_rows_raw(adata_backed, row_indices: np.ndarray, col_indices: Optional[np.ndarray] = None, batch_size: int = 4096) -> np.ndarray:
    """Compute exact float64 sum of raw integer UMI counts over backed h5ad `raw.X` rows."""
    n_cols = adata_backed.raw.n_vars if col_indices is None else len(col_indices)
    total = np.zeros(n_cols, dtype=np.float64)
    sorted_idx = np.sort(np.asarray(row_indices, dtype=np.int64))
    for start in range(0, len(sorted_idx), batch_size):
        blk = adata_backed.raw.X[sorted_idx[start : start + batch_size], :]
        if hasattr(blk, "toarray"):
            blk = blk.toarray()
        arr = np.asarray(blk, dtype=np.float64)
        if col_indices is not None:
            arr = arr[:, col_indices]
        if not np.all(np.isfinite(arr)):
            raise ValueError("Raw count chunk contains non-finite values.")
        if np.any(arr < 0.0):
            raise ValueError("Raw count chunk contains negative values.")
        if not np.allclose(arr, np.round(arr), atol=1e-5):
            raise ValueError("Raw count chunk contains non-integer values.")
        total += arr.sum(axis=0)
    return total


def _normalize_log1p_pseudobulk(counts_vec: np.ndarray, target_depth: float) -> np.ndarray:
    """Apply CellGemma documented preprocessing: pseudobulk counts -> library-size normalize -> log1p."""
    tot = float(counts_vec.sum())
    if tot <= 0.0:
        return np.zeros_like(counts_vec, dtype=np.float32)
    normed = (counts_vec / tot) * float(target_depth)
    return np.log1p(normed).astype(np.float32)


def _mean_rows(adata_backed, row_indices: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Compute exact float64 mean vector over backed h5ad rows in memory-safe batches."""
    total = np.zeros(adata_backed.n_vars, dtype=np.float64)
    sorted_idx = np.sort(np.asarray(row_indices, dtype=np.int64))
    for start in range(0, len(sorted_idx), batch_size):
        blk = adata_backed.X[sorted_idx[start : start + batch_size], :]
        if hasattr(blk, "toarray"):
            blk = blk.toarray()
        total += np.asarray(blk, dtype=np.float64).sum(axis=0)
    return (total / float(len(sorted_idx))).astype(np.float32)


def _matrix_stats(mat: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(mat, dtype=np.float64)
    flat = arr.ravel()
    row_sums = arr.sum(axis=1)
    return {
        "n_rows": int(arr.shape[0]),
        "n_cols": int(arr.shape[1]),
        "all_finite": bool(np.all(np.isfinite(arr))),
        "min": float(flat.min()),
        "median": float(np.median(flat)),
        "q95": float(np.quantile(flat, 0.95)),
        "q99": float(np.quantile(flat, 0.99)),
        "max": float(flat.max()),
        "frac_zero": float((flat == 0.0).mean()),
        "rowsum_min": float(row_sums.min()),
        "rowsum_median": float(np.median(row_sums)),
        "rowsum_max": float(row_sums.max()),
    }


DEFAULT_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"


def _hf_reference_audit(op3_genes: List[str], sample_ctrl: np.ndarray, revision: Optional[str] = DEFAULT_REVISION) -> Dict[str, Any]:
    """Compare OP3 scale, gene overlap, and tokenizer coverage against official `google/cellgemma-e4b`."""
    from huggingface_hub import hf_hub_download

    op3_set = set(op3_genes)
    out: Dict[str, Any] = {"model_id": MODEL_ID, "revision": revision, "controls_sample": {}, "decoder_gene_overlap": {}}

    p_ctrl = hf_hub_download(MODEL_ID, "controls_sample.json", revision=revision)
    ctrl_all = json.loads(Path(p_ctrl).read_text(encoding="utf-8"))
    for ds_name, ds in ctrl_all.items():
        exprs = np.asarray([c["expression"] for c in ds["cells"]], dtype=np.float64)
        out["controls_sample"][ds_name] = _matrix_stats(exprs)

    for dec in ("tahoe", "sciplex", "parse"):
        p_md = hf_hub_download(MODEL_ID, f"decoders/{dec}/mean_delta_global.json", revision=revision)
        md = json.loads(Path(p_md).read_text(encoding="utf-8"))
        md_genes = {str(k).upper() for k in md.keys()}
        vals = np.asarray(list(md.values()), dtype=np.float64)
        out["decoder_gene_overlap"][dec] = {
            "n_decoder_genes": int(len(md_genes)),
            "n_overlap_with_op3": int(len(md_genes & op3_set)),
            "mean_delta_std": float(vals.std()),
            "mean_delta_min": float(vals.min()),
            "mean_delta_max": float(vals.max()),
        }

    try:
        from tokenizers import Tokenizer

        p_tok = hf_hub_download(MODEL_ID, "tokenizer.json", revision=revision)
        tok = Tokenizer.from_file(p_tok)
        op3_top1000 = top_genes(sample_ctrl, op3_genes, k=1000).split()
        single_tok = sum(
            1
            for g in op3_top1000
            if len(tok.encode(" " + g, add_special_tokens=False).ids) == 1 or tok.token_to_id(g) is not None
        )
        out["tokenizer_audit"] = {
            "vocab_size": int(tok.get_vocab_size()),
            "op3_top1000_single_token_count": int(single_tok),
            "op3_top1000_total": int(len(op3_top1000)),
        }
    except Exception as exc:
        out["tokenizer_audit_error"] = str(exc)

    return out


def _load_locked_panels(
    panel_dir: Optional[Path],
    gene_to_idx: Dict[str, int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load exact locked donor panel gene lists from read-only Virtual Cell Paper checkpoints."""
    panel_indices: Dict[str, np.ndarray] = {}
    panel_meta: Dict[str, Any] = {}
    if panel_dir is None or not panel_dir.exists():
        return panel_indices, panel_meta

    for donor in DONORS:
        dtag = donor.lower().replace(" ", "")
        fpath = panel_dir / f"op3_{dtag}_panel_genes.json"
        if not fpath.exists():
            continue
        raw_genes = json.loads(fpath.read_text(encoding="utf-8"))
        norm_genes = [str(g).upper() for g in raw_genes]
        if len(norm_genes) != len(set(norm_genes)):
            raise ValueError(f"Duplicate gene symbols in locked panel {fpath}")
        present = [g for g in norm_genes if g in gene_to_idx]
        idx_arr = np.asarray([gene_to_idx[g] for g in present], dtype=np.int64)
        panel_indices[dtag] = idx_arr
        panel_meta[donor] = {
            "source_file": str(fpath),
            "source_sha256": sha256_file(fpath),
            "n_genes_original": int(len(norm_genes)),
            "n_genes": int(len(present)),
            "genes": present,
        }
    return panel_indices, panel_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare compact OP3 pseudobulk bundle for CellGemma audit.")
    ap.add_argument("--op3-h5ad", type=Path, default=DEFAULT_H5AD)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--hallmark-json", type=Path, default=DEFAULT_HALLMARK)
    ap.add_argument("--panel-checkpoints-dir", type=Path, default=DEFAULT_PANEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-cells", type=int, default=30)
    ap.add_argument("--use-raw-counts", action="store_true", help="Use clean integer UMI counts from adata.raw.X -> count pseudobulk -> libsize norm -> log1p.")
    ap.add_argument("--protein-coding-only", action="store_true", help="Subset to canonical HGNC protein-coding genes in google/cellgemma-e4b kg_sentences.json.")
    ap.add_argument("--target-depth", type=float, default=1543.0, help="Target library depth for --use-raw-counts (default 1543.0 matching Tahoe Table M.4).")
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="Pinned google/cellgemma-e4b revision for reference JSONs and tokenizer.")
    ap.add_argument("--skip-hf-audit", action="store_true")
    ap.add_argument("--skip-count-assert", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seen_drugs = set(manifest["locked_seen_80pct_drugs"])
    unseen_drugs = set(manifest["locked_unseen_20pct_drugs"])
    all_eval_drugs = seen_drugs | unseen_drugs

    hm = json.loads(args.hallmark_json.read_text(encoding="utf-8"))
    ifng_genes = sorted({g.upper() for k, v in hm.items() if "interferon" in k.lower() and "gamma" in k.lower() for g in v})
    ifna_genes = sorted({g.upper() for k, v in hm.items() if "interferon" in k.lower() and "alpha" in k.lower() for g in v})

    adata = ad.read_h5ad(args.op3_h5ad, backed="r")
    obs = adata.obs.copy()
    if args.use_raw_counts:
        if adata.raw is None:
            raise RuntimeError("--use-raw-counts requested but adata.raw is None.")
        raw_all_genes = [str(g).upper() for g in adata.raw.var_names.tolist()]
    else:
        raw_all_genes = [str(g).upper() for g in adata.var_names.tolist()]

    if len(raw_all_genes) != len(set(raw_all_genes)):
        raise ValueError("OP3 h5ad contains duplicate uppercase gene symbols.")

    col_indices: Optional[np.ndarray] = None
    if args.protein_coding_only:
        from huggingface_hub import hf_hub_download

        p_kg = hf_hub_download(MODEL_ID, "kg_sentences.json", revision=args.revision)
        kg_genes = {str(k).upper() for k in json.loads(Path(p_kg).read_text(encoding="utf-8")).keys()}
        keep_idx = [i for i, g in enumerate(raw_all_genes) if g in kg_genes]
        col_indices = np.asarray(keep_idx, dtype=np.int64)
        genes = [raw_all_genes[i] for i in keep_idx]
    else:
        genes = raw_all_genes

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    gene_set = set(genes)

    # Explicitly validate locked donors & cell types
    observed_donors = sorted(obs["donor_id"].astype(str).unique().tolist())
    observed_cts = sorted(obs["cell_type"].astype(str).unique().tolist())
    if not args.skip_count_assert:
        if observed_donors != DONORS:
            raise RuntimeError(f"Unexpected donor_id set: {observed_donors} vs locked {DONORS}")
        if observed_cts != LOCKED_CELL_TYPES:
            raise RuntimeError(f"Unexpected cell_type set: {observed_cts} vs locked {LOCKED_CELL_TYPES}")

    # Pure same-plate DMSO control mask (zero overlap with active eval wells)
    sm_norm = obs["sm_name"].astype(str).str.strip().str.lower()
    is_locked_scope = obs["donor_id"].astype(str).isin(DONORS).values & obs["cell_type"].astype(str).isin(LOCKED_CELL_TYPES).values
    is_pure_dmso = is_locked_scope & (sm_norm == "dimethyl sulfoxide").values
    is_active_eval = is_locked_scope & (~obs["control"].astype(bool).values) & obs["sm_name"].astype(str).isin(all_eval_drugs).values

    treat_pw = set(zip(obs.loc[is_active_eval, "plate_name"].astype(str), obs.loc[is_active_eval, "well"].astype(str)))
    dmso_pw = set(zip(obs.loc[is_pure_dmso, "plate_name"].astype(str), obs.loc[is_pure_dmso, "well"].astype(str)))
    overlap = len(treat_pw & dmso_pw)
    if overlap != 0:
        raise RuntimeError(f"Plate-well overlap detected between treated and pure DMSO controls: {overlap}")

    obs_pos = obs.assign(_pos=np.arange(len(obs), dtype=np.int64))

    # Build unique same-plate control pseudobulks
    ctrl_groups: Dict[Tuple[str, str, str], np.ndarray] = {}
    for (d, p, ct), g in obs_pos[is_pure_dmso].groupby(["donor_id", "plate_name", "cell_type"], observed=True):
        ctrl_groups[(str(d), str(p), str(ct))] = g["_pos"].to_numpy()

    ctrl_keys: List[Tuple[str, str, str]] = []
    ctrl_key_to_id: Dict[Tuple[str, str, str], int] = {}
    ctrl_vecs: List[np.ndarray] = []
    ctrl_count_vecs: List[np.ndarray] = []
    ctrl_counts: Dict[Tuple[str, str, str], int] = {}

    for key in sorted(ctrl_groups.keys()):
        pos = ctrl_groups[key]
        if len(pos) < args.min_cells:
            continue
        ctrl_key_to_id[key] = len(ctrl_keys)
        ctrl_keys.append(key)
        ctrl_counts[key] = int(len(pos))
        if args.use_raw_counts:
            c_sum = _sum_rows_raw(adata, pos, col_indices=col_indices)
            ctrl_count_vecs.append(c_sum.astype(np.float32))
            ctrl_vecs.append(_normalize_log1p_pseudobulk(c_sum, args.target_depth))
        else:
            mv = _mean_rows(adata, pos)
            ctrl_vecs.append(mv[col_indices] if col_indices is not None else mv)

    X_ctrl_unique = np.stack(ctrl_vecs, axis=0).astype(np.float32)
    X_ctrl_counts = np.stack(ctrl_count_vecs, axis=0).astype(np.float32) if ctrl_count_vecs else None

    # Build treated strata paired to same-plate pure DMSO
    meta_rows: List[Dict[str, object]] = []
    treat_vecs: List[np.ndarray] = []
    treat_count_vecs: List[np.ndarray] = []
    attrition_lt_min = 0

    treat_obs = obs_pos[is_active_eval]
    for (d, p, sm, ct), g in treat_obs.groupby(["donor_id", "plate_name", "sm_name", "cell_type"], observed=True):
        key = (str(d), str(p), str(ct))
        if len(g) < args.min_cells or key not in ctrl_key_to_id:
            attrition_lt_min += 1
            continue
        pos = g["_pos"].to_numpy()
        if args.use_raw_counts:
            t_sum = _sum_rows_raw(adata, pos, col_indices=col_indices)
            treat_count_vecs.append(t_sum.astype(np.float32))
            mean_vec = _normalize_log1p_pseudobulk(t_sum, args.target_depth)
        else:
            mv = _mean_rows(adata, pos)
            mean_vec = mv[col_indices] if col_indices is not None else mv
        smiles = str(g["SMILES"].iloc[0])
        dose_uM = float(g["dose_uM"].iloc[0]) if "dose_uM" in g.columns and pd.notna(g["dose_uM"].iloc[0]) else np.nan
        sm_str = str(sm)
        stratum_id = f"{d}|{p}|{sm_str}|{ct}"
        meta_rows.append(
            {
                "stratum_id": stratum_id,
                "donor_id": str(d),
                "plate_name": str(p),
                "sm_name": sm_str,
                "cell_type": str(ct),
                "SMILES": smiles,
                "dose_uM": dose_uM,
                "n_treat_cells": int(len(pos)),
                "n_ctrl_cells": ctrl_counts[key],
                "ctrl_idx": ctrl_key_to_id[key],
                "is_seen_drug": sm_str in seen_drugs,
            }
        )
        treat_vecs.append(mean_vec)

    meta_df = pd.DataFrame(meta_rows).sort_values("stratum_id").reset_index(drop=True)
    order_map = {r["stratum_id"]: i for i, r in enumerate(meta_rows)}
    X_treat = np.stack([treat_vecs[order_map[sid]] for sid in meta_df["stratum_id"]], axis=0).astype(np.float32)
    X_treat_counts = (
        np.stack([treat_count_vecs[order_map[sid]] for sid in meta_df["stratum_id"]], axis=0).astype(np.float32)
        if treat_count_vecs
        else None
    )

    if not np.all(np.isfinite(X_ctrl_unique)) or not np.all(np.isfinite(X_treat)):
        raise RuntimeError("Non-finite values detected in OP3 pseudobulk matrices.")

    # Strictly fold-local mean_delta_global per donor fold (training donors + seen drugs ONLY)
    fold_mean_deltas: Dict[str, Dict[str, float]] = {}
    fold_counts: Dict[str, Dict[str, int]] = {}
    for test_donor in DONORS:
        tr_mask = (meta_df["donor_id"] != test_donor).values & meta_df["is_seen_drug"].values
        te_mask = (meta_df["donor_id"] == test_donor).values
        n_train = int(tr_mask.sum())
        n_test = int(te_mask.sum())
        fold_counts[test_donor] = {
            "train_strata": n_train,
            "test_strata": n_test,
            "test_seen_strata": int((te_mask & meta_df["is_seen_drug"].values).sum()),
            "test_unseen_strata": int((te_mask & (~meta_df["is_seen_drug"].values)).sum()),
        }
        if not args.skip_count_assert:
            exp = EXPECTED_OP3_COUNTS[test_donor]
            if n_test != exp["test"] or n_train != exp["train"]:
                raise RuntimeError(
                    f"Fold count mismatch for {test_donor}: got train={n_train}/test={n_test}, "
                    f"expected train={exp['train']}/test={exp['test']}"
                )
        tr_c_idx = meta_df.loc[tr_mask, "ctrl_idx"].to_numpy()
        tr_deltas = X_treat[tr_mask] - X_ctrl_unique[tr_c_idx]
        fold_mean_deltas[test_donor] = compute_fold_mean_delta_global(tr_deltas, genes)

    # Load exact locked panel genes from Virtual Cell Paper checkpoints
    panel_indices, panel_meta = _load_locked_panels(args.panel_checkpoints_dir, gene_to_idx)
    if not args.skip_count_assert and len(panel_indices) != 3:
        raise RuntimeError(
            f"Expected 3 locked donor panel gene files in {args.panel_checkpoints_dir}, found {len(panel_indices)}"
        )

    # Normalization audit
    all_deltas = X_treat - X_ctrl_unique[meta_df["ctrl_idx"].to_numpy()]
    if args.use_raw_counts and X_ctrl_counts is not None and X_treat_counts is not None:
        is_int_like_measured = bool(
            np.allclose(X_ctrl_counts, np.round(X_ctrl_counts), atol=1e-5)
            and np.allclose(X_treat_counts, np.round(X_treat_counts), atol=1e-5)
        )
    else:
        is_int_like_measured = bool(np.allclose(X_ctrl_unique, np.round(X_ctrl_unique), atol=1e-5))
    audit: Dict[str, Any] = {
        "op3_shape": [int(adata.n_obs), int(adata.n_vars)],
        "preprocessing_mode": "raw_counts_libsize_log1p" if args.use_raw_counts else "processed_X_mean",
        "protein_coding_only": bool(args.protein_coding_only),
        "target_depth": float(args.target_depth) if args.use_raw_counts else None,
        "hf_revision": args.revision,
        "delta_units": "natural_log_diff_log1p" if args.use_raw_counts else "processed_X_diff",
        "n_genes_exported": int(len(genes)),
        "is_int_like_manifest": bool(manifest.get("is_int_like", False)),
        "is_int_like_measured_pseudobulk": is_int_like_measured,
        "raw_counts_validated_nonnegative_int": bool(args.use_raw_counts),
        "plate_well_overlap": int(overlap),
        "min_cells_per_group": int(args.min_cells),
        "donors_verified": observed_donors,
        "cell_types_verified": observed_cts,
        "n_unique_ctrl_pseudobulks": int(len(ctrl_keys)),
        "n_valid_treated_strata": int(len(meta_df)),
        "attrition_lt_min_cells": int(attrition_lt_min),
        "strata_by_donor": {d: int((meta_df["donor_id"] == d).sum()) for d in DONORS},
        "fold_counts": fold_counts,
        "locked_panel_counts": {d: v["n_genes"] for d, v in panel_meta.items()},
        "pseudobulk_ctrl_stats": _matrix_stats(X_ctrl_unique),
        "pseudobulk_treat_stats": _matrix_stats(X_treat),
        "pseudobulk_delta_stats": _matrix_stats(all_deltas),
        "hallmark_coverage": {
            "ifng_total": len(ifng_genes),
            "ifng_present": len([g for g in ifng_genes if g in gene_set]),
            "ifna_total": len(ifna_genes),
            "ifna_present": len([g for g in ifna_genes if g in gene_set]),
        },
    }

    if not args.skip_hf_audit:
        try:
            audit["cellgemma_hf_reference"] = _hf_reference_audit(genes, X_ctrl_unique[0], revision=args.revision)
        except Exception as exc:
            audit["cellgemma_hf_reference_error"] = str(exc)

    npz_payload: Dict[str, Any] = {
        "X_ctrl_unique": X_ctrl_unique,
        "X_treat": X_treat,
        "genes": np.asarray(genes),
        "ifng_genes": np.asarray([g for g in ifng_genes if g in gene_set]),
        "ifna_genes": np.asarray([g for g in ifna_genes if g in gene_set]),
    }
    if X_ctrl_counts is not None and X_treat_counts is not None:
        npz_payload["X_ctrl_counts"] = X_ctrl_counts
        npz_payload["X_treat_counts"] = X_treat_counts
    for dtag, arr in panel_indices.items():
        npz_payload[f"panel_idx_{dtag}"] = arr

    bundle_npz_path = args.out_dir / "op3_pseudobulk_bundle.npz"
    meta_csv_path = args.out_dir / "op3_pseudobulk_meta.csv"
    fmd_path = args.out_dir / "fold_mean_deltas.json"
    audit_path = args.out_dir / "normalization_audit.json"
    panel_json_path = args.out_dir / "panel_genes.json"
    checksums_path = args.out_dir / "bundle_checksums.json"

    atomic_savez_compressed(bundle_npz_path, **npz_payload)
    atomic_write_text(meta_csv_path, meta_df.to_csv(index=False))
    atomic_write_text(fmd_path, json.dumps(fold_mean_deltas))
    atomic_write_text(audit_path, json.dumps(audit, indent=2))
    atomic_write_text(panel_json_path, json.dumps(panel_meta, indent=2))

    checksums = {
        p.name: sha256_file(p)
        for p in (bundle_npz_path, meta_csv_path, fmd_path, audit_path, panel_json_path)
    }
    atomic_write_text(checksums_path, json.dumps(checksums, indent=2))

    print(f"Saved OP3 pseudobulk bundle to {args.out_dir}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
