"""
Paired multi-cap trajectory sensitivity evaluator (Pre-GPU Cap-Sensitivity Gate).

Given a `stage1_generations.jsonl` generated with `--max-new-tokens 8192 --save-token-ids`,
slices each stratum's EXACT saved `generated_token_ids` at caps (2048, 4096, 8192) and
compares parsed counts, Stage-1 sign accuracy and top-50 sign accuracy, and Stage-2 Pearson-Delta / RMSE
without sampling noise!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import (
    MODEL_ID,
    sha256_file,
    sha256_json_obj,
    atomic_write_text,
    load_jsonl_with_recovery,
    load_pretrained_decoder,
    parse_genes,
    reconstruct_from_text,
    verify_bundle_checksums,
)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a64.std() < 1e-12 or b64.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a64, b64)[0, 1])


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def validate_condition_ids(expected, actual):
    if len(expected) != 16 or len(set(expected)) != 16:
        raise ValueError("Expected exactly 16 unique stratum IDs")
    if set(expected) != set(actual):
        raise ValueError(f"Stratum ID mismatch: missing={sorted(set(expected)-set(actual))}, extra={sorted(set(actual)-set(expected))}")


def validate_full_decode(tok, rec):
    ids = rec.get("generated_token_ids")
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):
        raise ValueError("Missing or invalid generated_token_ids")
    text = tok.decode(ids, skip_special_tokens=True).strip()
    if text != rec["stage1_text"]:
        raise ValueError(f"Full-length decode parity failed: {rec.get('stratum_id')}")
    return ids


def materiality_flags(r2048, r8192, rmse2048, rmse8192):
    relative = abs(rmse8192 - rmse2048) / rmse2048 if rmse2048 else (0.0 if rmse8192 == 0 else float("inf"))
    return {"delta_pearson_ge_0p02": bool(abs(r8192 - r2048) >= 0.02),
            "rel_rmse_change_ge_5pct": bool(relative >= 0.05)}


def validate_trajectory_provenance(prov, revision, caps):
    effective_revision = prov.get("effective_stage1_resolved_revision", prov.get("resolved_revision", prov.get("revision")))
    if (effective_revision != revision
            or prov.get("resolved_revision", revision) != revision
            or prov.get("source_stage1_resolved_revision", revision) != revision
            or prov.get("stage1_revision_verified") is False):
        raise ValueError("Stage-1 revision mismatch")
    cap = prov.get("max_new_tokens")
    if type(cap) is not int or cap < max(caps):
        raise ValueError("Stage-1 max_new_tokens must cover the largest evaluation cap")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate exact paired 2048/4096/8192 cap sensitivity on saved token trajectories.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--stage1-jsonl", type=Path, required=True)
    ap.add_argument("--test-donor", type=str, required=True)
    ap.add_argument("--stratum-ids-file", type=Path, required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--decoder", type=str, default="tahoe")
    ap.add_argument("--mean-source", type=str, default="fold_local", choices=["fold_local", "decoder_pretrained"])
    ap.add_argument("--caps", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--allow-unverified-bundle", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, "allow_unverified_bundle", False))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = np.load(args.bundle_dir / "op3_pseudobulk_bundle.npz", allow_pickle=False)
    X_ctrl_unique = bundle["X_ctrl_unique"]
    X_treat = bundle["X_treat"]
    genes = [str(g).upper() for g in bundle["genes"].tolist()]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    meta = pd.read_csv(args.bundle_dir / "op3_pseudobulk_meta.csv")
    meta_idx = {str(r["stratum_id"]): i for i, r in meta.iterrows()}

    recs = load_jsonl_with_recovery(args.stage1_jsonl, repair_truncated_tail=False)
    raw = args.stratum_ids_file.read_text(encoding="utf-8").strip()
    expected = json.loads(raw) if raw.startswith("[") else [x.strip() for x in raw.splitlines() if x.strip()]
    validate_condition_ids(expected, recs)
    eligible = set(meta.loc[(meta["donor_id"] == args.test_donor) & ~meta["is_seen_drug"].to_numpy(bool), "stratum_id"].astype(str))
    if not set(expected) <= eligible:
        raise ValueError("Requested IDs are missing from held-out unseen fold")
    prov = json.loads((args.stage1_jsonl.parent / "stage1_provenance.json").read_text(encoding="utf-8"))
    checks = {"bundle_sha256": sha256_file(args.bundle_dir / "op3_pseudobulk_bundle.npz"), "mean_source": args.mean_source, "test_donor": args.test_donor, "split_role": "test", "model_id": MODEL_ID}
    validate_trajectory_provenance(prov, args.revision, args.caps)
    for key, value in checks.items():
        if prov.get(key) != value:
            raise ValueError(f"Stage-1 provenance mismatch: {key}")
    if set(args.caps) != {2048, 4096, 8192}:
        raise ValueError("Caps must be exactly 2048, 4096, 8192")
    decoder, dec_mean = load_pretrained_decoder(args.decoder, revision=args.revision)
    if args.mean_source == "fold_local":
        fmd = json.loads((args.bundle_dir / "fold_mean_deltas.json").read_text(encoding="utf-8"))[args.test_donor]
        mean_deltas = {str(k).upper(): float(v) for k, v in fmd.items()}
    else:
        mean_deltas = dec_mean
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)

    if prov.get("genes_sha256") != sha256_json_obj(genes) or prov.get("mean_vec_sha256") != sha256_json_obj([round(float(x), 7) for x in mean_vec.tolist()]):
        raise ValueError("Bundle genes or mean vector provenance mismatch")
    tok = Tokenizer.from_file(hf_hub_download(MODEL_ID, "tokenizer.json", revision=args.revision))
    recs = load_jsonl_with_recovery(args.stage1_jsonl, repair_truncated_tail=False)

    for rec in recs.values():
        validate_full_decode(tok, rec)
    paired_rows = []
    summary_rows: List[Dict[str, Any]] = []
    for cap in args.caps:
        r_list, rmse_list, sign_list, top50_list, up_list, dn_list, hit_cap = [], [], [], [], [], [], 0
        empty_count = 0
        validate_condition_ids(expected, recs)
        for sid, rec in sorted(recs.items()):
            if "generated_token_ids" not in rec:
                raise ValueError(f"Record {sid} missing generated_token_ids; re-run with --save-token-ids.")
            tids = [int(x) for x in rec["generated_token_ids"]]
            sliced = tids[: int(cap)]
            if len(tids) >= int(cap) and not (rec.get("stopped_by_eos") and len(tids) < int(cap)):
                hit_cap += 1
            text = tok.decode(sliced, skip_special_tokens=True).strip()
            row_i = meta_idx[sid]
            row = meta.iloc[row_i]
            ctrl = X_ctrl_unique[int(row["ctrl_idx"])].astype(np.float32)
            true_expr = X_treat[row_i].astype(np.float32)
            base = np.maximum(0.0, ctrl + mean_vec).astype(np.float32)
            true_delta = true_expr - ctrl
            true_res = true_expr - base

            pred_expr, pred_delta, stats = reconstruct_from_text(text, genes, ctrl, base, decoder)
            up, down = parse_genes(text, gene_to_idx, conflict_policy="first_wins")
            empty_count += int(not up and not down)
            emitted = [(r, -s, g, s) for s, gs in ((1, up), (-1, down)) for r, g in enumerate(gs)]
            emitted.sort()
            if emitted:
                e_idx = np.array([gene_to_idx[e[2]] for e in emitted], dtype=int)
                e_sgn = np.array([e[3] for e in emitted], dtype=float)
                ok = e_sgn == np.sign(true_res[e_idx])
                sign_list.append(float(ok.mean()))
                top50_list.append(float(ok[:50].mean()))
            r_list.append(_pearson(pred_delta, true_delta))
            rmse_list.append(float(np.sqrt(np.mean((pred_delta - true_delta) ** 2))))
            paired_rows.append({"stratum_id": sid, "cap_tokens": int(cap), "pearson": r_list[-1], "rmse": rmse_list[-1], "n_up_parsed": int(stats["n_up_parsed"]), "n_down_parsed": int(stats["n_down_parsed"]), "empty_parse": not up and not down, "sign_accuracy": float(ok.mean()) if emitted else None, "top50_sign_accuracy": float(ok[:50].mean()) if emitted else None})
            up_list.append(int(stats["n_up_parsed"]))
            dn_list.append(int(stats["n_down_parsed"]))

        summary_rows.append(
            {
                "n_empty_parse": empty_count,
                "cap_tokens": int(cap),
                "n_strata": len(recs),
                "n_at_or_above_cap": int(hit_cap),
                "mean_up_parsed": float(np.mean(up_list)),
                "mean_down_parsed": float(np.mean(dn_list)),
                "mean_delta_natlog_pearson": float(np.mean(r_list)),
                "mean_delta_natlog_rmse": float(np.mean(rmse_list)),
                "mean_stage1_sign_accuracy": float(np.mean(sign_list)) if sign_list else float("nan"),
                "mean_stage1_top50_sign_accuracy": float(np.mean(top50_list)) if top50_list else float("nan"),
            }
        )

    df = pd.DataFrame(summary_rows)
    atomic_write_text(args.out_dir / "cap_sensitivity_summary.csv", df.to_csv(index=False))
    paired = pd.DataFrame(paired_rows)
    triggers = []
    for sid, group in paired.groupby("stratum_id"):
        bycap = group.set_index("cap_tokens")
        flags = materiality_flags(bycap.loc[2048, "pearson"], bycap.loc[8192, "pearson"], bycap.loc[2048, "rmse"], bycap.loc[8192, "rmse"])
        triggers.append({"stratum_id": sid, **flags})
        for key, value in flags.items():
            paired.loc[paired["stratum_id"] == sid, key] = value
    atomic_write_text(args.out_dir / "per_stratum_cap_metrics.csv", paired.to_csv(index=False))
    bycap = {r["cap_tokens"]: r for r in summary_rows}
    flags = materiality_flags(bycap[2048]["mean_delta_natlog_pearson"], bycap[8192]["mean_delta_natlog_pearson"], bycap[2048]["mean_delta_natlog_rmse"], bycap[8192]["mean_delta_natlog_rmse"])
    atomic_write_text(
        args.out_dir / "cap_sensitivity_summary.json",
        json.dumps(_clean_json({"caps": summary_rows, "per_stratum_materiality": triggers, **flags}), indent=2, allow_nan=False),
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
