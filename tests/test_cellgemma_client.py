"""Unit tests for CellGemma prompt formatting, ExpressionDecoder, JSONL recovery, QLoRA tokenization, and reuse/training invariants."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import (
    PREAMBLE,
    ExpressionDecoder,
    atomic_savez_compressed,
    atomic_write_text,
    build_prompt,
    build_small_molecule_perturbation_text,
    compute_fold_mean_delta_global,
    format_gemma4_turn,
    load_jsonl_with_recovery,
    parse_genes,
    parse_genes_detailed,
    reconstruct_from_text,
    sha256_file,
    top_genes,
)

# Import helpers from script 02 via importlib (filename starts with digits)
import importlib.util

_s02_spec = importlib.util.spec_from_file_location("s02", ROOT / "scripts" / "02_train_op3_decoder_and_qlora.py")
_s02 = importlib.util.module_from_spec(_s02_spec)
_s02_spec.loader.exec_module(_s02)


def test_top_genes_ranking_and_zeros():
    genes = ["tp53", "myc", "egfr", "erbb2"]
    vec = np.array([1.2, 0.0, 4.5, 2.3], dtype=np.float32)
    assert top_genes(vec, genes, k=3) == "EGFR ERBB2 TP53"


def test_prompt_and_gemma4_turn_format():
    genes = ["A1", "B2", "C3"]
    ctrl = np.array([1.0, 3.0, 0.0], dtype=np.float32)
    base = np.array([1.5, 2.5, 0.5], dtype=np.float32)
    pert = build_small_molecule_perturbation_text("Vorinostat", "O=C(CCCCCCC(=O)Nc1ccccc1)NO", 1.0)
    prompt = build_prompt(pert, genes, ctrl, base)
    assert prompt.startswith(PREAMBLE)
    assert "Concentration: 1 uM" in prompt
    assert "Source: B2 A1" in prompt
    assert "Mean Global prediction: B2 A1 C3" in prompt
    assert prompt.endswith("Target: ")

    turn = format_gemma4_turn(prompt)
    assert turn.startswith("<bos><|turn>user\n")
    assert turn.endswith("<turn|>\n<|turn>model\n")
    assert "<|think|>" not in turn


def test_parse_genes_dedup_filter_and_conflict():
    gmap = {"ERBB2": 0, "TP53": 1, "MYC": 2}
    up, down, diag = parse_genes_detailed(
        "+erbb2 +FAKE +ERBB2 -erbb2 -myc -TP53 -nope plain",
        gmap,
        deduplicate=True,
        conflict_policy="first_wins",
    )
    assert up == ["ERBB2"]
    assert down == ["MYC", "TP53"]
    assert diag["n_dup_tokens"] == 1
    assert diag["n_conflict_tokens"] == 1
    assert diag["n_unknown_tokens"] == 3

    up2, down2 = parse_genes("+erbb2 -erbb2", gmap, conflict_policy="allow_overwrite")
    assert up2 == ["ERBB2"]
    assert down2 == ["ERBB2"]


def test_decoder_non_negativity_and_unemitted_zero_residual():
    torch.manual_seed(0)
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16]).eval()
    genes = ["G0", "G1", "G2", "G3"]
    ctrl = np.array([2.0, 0.2, 1.5, 0.0], dtype=np.float32)
    baseline = np.array([2.2, 0.3, 1.6, 0.1], dtype=np.float32)

    pred_expr, pred_lfc, stats = reconstruct_from_text("+G0 -G1", genes, ctrl, baseline, decoder)
    assert pred_expr.shape == (4,)
    assert np.all(pred_expr >= 0.0)
    assert np.isclose(pred_expr[2], baseline[2])
    assert np.isclose(pred_expr[3], baseline[3])
    assert np.isclose(pred_lfc[2], baseline[2] - ctrl[2])
    assert stats["n_up_parsed"] == 1 and stats["n_down_parsed"] == 1
    assert 0.0 < stats["frac_non_zero_residuals"] <= 1.0


def test_fold_mean_delta_global_computation():
    deltas = np.array([[1.0, -2.0], [3.0, 0.0]], dtype=np.float32)
    res = compute_fold_mean_delta_global(deltas, ["g1", "g2"])
    assert res == {"G1": 2.0, "G2": -1.0}


def test_jsonl_torn_tail_recovery_and_interior_error(tmp_path: Path):
    p = tmp_path / "stage1.jsonl"
    rec1 = json.dumps({"stratum_id": "s1", "stage1_text": "+G0"})
    rec2 = json.dumps({"stratum_id": "s2", "stage1_text": "-G1"})
    # Torn final line
    p.write_text(f"{rec1}\n{rec2}\n{{\"stratum_id\": \"s3\", \"stage1_te", encoding="utf-8")

    with pytest.warns(RuntimeWarning):
        loaded = load_jsonl_with_recovery(p, repair_truncated_tail=True)
    assert set(loaded.keys()) == {"s1", "s2"}
    # Verify file was cleanly truncated so a subsequent load has zero warnings
    loaded2 = load_jsonl_with_recovery(p, repair_truncated_tail=True)
    assert set(loaded2.keys()) == {"s1", "s2"}

    # Malformed interior line must raise
    p_bad = tmp_path / "bad_interior.jsonl"
    p_bad.write_text(f"{rec1}\nNOT_JSON\n{rec2}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSONL"):
        load_jsonl_with_recovery(p_bad, repair_truncated_tail=True)

    # Conflicting duplicate stratum_id must raise
    p_dup = tmp_path / "dup_conflict.jsonl"
    p_dup.write_text(
        json.dumps({"stratum_id": "s1", "stage1_text": "+G0"}) + "\n"
        + json.dumps({"stratum_id": "s1", "stage1_text": "-G0"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        load_jsonl_with_recovery(p_dup, repair_truncated_tail=True)


class _DummyTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": list(range(1, len(text.split()) + 1))}


def test_qlora_example_rejects_truncation_and_preserves_target():
    tok = _DummyTokenizer()
    ids, lbl, stats = _s02.build_qlora_tokenized_example(tok, "a b c d", "+G1 -G2", max_seq_len=10)
    assert stats["prompt_len"] == 4
    assert stats["target_len"] == 2
    assert int((lbl != -100).sum()) == 2
    assert ids.shape == lbl.shape == (6,)

    # Must raise loudly instead of truncating away the target!
    with pytest.raises(ValueError, match="exceeds --max-seq-len"):
        _s02.build_qlora_tokenized_example(tok, "a b c d e", "+G1 -G2", max_seq_len=5)


def test_eq_m8_target_serializer_interleaving_ties_and_edge_cases():
    genes = ["G_UP2", "G_DN1", "G_UP1", "G_UP3", "G_DN2", "G_TIE_B", "G_TIE_A", "G_SMALL"]
    base = np.zeros(len(genes), dtype=np.float32)
    true = np.array([0.40, -0.50, 0.60, 0.20, -0.10, 0.30, 0.30, 0.02], dtype=np.float32)

    # Unequal up (5) vs down (2), plus tie (G_TIE_A before G_TIE_B), G_SMALL excluded (<0.05)
    txt = _s02.make_residual_target_text(true, base, genes, min_abs_res=0.05, max_genes=256)
    assert txt == "+G_UP1 -G_DN1 +G_UP2 -G_DN2 +G_TIE_A +G_TIE_B +G_UP3"

    # Cap to strongest 3 overall: +0.60, -0.50, +0.40 -> interleaved +G_UP1 -G_DN1 +G_UP2
    txt_cap = _s02.make_residual_target_text(true, base, genes, min_abs_res=0.05, max_genes=3)
    assert txt_cap == "+G_UP1 -G_DN1 +G_UP2"

    # Single-sign (all positive)
    txt_pos = _s02.make_residual_target_text(np.array([0.1, 0.5, 0.3]), np.zeros(3), ["A", "B", "C"], min_abs_res=0.05)
    assert txt_pos == "+B +C +A"

    # Single-sign (all negative)
    txt_neg = _s02.make_residual_target_text(np.array([-0.1, -0.5]), np.zeros(2), ["A", "B"], min_abs_res=0.05)
    assert txt_neg == "-B -A"

    # Empty (all below threshold)
    assert _s02.make_residual_target_text(np.array([0.01, -0.02]), np.zeros(2), ["A", "B"], min_abs_res=0.05) == ""


class _ToySoftcapLM(torch.nn.Module):
    """Minimal causal LM with logits_to_keep and Gemma-4 softcapping for exact loss & grad parity test."""

    def __init__(self, vocab: int = 32, dim: int = 8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, dim)
        self.lora_a = torch.nn.Linear(dim, 4, bias=False)
        self.lora_b = torch.nn.Linear(4, dim, bias=False)
        self.head = torch.nn.Linear(dim, vocab, bias=False)
        torch.nn.init.normal_(self.lora_b.weight, std=0.1)

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
        h = self.emb(input_ids)
        h = h + self.lora_b(self.lora_a(h))
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = self.head(h)
        logits = 30.0 * torch.tanh(logits / 30.0)
        return type("Out", (), {"logits": logits})()


def test_supervised_loss_and_lora_gradient_parity():
    torch.manual_seed(7)
    m_full = _ToySoftcapLM()
    m_slice = _ToySoftcapLM()
    m_slice.load_state_dict(m_full.state_dict())

    for bs in (1, 2):
        ids = torch.randint(1, 30, (bs, 12))
        mask = torch.ones_like(ids)
        lbl = torch.full_like(ids, -100)
        lbl[0, 7:] = ids[0, 7:]
        if bs == 2:
            lbl[1, 9:] = ids[1, 9:]

        m_full.zero_grad()
        m_slice.zero_grad()
        loss_full = _s02.compute_supervised_causal_lm_loss(m_full, ids, mask, lbl, use_logits_to_keep=False)
        loss_slice = _s02.compute_supervised_causal_lm_loss(m_slice, ids, mask, lbl, use_logits_to_keep=True)
        assert torch.allclose(loss_full, loss_slice, atol=1e-6, rtol=1e-6)

        loss_full.backward()
        loss_slice.backward()
        for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_slice.named_parameters()):
            assert n1 == n2
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-6), f"Gradient mismatch on {n1}"


def test_grad_accum_windows_partial_tail():
    assert _s02.compute_grad_accum_windows(10, 4) == [4, 4, 2]
    assert _s02.compute_grad_accum_windows(8, 4) == [4, 4]
    assert _s02.compute_grad_accum_windows(3, 16) == [3]


def test_script01_reuse_and_script02_decoder_end_to_end(tmp_path: Path):
    # Create a tiny synthetic bundle
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    genes = np.asarray(["G0", "G1", "G2", "G3"])
    X_ctrl = np.array([[1.0, 2.0, 0.5, 0.0], [1.2, 1.8, 0.6, 0.1]], dtype=np.float32)
    X_treat = np.array(
        [
            [1.5, 1.7, 0.5, 0.2],  # Donor 1 (test)
            [1.3, 1.9, 0.7, 0.0],  # Donor 2 (train)
            [1.6, 1.4, 0.4, 0.3],  # Donor 3 (train)
        ],
        dtype=np.float32,
    )
    atomic_savez_compressed(
        bdir / "op3_pseudobulk_bundle.npz",
        X_ctrl_unique=X_ctrl,
        X_treat=X_treat,
        genes=genes,
        ifng_genes=np.asarray(["G0", "G1"]),
        ifna_genes=np.asarray(["G2"]),
    )
    import pandas as pd

    meta = pd.DataFrame(
        [
            {"stratum_id": "Donor 1|p1|DrugA|T cells", "donor_id": "Donor 1", "plate_name": "p1", "sm_name": "DrugA", "cell_type": "T cells", "SMILES": "CCO", "dose_uM": 1.0, "n_treat_cells": 40, "n_ctrl_cells": 50, "ctrl_idx": 0, "is_seen_drug": True},
            {"stratum_id": "Donor 2|p2|DrugA|T cells", "donor_id": "Donor 2", "plate_name": "p2", "sm_name": "DrugA", "cell_type": "T cells", "SMILES": "CCO", "dose_uM": 1.0, "n_treat_cells": 40, "n_ctrl_cells": 50, "ctrl_idx": 1, "is_seen_drug": True},
            {"stratum_id": "Donor 3|p2|DrugA|T cells", "donor_id": "Donor 3", "plate_name": "p2", "sm_name": "DrugA", "cell_type": "T cells", "SMILES": "CCO", "dose_uM": 1.0, "n_treat_cells": 40, "n_ctrl_cells": 50, "ctrl_idx": 1, "is_seen_drug": True},
        ]
    )
    meta.to_csv(bdir / "op3_pseudobulk_meta.csv", index=False)
    fmd = {d: {g: 0.05 for g in genes.tolist()} for d in ("Donor 1", "Donor 2", "Donor 3")}
    atomic_write_text(bdir / "fold_mean_deltas.json", json.dumps(fmd))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bdir.iterdir() if p.is_file()}
    atomic_write_text(bdir / "bundle_checksums.json", json.dumps(digests))

    # Create cached Stage-1 train JSONL and train a fold-local decoder via script 02
    train_jsonl = tmp_path / "train_stage1.jsonl"
    train_jsonl.write_text(
        json.dumps({"stratum_id": "Donor 2|p2|DrugA|T cells", "stage1_text": "+G0 -G1"}) + "\n"
        + json.dumps({"stratum_id": "Donor 3|p2|DrugA|T cells", "stage1_text": "+G0 -G1 +G3"}) + "\n",
        encoding="utf-8",
    )
    dec_dir = tmp_path / "custom_dec"
    # Missing stage1_provenance.json must fail by default
    res_unverified = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "02_train_op3_decoder_and_qlora.py"),
            "--mode", "decoder",
            "--bundle-dir", str(bdir),
            "--test-donor", "Donor 1",
            "--train-stage1-jsonl", str(train_jsonl),
            "--out-dir", str(dec_dir),
            "--epochs", "3",
        ],
        capture_output=True,
        text=True,
    )
    assert res_unverified.returncode != 0

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "02_train_op3_decoder_and_qlora.py"),
            "--mode", "decoder",
            "--bundle-dir", str(bdir),
            "--test-donor", "Donor 1",
            "--train-stage1-jsonl", str(train_jsonl),
            "--allow-unverified-train-jsonl",
            "--out-dir", str(dec_dir),
            "--epochs", "3",
        ],
        check=True,
    )
    assert (dec_dir / "model.safetensors").exists()
    assert (dec_dir / "decoder_train_metrics.json").exists()

    # Reuse cached test Stage-1 JSONL with script 01 + custom decoder
    test_cache = tmp_path / "test_cache.jsonl"
    test_cache.write_text(
        json.dumps({"stratum_id": "Donor 1|p1|DrugA|T cells", "stage1_text": "+G0 -G1"}) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    # Missing provenance on reuse must fail by default
    res_missing_prov = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "01_run_cellgemma_zeroshot.py"),
            "--bundle-dir", str(bdir),
            "--out-dir", str(out_dir),
            "--test-donor", "Donor 1",
            "--decoder", "custom",
            "--custom-decoder-path", str(dec_dir),
            "--reuse-stage1-jsonl", str(test_cache),
            "--mean-source", "fold_local",
        ],
        capture_output=True,
        text=True,
    )
    assert res_missing_prov.returncode != 0

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "01_run_cellgemma_zeroshot.py"),
            "--bundle-dir", str(bdir),
            "--out-dir", str(out_dir),
            "--test-donor", "Donor 1",
            "--decoder", "custom",
            "--custom-decoder-path", str(dec_dir),
            "--reuse-stage1-jsonl", str(test_cache),
            "--allow-provenance-mismatch",
            "--mean-source", "fold_local",
        ],
        check=True,
    )
    pred = np.load(out_dir / "predictions.npz", allow_pickle=False)
    assert list(pred["stratum_ids"]) == ["Donor 1|p1|DrugA|T cells"]
    assert list(pred["genes"]) == ["G0", "G1", "G2", "G3"]
    assert pred["n_up_parsed"][0] == 1
    assert pred["n_down_parsed"][0] == 1
    assert (out_dir / "stage1_generations.jsonl").exists()
    assert len((out_dir / "stage1_generations.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 1

    # Reusing out_dir's cache with a DIFFERENT max_new_tokens must fail provenance check!
    out_dir2 = tmp_path / "eval_out_diff_cap"
    res_diff_cap = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "01_run_cellgemma_zeroshot.py"),
            "--bundle-dir", str(bdir),
            "--out-dir", str(out_dir2),
            "--test-donor", "Donor 1",
            "--decoder", "custom",
            "--custom-decoder-path", str(dec_dir),
            "--reuse-stage1-jsonl", str(out_dir / "stage1_generations.jsonl"),
            "--max-new-tokens", "2048",
            "--mean-source", "fold_local",
        ],
        capture_output=True,
        text=True,
    )
    assert res_diff_cap.returncode != 0

    # Self-reuse path must be rejected
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "01_run_cellgemma_zeroshot.py"),
            "--bundle-dir", str(bdir),
            "--out-dir", str(out_dir),
            "--test-donor", "Donor 1",
            "--decoder", "custom",
            "--custom-decoder-path", str(dec_dir),
            "--reuse-stage1-jsonl", str(out_dir / "stage1_generations.jsonl"),
            "--mean-source", "fold_local",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script01_fail_closed_ids_and_token_cache():
    script = _load_script("01_run_cellgemma_zeroshot.py")
    with pytest.raises(ValueError, match="missing from fold"):
        script.validate_requested_ids({"s1", "absent"}, {"s1"})
    script.validate_requested_ids({"s1"}, {"s1", "s2"})
    for record in ({}, {"generated_token_ids": []}, {"generated_token_ids": [True]}, {"generated_token_ids": [1], "generated_tokens": 2}):
        with pytest.raises(ValueError, match="generated_token_ids"):
            script.validate_cached_token_ids({"s1": record})
    script.validate_cached_token_ids({"s1": {"generated_token_ids": [], "n_generated_tokens": 0}, "s2": {"generated_token_ids": [1, 2]}})


def test_bundle_manifest_rejects_changed_and_missing_required_files(tmp_path):
    from src.cellgemma_client import sha256_file, verify_bundle_checksums
    assert verify_bundle_checksums(tmp_path) == {}
    with pytest.raises(ValueError, match="Missing bundle checksum manifest"):
        verify_bundle_checksums(tmp_path, require_manifest=True)
    names = ["op3_pseudobulk_bundle.npz", "op3_pseudobulk_meta.csv", "fold_mean_deltas.json", "pilot.json"]
    for name in names:
        (tmp_path / name).write_text(name)
    digests = {name: sha256_file(tmp_path / name) for name in names}
    (tmp_path / "bundle_checksums.json").write_text(json.dumps(digests))
    assert verify_bundle_checksums(tmp_path) == digests
    (tmp_path / "pilot.json").write_text("edited")
    with pytest.raises(ValueError, match="pilot.json"):
        verify_bundle_checksums(tmp_path)
    (tmp_path / "pilot.json").unlink()
    assert set(verify_bundle_checksums(tmp_path)) == set(names[:3])
    (tmp_path / names[0]).unlink()
    with pytest.raises(ValueError, match=names[0]):
        verify_bundle_checksums(tmp_path)


@pytest.mark.parametrize("kind", ["decoder", "qlora"])
def test_fold_artifact_provenance_checks_donor_and_bundle(tmp_path, kind):
    from src.cellgemma_client import validate_fold_artifact_provenance
    artifact = tmp_path / "adapter" if kind == "qlora" else tmp_path
    provenance = tmp_path / f"{kind}_provenance.json"
    with pytest.raises(ValueError, match="Missing"):
        validate_fold_artifact_provenance(artifact, kind, "Donor 1", "expected")
    for donor, digest, message in [("Donor 2", "expected", "test_donor"), ("Donor 1", "wrong", "bundle_sha256")]:
        data = dict(test_donor=donor, bundle_sha256=digest)
        provenance.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=message):
            validate_fold_artifact_provenance(artifact, kind, "Donor 1", "expected")
        assert validate_fold_artifact_provenance(artifact, kind, "Donor 1", "expected", allow_mismatch=True) == data
    provenance.write_text(json.dumps(dict(test_donor="Donor 1", bundle_sha256="expected")))
    assert validate_fold_artifact_provenance(artifact, kind, "Donor 1", "expected")["test_donor"] == "Donor 1"


def test_adapter_provenance_compares_content_across_paths(tmp_path):
    import hashlib
    from src.cellgemma_client import sha256_directory, sha256_file

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    for name in ["adapter_config.json", "README.md"]:
        (adapter / name).write_bytes(name.encode("utf-8"))
    contents = "".join(f"{name}\x00{sha256_file(adapter / name)}\n" for name in ["README.md", "adapter_config.json"])
    content_hash = hashlib.sha256(contents.encode("utf-8")).hexdigest()
    assert sha256_directory(adapter) == content_hash
    script = _load_script("01_run_cellgemma_zeroshot.py")
    path = tmp_path / "stage1_provenance.json"
    path.write_text(json.dumps(dict(lora_adapter="/mnt/checkpoints/adapter", lora_adapter_sha256=content_hash)))
    expected = dict(lora_adapter=r"E:\checkpoints\adapter", lora_adapter_sha256=content_hash)
    assert script._check_provenance(path, expected, False)["lora_adapter_sha256"] == content_hash
    for changes in [{"lora_adapter": None}, {"lora_adapter_sha256": "different"}]:
        with pytest.raises(RuntimeError, match="lora_adapter"):
            script._check_provenance(path, {**expected, **changes}, False)


def test_qlora_writer_publishes_provenance_after_successful_save(tmp_path):
    from src.cellgemma_client import validate_fold_artifact_provenance
    script = _load_script("02_train_op3_decoder_and_qlora.py")
    metrics = dict(test_donor="Donor 1", bundle_sha256="bundle", model_id="model", revision="pinned")

    class Adapter:
        def save_pretrained(self, path):
            assert not (tmp_path / "qlora_provenance.json").exists()
            Path(path).mkdir(exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}")

    adapter = script.save_qlora_artifacts(Adapter(), tmp_path, metrics)
    assert (adapter / "adapter_config.json").exists()
    assert validate_fold_artifact_provenance(adapter, "qlora", "Donor 1", "bundle") == metrics

    class BrokenAdapter:
        def save_pretrained(self, path):
            raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        script.save_qlora_artifacts(BrokenAdapter(), tmp_path, metrics)
    assert not (tmp_path / "qlora_provenance.json").exists()


def test_stage1_resume_orders_records_and_preserves_reuse_lineage(tmp_path, monkeypatch):
    import pandas as pd
    from src.cellgemma_client import sha256_file
    script = _load_script("01_run_cellgemma_zeroshot.py")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    np.savez(bundle / "op3_pseudobulk_bundle.npz",
             genes=np.array(["A", "B"]), X_treat=np.array([[2., 1.], [1., 2.]]),
             X_ctrl_unique=np.ones((1, 2)))
    pd.DataFrame(dict(stratum_id=["first", "second"], donor_id="Donor 1", ctrl_idx=0,
                      is_seen_drug=False)).to_csv(bundle / "op3_pseudobulk_meta.csv", index=False)
    (bundle / "fold_mean_deltas.json").write_text('{"Donor 1": {}}')
    (bundle / "bundle_checksums.json").write_text(json.dumps({p.name: sha256_file(p) for p in bundle.iterdir() if p.is_file()}))
    monkeypatch.setattr(script, "load_pretrained_decoder", lambda *a, **kw: (torch.nn.Identity(), {}))
    monkeypatch.setattr(script, "reconstruct_from_text", lambda *a, **kw: (
        np.ones(2), None, {"n_up_parsed": 0, "n_down_parsed": 0, "n_unknown_tokens": 0, "n_conflict_tokens": 0,
                           "frac_non_zero_residuals": 0.},
    ))
    common = ["script", "--bundle-dir", str(bundle), "--test-donor", "Donor 1", "--revision", "pinned"]
    source = tmp_path / "source"
    source.mkdir()
    cache = source / "stage1_generations.jsonl"
    cache.write_text('{"stratum_id": "second", "stage1_text": "+A"}\n{"stratum_id": "first", "stage1_text": "-A"}\n')
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", common + ["--out-dir", str(out), "--reuse-stage1-jsonl", str(cache),
                                             "--allow-provenance-mismatch"])
    (source / "stage1_provenance.json").write_text('{"resolved_revision": "historical"}')
    script.main()
    ordered = out / cache.name
    for metadata in ["stage1_provenance.json", "run_summary.json"]:
        record = json.loads((out / metadata).read_text())
        assert record["stage1_generations_sha256"] == sha256_file(ordered)
        assert record["source_stage1_sha256"] == sha256_file(cache)
        assert record["source_stage1_resolved_revision"] == record["effective_stage1_resolved_revision"] == "historical"
        assert record["stage1_revision_verified"] is False
    assert [json.loads(line)["stratum_id"] for line in ordered.read_text().splitlines()] == ["first", "second"]
    final = out / "stage1_provenance.json"
    progress = out / "stage1_provenance.in_progress.json"
    data = json.loads(final.read_text())
    del data["stage1_generations_sha256"]
    progress.write_text(json.dumps(data))
    final.unlink()
    ordered.write_bytes(cache.read_bytes())
    monkeypatch.setattr(sys, "argv", common + ["--out-dir", str(out), "--resume"])
    script.main()
    assert not progress.exists()
    assert json.loads(final.read_text())["effective_stage1_resolved_revision"] == "historical"
    assert json.loads(final.read_text())["stage1_generations_sha256"] == sha256_file(ordered)
    assert [json.loads(line)["stratum_id"] for line in ordered.read_text().splitlines()] == ["first", "second"]


def test_cap_provenance_requires_sufficient_generation_cap_and_effective_revision():
    script = _load_script("06_eval_cap_sensitivity.py")
    data = dict(revision="pinned", resolved_revision="pinned", max_new_tokens=8192)
    caps = [2048, 4096, 8192]
    script.validate_trajectory_provenance(data, "pinned", caps)
    for changes in [{"resolved_revision": None}, {"effective_stage1_resolved_revision": "old"},
                    {"source_stage1_resolved_revision": None}, {"stage1_revision_verified": False}]:
        with pytest.raises(ValueError, match="revision mismatch"):
            script.validate_trajectory_provenance({**data, **changes}, "pinned", caps)
    with pytest.raises(ValueError, match="max_new_tokens"):
        script.validate_trajectory_provenance({**data, "max_new_tokens": 2048}, "pinned", caps)


def test_decoder_eq_m10_weighting():
    # Equal squared errors: the overshoot receives exactly 50 times the weight.
    pred = torch.tensor([2., 0.], requires_grad=True)
    target = torch.tensor([1., 1.])
    assert _s02.decoder_loss(pred[:1], target[:1]).item() == 50.
    assert _s02.decoder_loss(pred[1:], target[1:]).item() == 1.
    assert _s02.decoder_loss(pred, target, "mse").item() == 1.
    _s02.decoder_loss(pred, target).backward()
    assert torch.isfinite(pred.grad).all()


def test_ground_truth_decoder_training_zero_baselines(tmp_path, monkeypatch):
    import argparse
    import pandas as pd
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    ctrl = np.array([[0., 1e-8, 0.5, 1.]], dtype=np.float32)
    # Opposite training changes make mean-shift zero, preserving the edge-case baselines.
    true = np.array([[0.2, 0.3, 0.7, 1.3], [-0.2, -0.3, 0.3, 0.7], [99., 99., 99., 99.]], dtype=np.float32)
    atomic_savez_compressed(bundle_dir / "op3_pseudobulk_bundle.npz", X_ctrl_unique=ctrl, X_treat=true, genes=np.array(["A", "B", "C", "D"]))
    pd.DataFrame({"donor_id": ["Donor 2", "Donor 3", "Donor 1"], "is_seen_drug": [True, True, False], "stratum_id": ["a", "b", "heldout"], "ctrl_idx": [0, 0, 0]}).to_csv(bundle_dir / "op3_pseudobulk_meta.csv", index=False)
    (bundle_dir / "fold_mean_deltas.json").write_text('{"Donor 1": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}}')
    (bundle_dir / "bundle_checksums.json").write_text(json.dumps({p.name: sha256_file(p) for p in bundle_dir.iterdir() if p.is_file()}))
    snapshots = []
    original = _s02.ExpressionDecoder
    def track(*args, **kwargs):
        model = original(*args, **kwargs)
        snapshots.append((model, {k: v.detach().clone() for k, v in model.named_parameters()}))
        return model
    monkeypatch.setattr(_s02, "ExpressionDecoder", track)
    args = argparse.Namespace(decoder_train_source="ground_truth", train_stage1_jsonl=None, out_dir=tmp_path / "decoder", bundle_dir=bundle_dir, test_donor="Donor 1", min_abs_res=0.05, max_target_genes=256, conflict_policy="first_wins", allow_partial_train=False, batch_size=4096, epochs=1, lr=1e-3, decoder_loss="asymmetric_eq_m10", revision="test-rev", eval_oracle_gt=True)
    _s02.train_decoder_mode(args)
    model, before = snapshots[0]
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())
    prov = json.loads((args.out_dir / "decoder_provenance.json").read_text())
    assert prov["decoder_train_source"] == "ground_truth_eq_m8"
    assert prov["loss"] == "asymmetric_eq_m10" and prov["overpredict_weight"] == 50.
    assert prov["n_train_strata"] == 2 and prov["n_gene_instances"] == 8
    assert prov["revision"] == "test-rev" and np.isfinite(prov["train_loss_final"])
    assert prov["min_abs_res"] == 0.05 and prov["max_target_genes"] == 256
    assert prov["test_donor"] == "Donor 1"
    assert json.loads((args.out_dir / "oracle_gt_eval.json").read_text())["label"] == "ORACLE_GT_LIST_DIAGNOSTIC"
    np.testing.assert_allclose(list(json.loads((args.out_dir / "mean_delta_global.json").read_text()).values()), np.zeros(4), atol=1e-7)
    reloaded = original()
    reloaded.load_state_dict(safetensors.torch.load_file(str(args.out_dir / "op3_local_decoder.safetensors")))
    reloaded.eval()
    from src.cellgemma_client import build_decoder_features
    features, baseline, _ = build_decoder_features(["A", "B"], ["C"], {"A": 0, "B": 1, "C": 2, "D": 3}, ctrl[0])
    with torch.no_grad():
        assert torch.equal(model(torch.from_numpy(features), torch.from_numpy(baseline)), reloaded(torch.from_numpy(features), torch.from_numpy(baseline)))


def test_cap_sensitivity_parity_materiality_and_missing_ids():
    script = _load_script("06_eval_cap_sensitivity.py")
    class Tokenizer:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join({1: "+A", 2: "-B"}[i] for i in ids)
    rec = {"stratum_id": "s", "generated_token_ids": [1, 2], "stage1_text": "+A -B"}
    assert script.validate_full_decode(Tokenizer(), rec) == [1, 2]
    with pytest.raises(ValueError, match="parity"):
        script.validate_full_decode(Tokenizer(), {**rec, "stage1_text": "+A"})
    ids = [str(i) for i in range(16)]
    script.validate_condition_ids(ids, ids)
    with pytest.raises(ValueError, match="mismatch"):
        script.validate_condition_ids(ids, ids[:-1])
    assert all(script.materiality_flags(0.1, 0.13, 1., 1.06).values())
    assert not any(script.materiality_flags(0.1, 0.11, 1., 1.01).values())
    assert script.materiality_flags(0., 0., 0., 1.)["rel_rmse_change_ge_5pct"]
    assert np.isnan(script._pearson(np.ones(4), np.arange(4, dtype=float)))


def test_resolve_lora_adapter_dir(tmp_path: Path):
    from src.cellgemma_client import resolve_lora_adapter_dir
    assert resolve_lora_adapter_dir(None) is None
    nested = tmp_path / "out" / "adapter"
    nested.mkdir(parents=True)
    (nested / "adapter_config.json").write_text("{}")
    assert resolve_lora_adapter_dir(tmp_path / "out") == nested
    assert resolve_lora_adapter_dir(nested) == nested


def test_push_stage1_checkpoint_safe(tmp_path: Path, monkeypatch):
    import remote.hf_sync as hf_sync

    script = _load_script("01_run_cellgemma_zeroshot.py")
    calls = []

    def fake_push(repo_id, local_dir, path_in_repo="results", commit_message=""):
        calls.append((repo_id, Path(local_dir), path_in_repo, commit_message))

    monkeypatch.setattr(hf_sync, "push_folder", fake_push)
    assert script._push_stage1_checkpoint_safe(tmp_path, None, "prefix", 1, 10, "Donor 1") is False
    assert calls == []

    assert script._push_stage1_checkpoint_safe(
        tmp_path, "owner/repo", "results_raw_pc/d1/eval/", 16, 104, "Donor 1",
    ) is True
    assert calls == [(
        "owner/repo", tmp_path, "results_raw_pc/d1/eval", "Stage-1 Donor 1 progress 16/104",
    )]

    def broken_push(*args, **kwargs):
        raise RuntimeError("transient hub outage")

    monkeypatch.setattr(hf_sync, "push_folder", broken_push)
    assert script._push_stage1_checkpoint_safe(
        tmp_path, "owner/repo", "results_raw_pc/d1/eval", 32, 104, "Donor 1",
    ) is False
