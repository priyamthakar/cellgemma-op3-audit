"""Tests for the prespecified joint observed-donor bootstrap."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/07_aggregate_paper_results.py"
spec = importlib.util.spec_from_file_location("paper_aggregation", SCRIPT)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


def test_joint_three_donor_cluster_bootstrap():
    rows = []
    # Unequal donor and drug stratum counts must not affect their weights.
    for donor in range(3):
        for drug in range(28):
            for cell in range(1 + (donor + drug) % 4):
                value = donor*100 + drug*2 + cell
                rows.append(dict(donor=f"Donor {donor+1}", drug=f"D{drug:02}",
                                 cell_type=f"C{cell}", x=value, y=value+7))
    frame = pd.DataFrame(rows)
    estimates, per_drug, samples, draws = paper.joint_bootstrap(frame, ["x", "y"], 101, 7)
    expected = np.array([np.mean([d*100 + k*2 + ((d+k) % 4)/2 for d in range(3)]) for k in range(28)])
    np.testing.assert_allclose(per_drug.x, expected)
    assert estimates[0]["estimate"] == pytest.approx(expected.mean())
    np.testing.assert_allclose(samples[:, 0], expected[draws].mean(1))
    np.testing.assert_allclose(samples[:, 1] - samples[:, 0], 7)
    assert draws.shape == (101, 28)
    assert estimates[0]["n_donors_present"] == 3
    np.testing.assert_allclose([estimates[0]["ci95_lo"], estimates[0]["ci95_hi"]], np.percentile(expected[draws].mean(1), [2.5, 97.5]))
    # Replicates implement the same draw for all donors, not independent draws.
    for b in range(101):
        manual = []
        for k in draws[b]:
            drug = f"D{k:02}"
            manual.append(np.mean([frame.loc[(frame.donor == f"Donor {d+1}") & (frame.drug == drug), "x"].mean() for d in range(3)]))
        assert samples[b, 0] == pytest.approx(np.mean(manual))


def test_factorial_interaction_and_pairing():
    frame = pd.DataFrame({f"{m}::r": np.array([1., 2., 3.]) + effect
                          for m, effect in zip(paper.FACTORIAL, [0, 2, 3, 11])})
    effects = paper.factorial_contrasts(frame, "r")
    for name, expected in [("QLoRA_Stage1_Effect", 3), ("LocalDecoder_Stage2_Effect", 2),
                           ("Joint_Adaptation_Effect", 11), ("Interaction", 6)]:
        np.testing.assert_allclose(effects[name], expected)


def make_metrics(donor, offset=0):
    rows = []
    for k in range(28):
        for cell in ["B", "Myeloid", "NK", "T"][:donor+1]:
            val = .1 + k*.005 + donor*.01 + offset
            rows.append(dict(stratum_id=f"Donor {donor}|plate|D{k:02}|{cell}",
                             sm_name=f"D{k:02}", cell_type=cell, is_seen_drug=False,
                             matched_pearson=val, matched_rmse=.4-offset,
                             reassigned_mean_pearson=val-.03, reassigned_mean_rmse=.5,
                             reassigned_uniform_mean_pearson=val-.02, reassigned_uniform_mean_rmse=.6,
                             meanshift_pearson=val-.01, meanshift_rmse=.45,
                             fold_local_meanshift_pearson=val-.015, fold_local_meanshift_rmse=.46,
                             stage1_sign_acc=.6+offset, stage1_reassigned_sign_acc=.55, stage1_uniform_sign_acc=.56))
    return pd.DataFrame(rows)


def make_bundle(root_parent: Path) -> str:
    import hashlib
    bundle_dir = root_parent / "data" / "op3_raw_pc_pseudobulk"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.concat([make_metrics(n).assign(donor_id=f"Donor {n}") for n in range(1, 4)], ignore_index=True)
    metadata.to_csv(bundle_dir / "op3_pseudobulk_meta.csv", index=False)
    bundle_path = bundle_dir / "op3_pseudobulk_bundle.npz"
    bundle_path.write_bytes(b"synthetic bundle")
    (bundle_dir / "fold_mean_deltas.json").write_text(json.dumps({f"Donor {n}": {"GENE": 0.1 * n} for n in range(1, 4)}))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle_dir.iterdir() if p.is_file() and p.name != "bundle_checksums.json"}
    (bundle_dir / "bundle_checksums.json").write_text(json.dumps(digests))
    return digests["op3_pseudobulk_bundle.npz"]


def save_run(path, donor, offset=0, bundle_sha="synthetic"):
    path.mkdir(parents=True, exist_ok=True)
    make_metrics(donor, offset).to_csv(path / "per_stratum_paired_metrics.csv", index=False)
    is_factorial = "eval_4bit_" in path.name
    is_qlora = "eval_4bit_qlora_" in path.name
    adapter_sha = f"adapter_sha_d{donor}" if is_qlora else None
    run = dict(revision=paper.PINNED_REVISION, resolved_revision=paper.PINNED_REVISION,
               mean_source="decoder_pretrained" if path.name.endswith("strict_zs_tahoe") else "fold_local",
               load_in_4bit=is_factorial, max_new_tokens=2048,
               lora_adapter=str(path.parent / "adapter" / "adapter") if is_qlora else None,
               lora_adapter_sha256=adapter_sha,
               stage1_generations_sha256=f"s1_sha_d{donor}_{'qlora' if is_qlora else 'off'}",
               n_strata=107, n_hit_max_new_tokens=75, mean_generated_tokens=1481.,
               mean_unknown_tokens=73.327, mean_conflict_tokens=2.757, bundle_sha256=bundle_sha)
    (path / "run_summary.json").write_text(json.dumps(run))
    if is_factorial:
        if is_qlora:
            (path.parent / "adapter").mkdir(exist_ok=True)
            (path.parent / "adapter" / "qlora_provenance.json").write_text(json.dumps(dict(
                test_donor=f"Donor {donor}", bundle_sha256=bundle_sha,
                model_id="google/cellgemma-e4b", revision=paper.PINNED_REVISION,
            )))
            (path.parent / "parity_4bit_qlora_on.json").write_text(json.dumps(dict(
                passed=True, load_in_4bit=True, lora_adapter="adapter",
                revision=paper.PINNED_REVISION, bundle_sha256=bundle_sha,
                lora_adapter_sha256=adapter_sha,
            )))
        else:
            (path.parent / "parity_4bit_adapter_off.json").write_text(json.dumps(dict(
                passed=True, load_in_4bit=True, lora_adapter=None,
                revision=paper.PINNED_REVISION, bundle_sha256=bundle_sha,
            )))
    if "op3_local" in path.name:
        (path / "decoder_provenance.json").write_text(json.dumps(dict(
            decoder_train_source="ground_truth_eq_m8", loss="asymmetric_eq_m10",
            test_donor=f"Donor {donor}", bundle_sha256=bundle_sha, revision=paper.PINNED_REVISION,
        )))
    (path / "causal_control_summary.json").write_text(json.dumps({
        "n_uniform_perms": 200, "verdict": "SIGNAL_CONFIRMED", "mandatory_unseen_gate_eligible": True,
        "gene_scope": "full_genome", "test_donor": f"Donor {donor}",
    }))


@pytest.mark.parametrize("optional", [False, True])
def test_end_to_end_three_donors(tmp_path, optional):
    root, out = tmp_path / "results", tmp_path / "paper"
    bsha = make_bundle(tmp_path)
    for donor in range(1, 4):
        for method in paper.FROZEN:
            save_run(root / f"donor{donor}_unseen_pinned" / ("causal_"+method), donor, bundle_sha=bsha)
        if optional:
            for method, effect in zip(paper.FACTORIAL, [0, .02, .03, .11]):
                save_run(root / f"donor{donor}_qlora_factorial" / ("causal_"+method), donor, effect, bundle_sha=bsha)
            # Exercise requested and actual upstream filenames.
            for mode in ["tx1", "expr_raw"]:
                path = root / "tahoex1_control" / f"donor{donor}_unseen_{mode}"
                path.mkdir(parents=True)
                (path / ("tahoex1_summary.json" if mode == "tx1" else "run_summary.json")).write_text("{}")
                f = make_metrics(donor)
                rng = np.random.default_rng(4)
                true = rng.normal(size=(len(f), 10))
                np.savez(path / ("preds.npz" if mode == "tx1" else "predictions.npz"),
                         stratum_ids=f.stratum_id.to_numpy(str), pred_lfc=true+.1*rng.normal(size=true.shape), true_lfc=true)
    if optional:
        path = root / "job1_parity_and_cap" / "eval_strict_zs_tahoe"
        path.mkdir(parents=True)
        (path / "cap_sensitivity_summary.json").write_text(json.dumps({"caps": [{"cap_tokens": c, "mean_delta_natlog_pearson": .2} for c in [2048, 4096, 8192]]}))
        (path.parent / "bf16_parity.json").write_text('{"passed": true}')
        cap = pd.concat([make_metrics(1).assign(cap_tokens=c) for c in [2048, 4096, 8192]])
        cap.rename(columns={"matched_pearson": "pearson", "matched_rmse": "rmse", "stage1_sign_acc": "sign_accuracy"}).to_csv(path / "per_stratum_cap_metrics.csv", index=False)
    result = subprocess.run([sys.executable, str(SCRIPT), "--results-root", str(root), "--out-dir", str(out), "--n-boot", "41"], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((out / "paper_summary.json").read_text())
    assert summary["is_final_3donor_pinned"] is True
    assert summary["is_complete_campaign_3donor_pinned"] is optional
    assert summary["n_donors_present"] == 3
    assert summary["n_common_unseen_drugs"] == 28
    for name in paper.TABLES:
        for ext in ["csv", "md"]:
            assert (out / "tables" / f"{name}.{ext}").exists()
        df_tbl = pd.read_csv(out / "tables" / f"{name}.csv")
        assert "n_donors_present" in df_tbl.columns
        if name in paper.TABLES[:3] and not df_tbl.empty:
            assert (df_tbl["status"] == "ok").all()
    figures = ["fig1_frozen_audit_and_causal_gate", "fig3_per_drug_heterogeneity"]
    if optional:
        assert summary["provenance_audit"]["all_factorial_provenance_verified"] is True
        assert summary["provenance_audit"]["factorial_provenance_scope"] == "metadata_and_stage1_hashes_verified"
        assert summary["provenance_audit"]["all_factorial_local_binaries_present"] is False
        rescue = summary["qlora_rescue_evaluation"]
        assert rescue["donor1"]["status"] == "RESCUE_SIGNAL"
        assert rescue["pooled_3donor"]["status"] == "RESCUE_SIGNAL"
        assert rescue["donor1"]["qlora_minus_adapter_off"]["ci95_lo"] == pytest.approx(.03)
        assert rescue["donor1"]["contrasts_vs_fold_local_meanshift"]["eval_4bit_qlora_op3_local"]["estimate"] == pytest.approx(.015)
        t2 = pd.read_csv(out / "tables" / f"{paper.TABLES[1]}.csv")
        assert {"frozen", "factorial"} <= set(t2["group"])
        figures += ["fig2_2x2_qlora_local_decoder_factorial", "fig4_cap_sensitivity_and_tahoex1"]
        factorial = summary["tables"][paper.TABLES[2]]
        interaction = next(r for r in factorial if r.get("contrast") == "Interaction" and r["metric"] == paper.METRICS[0])
        assert interaction["estimate"] == pytest.approx(.06)
        assert interaction["ci95_lo"] == pytest.approx(.06)
        q_local = next(r for r in factorial if r.get("contrast") == "QLoRA_Stage1_Effect_OP3Local" and r["metric"] == paper.METRICS[0])
        assert q_local["estimate"] == pytest.approx(.09)
        dec_q = next(r for r in factorial if r.get("contrast") == "LocalDecoder_Stage2_Effect_QLoRAOn" and r["metric"] == paper.METRICS[0])
        assert dec_q["estimate"] == pytest.approx(.08)
        tx = [r for r in summary["tables"][paper.TABLES[3]] if r["method"] == "Tahoe-x1 unseen tx1"]
        assert tx[0]["n_donors_present"] == 3
        assert tx[0]["n_drugs"] == 28
    for name in figures:
        for ext in ["png", "svg"]:
            assert (out / "figures" / f"{name}.{ext}").stat().st_size > 1000


def test_partial_historical_and_empty(tmp_path):
    root = tmp_path / "results"
    save_run(root / "donor1_unseen" / "causal_exactctrl_strict_zs_tahoe", 1)
    summary = paper.run(root, tmp_path / "out", 11, allow_partial_preview=True)
    assert summary["sources"][0]["provenance"] == "historical_unpinned"
    assert summary["n_donors_present"] == 1
    # Pinned directory existence disables the historical fallback.
    (root / "donor1_unseen_pinned").mkdir()
    summary = paper.run(root, tmp_path / "empty", 11, allow_partial_preview=True)
    assert summary["sources"] == []
    assert summary["n_common_unseen_drugs"] == 0


def test_nonfinite_does_not_silently_renormalize():
    f = pd.DataFrame({"donor": ["a", "a", "b", "b"], "drug": ["x", "y", "x", "y"],
                      "cell_type": ["B"]*4, "metric": [1., 2., np.nan, 4.]})
    estimates, _, _, _ = paper.joint_bootstrap(f, ["metric"], 10)
    assert estimates[0]["status"] == "missing_metric_values"
    assert np.isnan(estimates[0]["ci95_lo"])


def test_common_cohort_intersects_donors_not_their_union():
    a = paper.normalize(make_metrics(1), "Donor 1")
    b = paper.normalize(make_metrics(2), "Donor 2")
    b = b.loc[b.drug != "D27"]
    groups = {"frozen": {paper.FROZEN[0]: [a, b]}, "factorial": {}}
    warnings = []
    tables, common, _, _ = paper.aggregate_main(groups, [], 10, 42, warnings)
    assert len(common) == 27
    assert "D27" not in common
    assert all(r["n_donors_present"] == 2 for r in tables[0])
    assert all(r["n_drugs"] == 27 for r in tables[0])
    assert warnings


def test_provenance_local_gt_is_generated_arm_and_oracle_is_separate(tmp_path):
    root = tmp_path / "results"
    gate = root / "donor1_unseen" / "causal_exactctrl_calibrated_fold_local_op3_local_gt"
    save_run(gate, 1)
    # Actual layout uses a companion evaluation and an independently trained decoder.
    evaluation = gate.parent / "calibrated_fold_local_op3_local_gt"
    evaluation.mkdir()
    run = json.loads((gate / "run_summary.json").read_text())
    decoder = root / "donor1_local_decoder_gt"
    decoder.mkdir()
    run["decoder"] = str(decoder)
    (evaluation / "run_summary.json").write_text(json.dumps(run))
    (gate / "run_summary.json").unlink()
    (gate / "decoder_provenance.json").replace(decoder / "decoder_provenance.json")
    (decoder / "oracle_gt_eval.json").write_text(json.dumps(dict(
        label="ORACLE_GT_LIST_DIAGNOSTIC", strata=[dict(rmse=.1)])))
    groups, sources, _ = paper.discover(root)
    assert list(groups["frozen"]) == ["calibrated_fold_local_op3_local"]
    assert sources[0]["decoder_train_source"] == "ground_truth_eq_m8"
    assert sources[0]["oracle_diagnostic"] is False
    summary = paper.run(root, tmp_path / "paper" / "preview", 11, allow_partial_preview=True)
    rows = summary["tables"][paper.TABLES[3]]
    assert next(r for r in rows if r["method"] == "ORACLE_GT_LIST_DIAGNOSTIC")["estimate"] == .1
    assert not any("ORACLE" in r["method"] for r in summary["tables"][paper.TABLES[0]])
    # Removing provenance must not turn the suffix into either a primary or oracle identity.
    (decoder / "decoder_provenance.json").unlink()
    assert paper.discover(root)[0]["frozen"] == {}


@pytest.mark.parametrize("case", ["missing_donors", "historical_donor1", "wrong_revision", "missing_revision"])
def test_final_fail_closed_before_any_output(tmp_path, case):
    root, out = tmp_path / "results", tmp_path / "paper"
    bsha = make_bundle(tmp_path)
    for donor in range(1, 2 if case == "missing_donors" else 4):
        historical = case == "historical_donor1" and donor == 1
        for method in paper.FROZEN:
            directory = f"donor{donor}_unseen" + ("" if historical else "_pinned")
            path = root / directory / (("causal_exactctrl_" if historical else "causal_") + method)
            save_run(path, donor, bundle_sha=bsha)
            if donor == 1 and case in {"wrong_revision", "missing_revision"}:
                run = json.loads((path / "run_summary.json").read_text())
                run["resolved_revision"] = "wrong" if case == "wrong_revision" else None
                (path / "run_summary.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="all 3 donors pinned"):
        paper.run(root, out, 11)
    assert not out.exists()


@pytest.mark.parametrize("destination", ["paper", "paper/preview", "paper/tables", "paper/figures"])
def test_explicit_preview_is_routed_and_bannered(tmp_path, destination):
    root = tmp_path / "results"
    save_run(root / "donor1_unseen" / "causal_exactctrl_strict_zs_tahoe", 1)
    summary = paper.run(root, tmp_path / destination, 11, allow_partial_preview=True)
    out = tmp_path / "paper" / "preview"
    assert summary["is_final_3donor_pinned"] is False
    assert json.loads((out / "paper_summary.json").read_text())["is_final_3donor_pinned"] is False
    assert not (tmp_path / "paper" / "paper_summary.json").exists()
    for path in (out / "tables").glob("*.md"):
        assert path.read_text(encoding="utf-8").startswith(paper.PREVIEW_BANNER)
    row = summary["stage1_diagnostics"][0]
    assert row["n_hit_max_new_tokens"] == 75
    assert row["n_strata"] == 107
    assert row["mean_unknown_tokens"] == 73.327
    assert summary["provenance_audit"]["records"][0]["mean_source"] == "decoder_pretrained"


def test_qlora_optional_negative_gate_guard(tmp_path, monkeypatch):
    from argparse import Namespace
    train_spec = importlib.util.spec_from_file_location("paper_train", SCRIPT.parent / "02_train_op3_decoder_and_qlora.py")
    train = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(train)
    with pytest.raises(ValueError, match="Missing --frozen-gate-summary"):
        train.check_frozen_stage1_gate(Namespace(frozen_gate_summary=None))
    assert train.check_frozen_stage1_gate(Namespace(frozen_gate_summary=None, allow_missing_frozen_gate_for_tests=True)) is False
    assert train.check_frozen_stage1_gate(Namespace(frozen_gate_summary=None, pretokenize_only=True)) is False
    gate = tmp_path / "gate.json"
    args = Namespace(frozen_gate_summary=gate, allow_negative_stage1_gate=False, test_donor="Donor 1")
    data = dict(verdict="NO_DRUG_SPECIFIC_STAGE1_SIGNAL", mandatory_unseen_gate_eligible=True,
                gene_scope="full_genome", n_uniform_perms=200, conditions=[{"test_donor": "Donor 1"}])
    gate.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Frozen Stage-1 causal gate is negative"):
        train.train_qlora_mode(args)  # Must fail before imports, filesystem writes or GPU work.
    args.allow_negative_stage1_gate = True
    assert train.check_frozen_stage1_gate(args) is True
    data.update(verdict="SIGNAL_CONFIRMED", test_donor="Donor 1")
    gate.write_text(json.dumps(data))
    args.allow_negative_stage1_gate = False
    assert train.check_frozen_stage1_gate(args) is False
    # CLI parser accepts both new flags and dispatches with the same guard semantics.
    monkeypatch.setattr(sys, "argv", ["train", "--mode", "qlora", "--bundle-dir", str(tmp_path),
                                    "--test-donor", "Donor 1", "--out-dir", str(tmp_path / "out"),
                                    "--frozen-gate-summary", str(gate), "--allow-negative-stage1-gate"])
    captured = []
    monkeypatch.setattr(train, "train_qlora_mode", lambda parsed: captured.append(train.check_frozen_stage1_gate(parsed)))
    train.main()
    assert captured == [False]
    args.allow_negative_stage1_gate = True
    for changes, message in [
        ({"verdict": "UNKNOWN"}, "verdict"),
        ({"verdict": None}, "verdict"),
        ({"mandatory_unseen_gate_eligible": 1}, "ineligible"),
        ({"gene_scope": "locked_panel"}, "gene_scope"),
        ({"n_uniform_perms": 20}, "n_uniform_perms"),
        ({"test_donor": "Donor 2"}, "donor mismatch"),
    ]:
        gate.write_text(json.dumps({**data, **changes}))
        with pytest.raises(ValueError, match=message):
            train.check_frozen_stage1_gate(args)


def test_fold_mean_calibration_audit_checks_recorded_hashes(tmp_path):
    import hashlib
    root = tmp_path / "results"
    path = root / "donor2_unseen_pinned" / "causal_calibrated_fold_local_tahoe"
    save_run(path, 2)
    bundle_dir = tmp_path / "data" / "op3_raw_pc_pseudobulk"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "op3_pseudobulk_bundle.npz").write_bytes(b"synthetic bundle")
    fold = bundle_dir / "fold_mean_deltas.json"
    fold.write_text(json.dumps({"Donor 2": {"GENE": .1}}))
    fold_hash = hashlib.sha256(fold.read_bytes()).hexdigest()
    bundle_hash = hashlib.sha256(b"synthetic bundle").hexdigest()
    (bundle_dir / "bundle_checksums.json").write_text(json.dumps({"fold_mean_deltas.json": fold_hash}))
    run = json.loads((path / "run_summary.json").read_text())
    run["bundle_sha256"] = bundle_hash
    (path / "run_summary.json").write_text(json.dumps(run))
    sources = paper.discover(root)[1]
    audit = paper.provenance_audit(root, sources)
    assert audit["all_calibration_checks_verified"] is True
    assert audit["records"][0]["resolved_revision"] == paper.PINNED_REVISION
    fold.write_text(json.dumps({"Donor 2": {"GENE": .2}}))
    audit = paper.provenance_audit(root, sources)
    assert audit["fold_mean_deltas_checksum_verified"] is False
    assert audit["all_calibration_checks_verified"] is False
    sources[0]["run_summary"]["mean_source"] = "decoder_pretrained"
    sources[0]["run_summary"]["bundle_sha256"] = "wrong"
    audit = paper.provenance_audit(root, sources)
    assert audit["records"][0]["mean_source_verified"] is False
    assert audit["records"][0]["bundle_sha256_verified"] is False


@pytest.mark.parametrize("problem", ["missing_causal", "unverified_bundle", "reused_unpinned", "wrong_strata", "no_factorial"])
def test_certification_rejects_incomplete_evidence(tmp_path, problem):
    root = tmp_path / "results"
    bsha = "synthetic" if problem == "unverified_bundle" else make_bundle(tmp_path)
    for donor in range(1, 4):
        for method in paper.FROZEN:
            save_run(root / f"donor{donor}_unseen_pinned" / ("causal_" + method), donor, bundle_sha=bsha)
    arm = root / "donor1_unseen_pinned" / "causal_strict_zs_tahoe"
    if problem == "missing_causal":
        (arm / "causal_control_summary.json").unlink()
        message = "eligible causal_control_summary"
    elif problem == "reused_unpinned":
        (arm / "stage1_provenance.json").write_text(json.dumps(dict(
            resolved_revision=paper.PINNED_REVISION, source_stage1_resolved_revision=None,
        )))
        message = "all 3 donors pinned"
    elif problem == "unverified_bundle":
        bundle = tmp_path / "data" / "op3_raw_pc_pseudobulk"
        bundle.mkdir(parents=True)
        message = "calibration provenance are unverified"
    elif problem == "wrong_strata":
        frame = pd.read_csv(arm / "per_stratum_paired_metrics.csv")
        frame.iloc[1:].to_csv(arm / "per_stratum_paired_metrics.csv", index=False)
        message = "canonical unseen strata"
    else:
        message = "eval_4bit_off_tahoe requires all 3 donors pinned"
    with pytest.raises(ValueError, match=message):
        paper.run(root, tmp_path / "paper", 11, require_complete_campaign=problem == "no_factorial")
    assert not (tmp_path / "paper").exists()


def test_normalize_rejects_wrong_donor_even_for_seen_rows():
    frame = make_metrics(1).assign(donor_id="Donor 2", is_seen_drug=True)
    with pytest.raises(ValueError, match="Unexpected donor_id"):
        paper.normalize(frame, "Donor 1")


def test_positive_pearson_requires_strict_sign_accuracy_improvement():
    frame = paper.normalize(make_metrics(1), "Donor 1")
    frame["stage1_reassigned_sign_acc"] = frame["stage1_sign_acc"]
    frame["stage1_uniform_sign_acc"] = frame["stage1_sign_acc"] - .01
    groups = {"frozen": {paper.FROZEN[0]: [frame]}, "factorial": {}}
    tables, common, draws, _ = paper.aggregate_main(groups, [], 20, 42, [])
    exact, uniform, baseline, fold_local = [row for row in tables[1] if row["metric"] == paper.METRICS[0]]
    assert exact["ci95_lo"] > 0 and exact["pooled_gate"] == "NO_DRUG_SPECIFIC_STAGE1_SIGNAL"
    assert uniform["pooled_gate"] == "SIGNAL_CONFIRMED"
    for row in [baseline, fold_local]:
        assert row["pooled_gate"] is None and row["beats_baseline_95ci"] is True
    groups["factorial"] = {
        "eval_4bit_off_tahoe": [frame.assign(delta_natlog_pearson=frame.delta_natlog_pearson - .03)],
        "eval_4bit_qlora_tahoe": [frame],
    }
    rescue = paper.evaluate_qlora_rescue(groups, [], 20, 42, common, draws)
    assert rescue["donor1"]["status"] == "NO_RESCUE_SIGNAL"
    assert rescue["donor1"]["criteria"] == dict(
        qlora_minus_adapter_off_positive_ci=True, matched_minus_reassigned_positive_ci=True,
        matched_sign_accuracy_higher=False,
    )
    assert rescue["donor1"]["uniform_sensitivity"]["uniform_sign_higher"] is True
    assert rescue["pooled_3donor"]["status"] == "UNAVAILABLE"


def test_rmse_beats_baseline_direction_and_ridge_contrast():
    frame = paper.normalize(make_metrics(1), "Donor 1")
    frame["meanshift_rmse"] = frame["matched_rmse"] - 0.05  # Matched has WORSE (+0.05) RMSE than MeanShift
    frame["fold_local_meanshift_rmse"] = frame["matched_rmse"] + 0.05  # Matched has BETTER (-0.05) RMSE
    frame["ridge_pearson"] = frame["matched_pearson"] - 0.02
    frame["ridge_rmse"] = frame["matched_rmse"] + 0.03
    tables, _, _, _ = paper.aggregate_main({"frozen": {paper.FROZEN[0]: [frame]}, "factorial": {}}, [], 20, 42, [])
    rmse_rows = {r["contrast"]: r for r in tables[1] if r["metric"] == paper.METRICS[1]}
    assert rmse_rows["Matched - MeanShift"]["estimate"] == pytest.approx(0.05)
    assert rmse_rows["Matched - MeanShift"]["beats_baseline_95ci"] is False
    assert rmse_rows["Matched - FoldLocal_MeanShift"]["estimate"] == pytest.approx(-0.05)
    assert rmse_rows["Matched - FoldLocal_MeanShift"]["beats_baseline_95ci"] is True
    assert "Matched - GroupedCV_Ridge" in rmse_rows
    assert rmse_rows["Matched - GroupedCV_Ridge"]["beats_baseline_95ci"] is True


def test_rescue_certification_and_partial_factorial_guard(tmp_path):
    root = tmp_path / "results"
    bsha = make_bundle(tmp_path)
    for donor in range(1, 4):
        for method in paper.FROZEN:
            save_run(root / f"donor{donor}_unseen_pinned" / ("causal_" + method), donor, bundle_sha=bsha)
    for method, effect in zip(paper.FACTORIAL, [0, .02, .03, .11]):
        save_run(root / "donor1_qlora_factorial" / ("causal_" + method), 1, effect, bundle_sha=bsha)
    # Partial factorial present -> fail closed unless allow_partial_preview=True, never write to paper/
    with pytest.raises(ValueError, match="eval_4bit_off_tahoe requires all 3 donors pinned"):
        paper.run(root, tmp_path / "paper", 20)
    assert not (tmp_path / "paper").exists()
    preview = paper.run(root, tmp_path / "paper", 20, allow_partial_preview=True)
    assert (tmp_path / "paper" / "preview" / "paper_summary.json").exists()
    assert not (tmp_path / "paper" / "paper_summary.json").exists()
    assert preview["qlora_rescue_evaluation"]["donor1"]["status"] == "RESCUE_SIGNAL"
    assert preview["qlora_rescue_evaluation"]["pooled_3donor"]["status"] == "UNAVAILABLE"

    # Mutate parity_4bit_qlora_on -> rescue certification fails -> UNAVAILABLE
    pq = root / "donor1_qlora_factorial" / "parity_4bit_qlora_on.json"
    pq.write_text(json.dumps({**json.loads(pq.read_text()), "passed": False}))
    bad = paper.run(root, tmp_path / "paper2", 20, allow_partial_preview=True)
    assert bad["qlora_rescue_evaluation"]["donor1"]["status"] == "UNAVAILABLE"
    assert bad["qlora_rescue_evaluation"]["donor1"]["certification_passed"] is False

    # Mutate decoder_train_source="generated" on op3_local -> rejected by discover()
    pq.write_text(json.dumps({**json.loads(pq.read_text()), "passed": True}))
    dp = root / "donor1_qlora_factorial" / "causal_eval_4bit_qlora_op3_local" / "decoder_provenance.json"
    dp.write_text(json.dumps({"decoder_train_source": "generated", "loss": "asymmetric_eq_m10"}))
    groups, _, warnings = paper.discover(root)
    assert "eval_4bit_qlora_op3_local" not in groups["factorial"]
    assert any("Unverified fold-local decoder metadata" in w for w in warnings)


def test_missing_metric_invalidates_beats_baseline_and_optional_comparator():
    d1 = paper.normalize(make_metrics(1), "Donor 1")
    d2 = paper.normalize(make_metrics(2), "Donor 2")
    d2["fold_local_meanshift_pearson"] = np.nan
    tables, _, _, _ = paper.aggregate_main({"frozen": {paper.FROZEN[0]: [d1, d2]}, "factorial": {}}, [], 20, 42, [])
    assert not any(r.get("contrast") == "Matched - FoldLocal_MeanShift" for r in tables[1])

    d1_nan = paper.normalize(make_metrics(1), "Donor 1")
    d1_nan.loc[0, "delta_natlog_pearson"] = np.nan
    tables2, _, _, _ = paper.aggregate_main({"frozen": {paper.FROZEN[0]: [d1_nan]}, "factorial": {}}, [], 20, 42, [])
    ms = next(r for r in tables2[1] if r.get("contrast") == "Matched - MeanShift" and r["metric"] == paper.METRICS[0])
    assert ms["status"] == "missing_metric_values"
    assert ms["beats_baseline_95ci"] is None


def test_strict_gate_and_factorial_provenance_reject_none_fields(tmp_path):
    from argparse import Namespace
    train_spec = importlib.util.spec_from_file_location("paper_train", SCRIPT.parent / "02_train_op3_decoder_and_qlora.py")
    train = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(train)
    gate = tmp_path / "gate.json"
    args = Namespace(frozen_gate_summary=gate, allow_negative_stage1_gate=True, test_donor="Donor 1")
    for payload, msg in [
        (dict(verdict="SIGNAL_CONFIRMED", mandatory_unseen_gate_eligible=True, n_uniform_perms=200, test_donor="Donor 1"), "gene_scope"),
        (dict(verdict="SIGNAL_CONFIRMED", mandatory_unseen_gate_eligible=True, gene_scope="full_genome", test_donor="Donor 1"), "n_uniform_perms"),
    ]:
        gate.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match=msg):
            train.check_frozen_stage1_gate(args)

    root = tmp_path / "results"
    bsha = make_bundle(tmp_path)
    for donor in range(1, 4):
        for method in paper.FROZEN:
            save_run(root / f"donor{donor}_unseen_pinned" / ("causal_" + method), donor, bundle_sha=bsha)
        for method, effect in zip(paper.FACTORIAL, [0, .02, .03, .11]):
            save_run(root / f"donor{donor}_qlora_factorial" / ("causal_" + method), donor, effect, bundle_sha=bsha)
    po = root / "donor1_qlora_factorial" / "parity_4bit_adapter_off.json"
    po.write_text(json.dumps({**json.loads(po.read_text()), "revision": None}))
    groups, sources, _ = paper.discover(root)
    f_issues = paper.certification_issues(groups, sources, "factorial", paper.FACTORIAL, {"Donor 1", "Donor 2", "Donor 3"}, {}, bundle_sha=bsha)
    assert any("parity_4bit_adapter_off revision mismatch" in i for i in f_issues)

    # Restore parity and test missing canonical_ids in evaluate_qlora_rescue
    po.write_text(json.dumps({**json.loads(po.read_text()), "revision": paper.PINNED_REVISION}))
    _, sources, _ = paper.discover(root)
    rescue = paper.evaluate_qlora_rescue(groups, sources, 20, 42, [f"D{k:02}" for k in range(28)], None, canonical_ids={}, bundle_sha=bsha)
    assert rescue["donor1"]["status"] == "UNAVAILABLE"
    assert any("Missing canonical unseen stratum IDs" in i for i in rescue["donor1"]["certification_issues"])


def test_provenance_audit_verifies_local_adapter_and_npz_hashes(tmp_path):
    from src.cellgemma_client import sha256_directory
    root = tmp_path / "results"
    bsha = make_bundle(tmp_path)
    for donor in range(1, 4):
        for method in paper.FROZEN:
            save_run(root / f"donor{donor}_unseen_pinned" / ("causal_" + method), donor, bundle_sha=bsha)
        fdir = root / f"donor{donor}_qlora_factorial"
        adir = fdir / "adapter" / "adapter"
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "adapter_model.safetensors").write_bytes(f"weights_d{donor}".encode())
        dir_sha = sha256_directory(adir)
        for method, effect in zip(paper.FACTORIAL, [0, .02, .03, .11]):
            mdir = fdir / ("causal_" + method)
            save_run(mdir, donor, effect, bundle_sha=bsha)
            edir = fdir / method
            edir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(edir / "predictions.npz", pred_expr=np.ones((2, 3), np.float32))
            rp_src = mdir / "run_summary.json"
            payload = json.loads(rp_src.read_text())
            if "qlora_" in method:
                payload["lora_adapter_sha256"] = dir_sha
            (edir / "run_summary.json").write_text(json.dumps(payload))
    _, sources, _ = paper.discover(root)
    ok = paper.provenance_audit(root, sources, bundle_dir=tmp_path / "data" / "op3_raw_pc_pseudobulk")
    assert ok["all_factorial_local_binaries_present"] is True
    assert ok["all_factorial_local_hashes_verified"] is True
    assert ok["factorial_provenance_scope"] == "metadata_stage1_and_local_binary_hashes_verified"

    (root / "donor2_qlora_factorial" / "adapter" / "adapter" / "adapter_model.safetensors").write_bytes(b"tampered")
    bad = paper.provenance_audit(root, sources, bundle_dir=tmp_path / "data" / "op3_raw_pc_pseudobulk")
    assert bad["all_factorial_local_binaries_present"] is True
    assert bad["all_factorial_local_hashes_verified"] is False
    assert bad["factorial_provenance_scope"] == "metadata_and_stage1_hashes_verified"
