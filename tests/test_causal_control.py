"""Scientific invariants for matched text controls and canonical-scale baselines."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('causal_control', ROOT/'scripts/05_causal_control_and_baselines.py')
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_fold_masks_exclude_test_donor_and_unseen_labels():
    meta = pd.DataFrame(dict(donor_id=['Donor 1', 'Donor 2', 'Donor 2', 'Donor 3'],
                             is_seen_drug=['False', 'True', 'False', 'True']))
    train, test = cc.split_masks(meta, 'Donor 1', 'unseen_drugs')
    assert train.tolist() == [False, True, False, True]
    assert test.tolist() == [True, False, False, False]
    meta.loc[0, 'is_seen_drug'] = 'unknown'
    with pytest.raises(ValueError, match='Invalid'):
        cc.seen_mask(meta)


def test_reassignment_is_bijective_different_drug_and_same_stratum_context():
    meta = pd.DataFrame([dict(donor_id=d, cell_type=c, ctrl_idx=ctrl, sm_name=drug, dose_uM=dose)
                         for d in ['Donor 1', 'Donor 2'] for c in ['B', 'T'] for ctrl in [0, 1]
                         for drug, dose in [('A', 1), ('B', 1), ('C', 10), ('D', 10)]])
    texts = ['+A'] * len(meta)
    assignments = cc.reassign_texts(meta, texts, 20, 13)
    assert np.array_equal(assignments, cc.reassign_texts(meta, texts, 20, 13))
    for mapping in assignments:
        assert sorted(mapping) == list(range(len(meta)))
        assert (meta.sm_name.to_numpy() != meta.sm_name.to_numpy()[mapping]).all()
        for key in ['donor_id', 'cell_type', 'ctrl_idx', 'dose_uM']:
            assert np.array_equal(meta[key].to_numpy(), meta[key].to_numpy()[mapping])
    diag = cc.reassignment_diagnostics(meta, assignments)
    assert diag['exact_control_matched_fraction'] == 1.0
    assert diag['mean_abs_dose_diff'] == 0
    assert diag['n_unique_permutations'] >= 1
    assert diag['min_distinct_source_drugs_per_dest'] >= 1
    assert diag['mean_distinct_source_drugs_per_dest'] >= 1
    assert diag['conditional_on_approx_length_match'] is True
    bad = meta.iloc[:3].copy()
    bad['sm_name'] = ['A', 'A', 'B']
    with pytest.raises(ValueError, match='bijection'):
        cc.reassign_texts(bad, texts[:3])


def test_intrinsic_metrics_use_residual_sign_and_rank_without_decoder():
    # Inject only parser; no decoder instance is involved.
    def parser(*args, **kwargs):
        return ['A', 'B'], ['C']
    genes = ['A', 'B', 'C', 'D']
    metrics = cc.intrinsic_metrics('unused', genes, np.array([4., -1., -3., 2.]),
                                   np.arange(4), parser)
    assert metrics['stage1_emitted_gene_frac'] == .75
    assert metrics['stage1_sign_accuracy'] == pytest.approx(2/3)
    assert metrics['stage1_top50_sign_accuracy'] == pytest.approx(2/3)
    assert metrics['stage1_true_top100_recall'] == .5
    assert metrics['stage1_emitted_rank_spearman'] == pytest.approx(1.)
    empty = cc.intrinsic_metrics('', genes, np.ones(4), np.arange(4), lambda *a, **k: ([], []))
    assert empty['stage1_emitted_gene_frac'] == 0
    assert empty['stage1_true_top100_recall'] == 0
    assert np.isnan(empty['stage1_sign_accuracy'])


def test_paired_bootstrap_weights_drugs_equally_and_preserves_pairing():
    # Five strata from A must have the same weight as the one stratum from B.
    a = pd.DataFrame(dict(sm_name=['A']*5+['B'], delta_natlog_pearson=[.9]*5+[.5],
                          ifng_true=[1]*5+[2], ifng_pred=[1]*5+[2],
                          ifna_true=[1]*5+[2], ifna_pred=[1]*5+[2]))
    b = a.copy()
    b['delta_natlog_pearson'] -= .2
    level = cc.summarize(a, 1000)
    paired = cc.paired_summary(a, b, 1000)
    assert level['delta_natlog_pearson'] == pytest.approx(.7)
    assert paired['delta_natlog_pearson'] == pytest.approx(.2)
    assert paired['delta_natlog_pearson_ci95_lo'] == pytest.approx(.2)
    assert paired['delta_natlog_pearson_ci95_hi'] == pytest.approx(.2)
    assert np.isnan(cc.correlation(np.zeros(4), np.ones(4)))


def test_seen_drug_empirical_reference_uses_cell_then_drug_fallback():
    train = pd.DataFrame(dict(sm_name=['A', 'A', 'B'], cell_type=['B', 'T', 'B'],
                              donor_id=['Donor 2', 'Donor 3', 'Donor 2']))
    test = pd.DataFrame(dict(sm_name=['A', 'A'], cell_type=['B', 'NK']))
    pred = cc.same_drug_mean(train, np.array([[1., 2.], [3., 4.], [99., 99.]]), test)
    np.testing.assert_array_equal(pred, [[1, 2], [2, 3]])


def test_nonlinear_null_pathways_average_correlations_not_predictions():
    a = pd.DataFrame(dict(sm_name=['A', 'B', 'C'], ifng_true=[1, 2, 3], ifng_pred=[1, 2, 3],
                          ifna_true=[1, 2, 3], ifna_pred=[1, 2, 3]))
    b = a.copy()
    b['ifng_pred'] = [3, 2, 1]
    b['ifna_pred'] = [3, 2, 1]
    result = cc.null_pathways([a, b], 30, 42)
    assert result['ifng_drug_spearman'] == pytest.approx(0)
    assert 0 < result['ifng_n_finite_boot'] <= 30
    # Correlating the averaged predictions instead would be undefined (constant).
    paired = cc.null_pathways([a, b], 30, 42, a)
    assert paired['ifng_drug_spearman'] == pytest.approx(1)
    assert 0 < paired['ifng_n_finite_boot'] <= 30


def synthetic_bundle(tmp_path):
    rng = np.random.default_rng(3)
    bundle_dir = tmp_path/'bundle'
    pred_dir = tmp_path/'pred'
    bundle_dir.mkdir()
    pred_dir.mkdir()
    genes = np.array(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'])
    rows = []
    for d in range(1, 4):
        for j, drug in enumerate(['seenA', 'seenB', 'novelA', 'novelB']):
            rows.append(dict(stratum_id=f'{d}-{drug}', donor_id=f'Donor {d}',
                             sm_name=drug, cell_type='B', dose_uM=1., ctrl_idx=d-1,
                             is_seen_drug=j < 2, SMILES=['CC', 'CN', 'CO', 'CCC'][j]))
    meta = pd.DataFrame(rows)
    counts = rng.integers(10, 100, size=(12, 8))
    ctrl_counts = rng.integers(10, 100, size=(3, 8))
    def norm(a):
        return np.log1p(a/a.sum(1, keepdims=True)*1543).astype(np.float32)
    bundle = dict(genes=genes, X_treat=norm(counts), X_treat_counts=counts,
                  X_ctrl_unique=norm(ctrl_counts), X_ctrl_counts=ctrl_counts,
                  ifng_genes=genes[:3], ifna_genes=genes[3:6])
    np.savez(bundle_dir/'op3_pseudobulk_bundle.npz', **bundle)
    meta.to_csv(bundle_dir/'op3_pseudobulk_meta.csv', index=False)
    train, test = cc.split_masks(meta, 'Donor 1', 'unseen_drugs')
    ctrl = bundle['X_ctrl_unique'][meta.ctrl_idx.to_numpy()]
    mean = (bundle['X_treat']-ctrl)[train].mean(0)
    (bundle_dir/'fold_mean_deltas.json').write_text(json.dumps({'Donor 1': dict(zip(genes.tolist(), map(float, mean)))}))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle_dir.iterdir() if p.is_file()}
    (bundle_dir/'bundle_checksums.json').write_text(json.dumps(digests))
    baseline = np.maximum(0, ctrl[test]+mean)
    saved = dict(genes=genes, stratum_ids=meta.loc[test, 'stratum_id'].to_numpy(str),
                 ctrl_expr=ctrl[test], true_expr=bundle['X_treat'][test], baseline_expr=baseline)
    np.savez(pred_dir/'predictions.npz', **saved)
    summary = dict(test_donor='Donor 1', split_role='test', mean_source='fold_local', decoder='tahoe',
                   bundle_sha256=hashlib.sha256((bundle_dir/'op3_pseudobulk_bundle.npz').read_bytes()).hexdigest())
    (pred_dir/'run_summary.json').write_text(json.dumps(summary))
    (pred_dir/'stage1_generations.jsonl').write_text('\n'.join(
        json.dumps(dict(stratum_id=sid, stage1_text=text)) for sid, text in zip(saved['stratum_ids'], ['+A -B', '+C -D'])))
    args = argparse.Namespace(bundle_dir=bundle_dir, pred_dir=pred_dir, out_dir=tmp_path/'out',
        test_donor='Donor 1', subset='unseen_drugs', gene_scope='full_genome', decoder='tahoe',
        custom_decoder_path=None, mean_source='fold_local', n_perms=2, n_boot=16, seed=42,
        model_id='google/cellgemma-e4b', revision=None, device='cpu')
    return args, bundle, meta, saved, summary, mean


def test_cache_rejects_baseline_and_provenance_drift(tmp_path):
    args, bundle, meta, saved, summary, mean = synthetic_bundle(tmp_path)
    assert len(cc.validate_cached(saved, summary, meta, bundle, mean, args)) == 2
    cache = args.pred_dir/'stage1_generations.jsonl'
    checked = dict(summary, stage1_generations_sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    assert len(cc.validate_cached(saved, checked, meta, bundle, mean, args)) == 2
    cache.write_bytes(cache.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='Stage-1 generations checksum mismatch'):
        cc.validate_cached(saved, checked, meta, bundle, mean, args)
    with pytest.raises(ValueError, match='mean-source'):
        cc.validate_cached(saved, dict(summary, mean_source='decoder_pretrained'), meta, bundle, mean, args)
    saved['baseline_expr'] = saved['baseline_expr']+.01
    with pytest.raises(ValueError, match='baseline_expr'):
        cc.validate_cached(saved, summary, meta, bundle, mean, args)


def test_reject_legacy_transformed_scale_before_baseline_fitting(tmp_path):
    args, bundle, *_ = synthetic_bundle(tmp_path)
    (args.bundle_dir/'bundle_checksums.json').unlink()
    args.allow_unverified_bundle = True
    bundle['X_treat'] = bundle['X_treat'] / 2
    np.savez(args.bundle_dir/'op3_pseudobulk_bundle.npz', **bundle)
    with pytest.raises(ValueError, match='target-depth 1543'):
        cc.run(args)


def test_end_to_end_frozen_reconstruction_outputs_and_partial_gate_rejection(tmp_path, monkeypatch):
    import torch
    from src import cellgemma_client as client
    args, bundle, meta, saved, summary, mean = synthetic_bundle(tmp_path)
    class Decoder(torch.nn.Module):
        def forward(self, feats, baseline):
            return (feats[:, 0]*2-1)*.2
    monkeypatch.setattr(client, 'load_pretrained_decoder', lambda *a, **k: (Decoder(), {}))
    calls = []
    original = client.reconstruct_from_text
    def checked(text, genes, ctrl, baseline, decoder, **kwargs):
        calls.append((ctrl.copy(), baseline.copy(), kwargs['parser_mode'], kwargs['clamp_nonneg']))
        return original(text, genes, ctrl, baseline, decoder, **kwargs)
    monkeypatch.setattr(client, 'reconstruct_from_text', checked)
    output = cc.run(args)
    assert output['exact_control_matched_fraction'] == 1.0
    assert output['conditional_on_approx_length_match'] is True
    assert output['n_unique_permutations'] == 1
    assert len(output['conditions']) == 9
    assert output['mandatory_unseen_gate_eligible'] is False
    for name in ['causal_control_summary.csv', 'causal_control_summary.json', 'clean_baselines_summary.csv']:
        assert (args.out_dir/name).exists()
    assert any(mode == 'hf_reference' and not clamp for _, _, mode, clamp in calls)
    assert any(mode == 'hf_reference' and clamp for _, _, mode, clamp in calls)
    assert output['n_dest_with_1_distinct_source'] == 2
    assert output['frac_dest_with_1_distinct_source'] == 1.
    assert output['n_uniform_perms'] == 200
    assert output['uniform_seed_stability_abs_diff'] == 0.
    diag = output['uniform_reassignment_diagnostics']
    assert diag['exact_control_matched_fraction'] == diag['different_drug_fraction'] == 1.
    assert diag['mean_abs_dose_diff'] == 0.
    assert diag['conditional_on_approx_length_match'] is False
    assert len(output['uniform_assignment_indices']) == 200
    assert 'verdict_uniform_sensitivity' in output
    paired = pd.read_csv(args.out_dir/'per_stratum_paired_metrics.csv')
    assert paired.columns.tolist() == [
        'stratum_id', 'donor_id', 'plate_name', 'sm_name', 'cell_type', 'ctrl_idx', 'is_seen_drug',
        'matched_pearson', 'matched_spearman', 'matched_rmse', 'reassigned_mean_pearson',
        'reassigned_mean_rmse', 'reassigned_uniform_mean_pearson', 'reassigned_uniform_mean_rmse',
        'meanshift_pearson', 'meanshift_rmse', 'fold_local_meanshift_pearson', 'fold_local_meanshift_rmse',
        'ridge_pearson', 'ridge_rmse', 'stage1_n_emitted',
        'stage1_sign_acc', 'stage1_reassigned_sign_acc', 'stage1_uniform_sign_acc',
        'matched_ifng_delta', 'true_ifng_delta', 'matched_ifna_delta', 'true_ifna_delta',
        'stage1_top100_signed_recall', 'stage1_emitted_fraction',
        'stage1_reassigned_sign_acc_n_finite_perms', 'stage1_uniform_sign_acc_n_finite_perms']
    rows = {r['condition']: r for r in output['conditions']}
    assert rows['Matched_hf_reference']['clamp_nonneg'] is True
    assert rows['Matched_hf_reference_noclamp']['clamp_nonneg'] is False
    assert rows['Matched_hf_reference']['parser_mode'] == 'hf_reference'
    assert 'Matched_minus_Reassigned_uniform' in rows
    assert output['test_donor'] == args.test_donor
    assert output['bundle_sha256'] == summary['bundle_sha256']
    for ctrl, baseline, _, _ in calls:
        assert any(np.array_equal(ctrl, c) and np.array_equal(baseline, b)
                   for c, b in zip(saved['ctrl_expr'], saved['baseline_expr']))
    assert {r['condition'] for r in output['baselines']} == {'Identity', 'FoldLocal_MeanShift', 'GroupedCV_Ridge'}
    # The requested subset must be complete, even if the saved NPZ is complete.
    path = args.pred_dir/'stage1_generations.jsonl'
    path.write_text(path.read_text().splitlines()[0])
    with pytest.raises(ValueError, match='Incomplete requested subset'):
        cc.run(args)


def test_strict_paired_meanshift_uses_shipped_empty_text_baseline(tmp_path, monkeypatch):
    import torch
    from src import cellgemma_client as client
    args, bundle, meta, saved, summary, fold_mean = synthetic_bundle(tmp_path)
    shipped = np.arange(len(bundle['genes'])) * .11
    args.mean_source = summary['mean_source'] = 'decoder_pretrained'
    saved['baseline_expr'] = np.maximum(0, saved['ctrl_expr'] + shipped)
    np.savez(args.pred_dir/'predictions.npz', **saved)
    (args.pred_dir/'run_summary.json').write_text(json.dumps(summary))
    monkeypatch.setattr(client, 'load_pretrained_decoder', lambda *a, **kw: (
        torch.nn.Identity(), dict(zip(bundle['genes'], shipped)),
    ))
    stats = {'n_up_parsed': 0, 'n_down_parsed': 0, 'n_unknown_tokens': 0, 'n_conflict_tokens': 0,
             'frac_non_zero_residuals': 0.}
    monkeypatch.setattr(client, 'reconstruct_from_text', lambda text, genes, ctrl, baseline, decoder, **kw: (
        baseline, np.zeros_like(ctrl), stats,
    ))
    output = cc.run(args)
    paired = pd.read_csv(args.out_dir/'per_stratum_paired_metrics.csv')
    truth = saved['true_expr'] - saved['ctrl_expr']
    ship_delta = saved['baseline_expr'] - saved['ctrl_expr']
    fold_delta = np.maximum(0, saved['ctrl_expr'] + fold_mean) - saved['ctrl_expr']
    for prefix, delta in [('meanshift', ship_delta), ('fold_local_meanshift', fold_delta)]:
        np.testing.assert_allclose(paired[prefix+'_rmse'], np.sqrt(((truth - delta)**2).mean(1)), rtol=1e-6)
        np.testing.assert_allclose(paired[prefix+'_pearson'], [cc.correlation(a, b) for a, b in zip(delta, truth)], rtol=1e-6)
    assert not np.allclose(paired.meanshift_rmse, paired.fold_local_meanshift_rmse)
    assert next(row for row in output['conditions'] if row['condition'] == 'MeanShift')['delta_natlog_rmse'] == pytest.approx(paired.meanshift_rmse.mean())


def test_ridge_cv_fits_features_with_group_disjoint_splits(monkeypatch):
    train = pd.DataFrame(dict(sm_name=['A', 'A', 'B', 'B', 'C', 'C'],
                              SMILES=['CC', 'CC', 'CO', 'CO', 'CN', 'CN'], cell_type=['B', 'T']*3))
    recorded = []
    original = cc.TfidfVectorizer.fit_transform
    def record(self, raw_documents, *a, **k):
        recorded.append(set(raw_documents))
        return original(self, raw_documents, *a, **k)
    monkeypatch.setattr(cc.TfidfVectorizer, 'fit_transform', record)
    ctrl = np.ones((6, 4))
    delta = np.arange(24).reshape(6, 4)/100
    pred, alpha = cc.fit_ridge(train, delta, ctrl, train.iloc[:1], ctrl[:1])
    assert pred.shape == (1, 4) and np.isfinite(pred).all()
    assert alpha in [.1, 1, 10, 100]
    assert all(len(vocab) == 2 for vocab in recorded[:-1])
    assert recorded[-1] == {'CC', 'CO', 'CN'}


def test_uniform_is_seeded_unconditional_exact_dose_and_bijective():
    meta = pd.DataFrame([dict(donor_id='Donor 1', cell_type='T', ctrl_idx=ctrl,
                             dose_uM=dose, sm_name=drug)
                         for ctrl in [0, 1] for dose in [1., 10.] for drug in ['A', 'B', 'C', 'D']])
    mappings = cc.uniform_reassignments(meta)
    np.testing.assert_array_equal(mappings, cc.uniform_reassignments(meta))
    assert mappings.shape == (200, len(meta))
    assert not np.array_equal(mappings, cc.uniform_reassignments(meta, seed=1042))
    for m in mappings:
        assert sorted(m) == list(range(len(meta)))
        for key in ['donor_id', 'cell_type', 'ctrl_idx', 'dose_uM']:
            np.testing.assert_array_equal(meta[key], meta[key].to_numpy()[m])
        assert (meta.sm_name.to_numpy() != meta.sm_name.to_numpy()[m]).all()
    assert cc.reassignment_diagnostics(meta, mappings)['min_distinct_source_drugs_per_dest'] == 3
    with pytest.raises(ValueError, match='bijection'):
        cc.uniform_reassignments(meta.iloc[:1])


def test_empty_emission_nan_sign_accuracy_and_scope_eligibility(tmp_path, monkeypatch):
    import torch
    from src import cellgemma_client as client
    args, bundle, meta, saved, summary, mean = synthetic_bundle(tmp_path)
    # Missing bundle_checksums.json must fail closed unless allow_unverified_bundle=True
    (args.bundle_dir/'bundle_checksums.json').unlink()
    with pytest.raises(ValueError, match='Missing bundle checksum manifest'):
        cc.run(args)
    args.allow_unverified_bundle = True
    # Make 1 of 2 unseen strata emit nothing -> NaN sign_accuracy must propagate, not skipNa!
    (args.pred_dir/'stage1_generations.jsonl').write_text('\n'.join(
        json.dumps(dict(stratum_id=sid, stage1_text=text)) for sid, text in zip(saved['stratum_ids'], ['+A -B', ''])))
    class Decoder(torch.nn.Module):
        def forward(self, feats, baseline):
            return (feats[:, 0]*2-1)*.2
    monkeypatch.setattr(client, 'load_pretrained_decoder', lambda *a, **k: (Decoder(), {}))
    output = cc.run(args)
    by_cond = {r['condition']: r for r in output['conditions']}
    assert np.isnan(by_cond['Matched_first_wins']['stage1_sign_accuracy'])
    assert by_cond['Matched_first_wins']['n_finite_strata_sign_acc'] == 1
    assert by_cond['Matched_first_wins']['n_finite_drugs_sign_acc'] == 1
    assert by_cond['Matched_first_wins']['stage1_sign_accuracy_conditional_on_emission'] is not None
    assert np.isnan(by_cond['Reassigned_first_wins']['stage1_sign_accuracy'])
    saved_json = json.loads((args.out_dir/'causal_control_summary.json').read_text())
    saved_by_cond = {r['condition']: r for r in saved_json['conditions']}
    assert saved_by_cond['Matched_first_wins']['stage1_sign_accuracy'] is None
    assert saved_by_cond['Reassigned_first_wins']['stage1_sign_accuracy'] is None
    assert by_cond['Matched_first_wins']['ifng_n_finite_boot'] == 0
    assert output['verdict'] == 'NO_DRUG_SPECIFIC_STAGE1_SIGNAL'
    assert output['mandatory_unseen_gate_eligible'] is False
    paired = pd.read_csv(args.out_dir/'per_stratum_paired_metrics.csv')
    assert paired['stage1_reassigned_sign_acc_n_finite_perms'].tolist() == [0, 2]

    # Direct check: 1 defined + 19 empty permutations must keep Reassigned stage1_sign_accuracy NaN
    p1 = pd.DataFrame({'sm_name': ['D1'], 'delta_natlog_pearson': [0.5], 'stage1_sign_accuracy': [1.0]})
    p2 = pd.DataFrame({'sm_name': ['D1'], 'delta_natlog_pearson': [0.5], 'stage1_sign_accuracy': [np.nan]})
    avg = pd.concat([p1, p2], keys=[0, 1]).groupby(level=1)['stage1_sign_accuracy'].agg(cc._mean_strict_na)
    assert np.isnan(avg.iloc[0])
