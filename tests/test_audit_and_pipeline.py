"""Small CPU fixtures exercise statistics and isolation without downloading models."""
import importlib.util
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load('scripts/03_audit_vs_baselines.py')
tahoe = load('scripts/04_run_tahoex1_control.py')
preflight = load('remote/preflight.py')


@pytest.fixture
def fixture(tmp_path):
    rng = np.random.default_rng(4)
    records = []
    for donor in ['Donor 1', 'Donor 2', 'Donor 3']:
        for drug in range(4):
            for rep in range(2 if drug == 0 else 1):
                records.append(dict(stratum_id=f'{donor}|{drug}|{rep}', donor_id=donor,
                                    sm_name=f'drug{drug}', cell_type='T cells', ctrl_idx=0,
                                    is_seen_drug=drug != 3, SMILES=['CCO','CCC','CCN','CO'][drug]))
    meta = pd.DataFrame(records)
    genes = np.array(['A','B','C','D','E','F'])
    ctrl = np.ones((1, 6), np.float32)
    treat = rng.uniform(.1, 3, (len(meta), 6)).astype(np.float32)
    bundle = dict(genes=genes, X_ctrl_unique=ctrl, X_treat=treat, ifng_genes=genes[:3], ifna_genes=genes[2:5], panel_idx_donor1=np.array([0,1,2,3]))
    bd = tmp_path/'bundle'; bd.mkdir()
    np.savez(bd/'op3_pseudobulk_bundle.npz', **bundle)
    meta.to_csv(bd/'op3_pseudobulk_meta.csv', index=False)
    test = np.flatnonzero(meta.donor_id == 'Donor 1')
    true = treat[test]-1
    pred = .6*true + np.array([.1,0,0,0,0,0])
    n = len(test)
    arrays = dict(stratum_ids=meta.stratum_id.iloc[test].to_numpy(str), genes=genes,
                  ctrl_expr=np.ones_like(true), true_expr=treat[test], baseline_expr=np.ones_like(true),
                  pred_expr=(pred+1).astype(np.float32), pred_lfc=pred.astype(np.float32), true_lfc=true,
                  n_up_parsed=np.arange(n, dtype=np.int32), n_down_parsed=np.ones(n, np.int32),
                  frac_non_zero_residuals=np.arange(n, dtype=np.float32)/n)
    pdirectory = tmp_path/'pred'; pdirectory.mkdir()
    np.savez(pdirectory/'predictions.npz', **arrays)
    summary = dict(test_donor='Donor 1', split_role='test', decoder='tahoe', mean_up_parsed=999)
    (pdirectory/'run_summary.json').write_text(json.dumps(summary))
    return SimpleNamespace(meta=meta, bundle=bundle, arrays=arrays, bd=bd, pred=pdirectory, tmp=tmp_path)


def test_equal_drug_and_clustered_paired_ci():
    df = pd.DataFrame(dict(sm_name=['a']*10+['b'], lift=[1.]*10+[-1.]))
    ci = audit._drug_bootstrap_ci(df, 'lift', n_boot=1000)
    assert ci['mean'] == 0 and ci['n_drugs'] == 2
    assert ci['ci95_lo'] == -1 and ci['ci95_hi'] == 1
    assert ci == audit._drug_bootstrap_ci(df, 'lift', n_boot=1000)


def test_pathway_drug_means_correlations_and_strict_tails():
    t = np.arange(11.)
    drugs = pd.DataFrame({f'{name}_mean_{kind}': vals for name in ['ifng','ifna'] for kind,vals in [('true', t), ('pred', 2*t-1)]})
    result = audit.pathway_stats(drugs)
    for name in ['ifng', 'ifna']:
        assert result[name+'_pathway_pearson'] == pytest.approx(1)
        assert result[name+'_pathway_spearman'] == pytest.approx(1)
        assert result[name+'_upper_threshold'] == 9
        assert result[name+'_lower_threshold'] == 1
        assert result[name+'_upper_n_drugs'] == 1
        assert result[name+'_upper_signed_error'] == 9
        assert result[name+'_lower_signed_error'] == -1


def test_scopes_subset_sparsity_and_bootstrap(fixture):
    f = fixture
    details = dict(strata=[], drugs=[])
    rows = audit.evaluate_prediction_dir(f.pred, f.meta, bundle=f.bundle, n_boot=12, details=details)
    assert len(rows) == 6
    assert {r['gene_scope'] for r in rows} == {'full_genome', 'locked_panel_pseudobulk'}
    seen = next(r for r in rows if r['subset']=='seen_drugs' and r['gene_scope']=='full_genome')
    assert seen['mean_up_parsed'] == pytest.approx((.5+2+3)/3)
    unseen = next(r for r in rows if r['subset']=='unseen_drugs' and r['gene_scope']=='full_genome')
    assert unseen['mean_up_parsed'] == 4
    assert unseen['mean_frac_non_zero_residuals'] == pytest.approx(.8)
    strata = details['strata'][0]
    expected = strata.groupby('sm_name').delta_pearson.mean().mean()
    assert rows[0]['delta_pearson'] == pytest.approx(expected)
    for metric in ['delta_spearman', 'delta_rmse_id', 'delta_rmse_mean_shift', 'residual_lift_rmse',
                   'ifng_pathway_pearson', 'ifna_pathway_spearman', 'ifng_upper_signed_error', 'frac_var_contracted_across_strata']:
        assert metric in rows[0] and metric+'_ci95_lo' in rows[0]
    assert 'not single-cell' in seen['variance_note']


def test_nonlinear_bootstrap_recomputes(fixture, monkeypatch):
    original = audit.pathway_stats
    calls = []
    def wrapped(df):
        calls.append(tuple(df.index))
        return original(df)
    monkeypatch.setattr(audit, 'pathway_stats', wrapped)
    audit.evaluate_prediction_dir(fixture.pred, fixture.meta, bundle=fixture.bundle, n_boot=3)
    assert len(calls) == 6*4  # point plus 3 resamples, two scopes x three subsets
    assert any(len(set(c)) < len(c) for c in calls)


@pytest.mark.parametrize('error', ['missing', 'duplicate', 'genes', 'finite', 'role'])
def test_validation_errors(fixture, error):
    f = fixture; z = dict(f.arrays)
    summary = dict(test_donor='Donor 1', split_role='test')
    match = {'missing':'Missing', 'duplicate':'Duplicate', 'genes':'gene order', 'finite':'nonfinite', 'role':'split_role'}[error]
    if error == 'missing': z = {k: v[:-1] if k != 'genes' else v for k,v in z.items()}
    if error == 'duplicate': z['stratum_ids'] = np.repeat(z['stratum_ids'][0], len(z['stratum_ids']))
    if error == 'genes': z['genes'] = z['genes'][::-1]
    if error == 'finite': z['pred_lfc'] = z['pred_lfc'].copy(); z['pred_lfc'][0,0] = np.nan
    if error == 'role': summary['split_role'] = 'train'
    with pytest.raises(ValueError, match=match): audit.validate_predictions(z, summary, f.meta, f.bundle['genes'])
    if error == 'missing':
        with pytest.warns(UserWarning, match='Partial'): audit.validate_predictions(z, summary, f.meta, f.bundle['genes'], True)


def test_old_bundle_panel_fallback(fixture):
    b = {k:v for k,v in fixture.bundle.items() if not k.startswith('panel_idx')}
    with pytest.warns(UserWarning, match='Older bundle'):
        rows = audit.evaluate_prediction_dir(fixture.pred, fixture.meta, bundle=b, n_boot=1)
    assert {r['gene_scope'] for r in rows} == {'full_genome'}


def test_locked_baseline_schemas(tmp_path):
    metrics = dict(delta_pearson=.1, delta_rmse=.2, delta_rmse_id=.3, bio_q90_error=-.4, E_XY=1.)
    for name, data in [('wp2', {'donor_results':{'Donor 1|unseen_drugs|Ridge|42':metrics}}),
                       ('wp4_chemcpa', {'op3_all3donors':{'donors':{'Donor 1':{'unseen_drugs':{'chemCPA_mean':metrics}}}}})]:
        path = tmp_path/(name+'.json'); path.write_text(json.dumps(data))
        row = audit.extract_baseline_rows(path).iloc[0]
        assert row.test_donor == 'Donor 1' and row.estimand_note == 'single_cell_2draw_panel'
        for k,v in metrics.items(): assert row[k] == v


def test_smiles_features_training_only():
    a,b,method = tahoe.smiles_features(['CCO','CCC'], ['ZZZ'], True)
    assert a.shape[0] == 2 and b.shape[0] == 1
    assert not b.any() and method.endswith('train_fit')
    assert np.array_equal(a, tahoe.smiles_features(['CCO','CCC'], ['ZZZ'], True)[0])


def test_grouped_cv_selection():
    x = np.arange(12, dtype=np.float32).reshape(6,2)
    groups = np.array(['a','a','b','b','c','c'])
    pred, diag = tahoe.grouped_ridge(x, ['CCO']*6, x*.5, groups, x[:1], ['CCO'], force_tfidf=True)
    assert pred.shape == (1,2)
    assert diag['ridge_alpha'] == float(min(diag['cv_mse'], key=diag['cv_mse'].get))
    for fold in diag['cv_groups']: assert not set(fold['train']) & set(fold['validation'])


def test_full_cpu_artifacts_and_no_test_or_unseen_leakage(fixture):
    f = fixture
    args = SimpleNamespace(bundle_dir=f.bd, out_dir=f.tmp/'out', test_donor='Donor 1',
                           mode='dry_run_features', precomputed_ctrl_emb=None, force_tfidf=True,
                           allow_unverified_bundle=True)
    train, test = tahoe.fold_indices(f.meta, args.test_donor)
    assert not (f.meta.iloc[train].donor_id == 'Donor 1').any()
    assert f.meta.iloc[train].is_seen_drug.all()
    summary = tahoe.run(args)
    first = dict(np.load(args.out_dir/'predictions.npz', allow_pickle=False))
    audit.validate_predictions(first, summary, f.meta, f.bundle['genes'])
    for k in ['ctrl_expr','true_expr','baseline_expr','pred_expr','pred_lfc','true_lfc','frac_non_zero_residuals']:
        assert first[k].dtype == np.float32
    for k in ['n_up_parsed','n_down_parsed']: assert first[k].dtype == np.int32
    for k in ['test_donor','split_role','model_family','decoder','mean_source','lora_adapter','n_strata',
              'avg_sec_per_stratum','mean_up_parsed','mean_down_parsed','mean_frac_non_zero_residuals','bundle_sha256','peak_vram_gb']:
        assert k in summary
    assert summary['embedding_input'] == 'pseudobulk_ctrl'
    assert summary['smiles_featurizer'] == summary['drug_features'] == 'smiles_char_ngram_tfidf_train_fit'
    altered = dict(f.bundle); altered['X_treat'] = f.bundle['X_treat'].copy()
    excluded = np.setdiff1d(np.arange(len(f.meta)), train)
    altered['X_treat'][excluded] += 1000
    np.savez(f.bd/'op3_pseudobulk_bundle.npz', **altered)
    args.out_dir = f.tmp/'second'
    tahoe.run(args)
    second = np.load(args.out_dir/'predictions.npz')
    np.testing.assert_array_equal(first['pred_expr'], second['pred_expr'])
    # Precomputed controls exercise the same contract without importing Tahoe.
    emb_path = f.tmp/'emb.npz'
    current = dict(np.load(f.bd/'op3_pseudobulk_bundle.npz', allow_pickle=False))
    provenance = tahoe.ctrl_cache_provenance(current, f.bd/'op3_pseudobulk_bundle.npz')
    tahoe.save_ctrl_cache(emb_path, np.ones((1,3), np.float32), provenance, {'collator_cfg': {'normalize': True}})
    args.precomputed_ctrl_emb = emb_path; args.out_dir = f.tmp/'precomputed'
    assert 'precomputed' in tahoe.run(args)['model_family']


def test_checksums_pass_and_tamper(tmp_path):
    names = ['op3_pseudobulk_bundle.npz','op3_pseudobulk_meta.csv','fold_mean_deltas.json','normalization_audit.json','panel_genes.json']
    digests = {}
    for name in names:
        (tmp_path/name).write_bytes(b'fixture'); digests[name] = hashlib.sha256(b'fixture').hexdigest()
    (tmp_path/'bundle_checksums.json').write_text(json.dumps(digests))
    assert preflight.verify_bundle_checksums(tmp_path) == digests
    (tmp_path/names[0]).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA-256 mismatch'): preflight.verify_bundle_checksums(tmp_path)


def test_audit_exports(fixture, monkeypatch):
    f = fixture
    out = f.tmp/'audit'
    monkeypatch.setattr('sys.argv', ['audit', '--bundle-dir', str(f.bd), '--pred-dirs', str(f.pred),
                                     '--out-dir', str(out), '--n-boot', '2'])
    audit.main()
    for name in ['audit_summary.csv', 'audit_summary.json', 'per_stratum_metrics.csv', 'per_drug_metrics.csv']:
        assert (out/name).is_file()
    rows = json.loads((out/'audit_summary.json').read_text())
    assert len(rows) == 6 and 'NaN' not in (out/'audit_summary.json').read_text()


@pytest.mark.parametrize('shape', [(8, 30), (30, 8)])
@pytest.mark.parametrize('alpha', [.1, 10., 100.])
def test_dual_ridge_matches_sklearn(shape, alpha):
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(23)
    x = rng.normal(size=shape)+3
    y = rng.normal(size=(shape[0], 17))+5
    v = rng.normal(size=(4, shape[1]))
    expected = Ridge(alpha=alpha, solver='cholesky').fit(x, y).predict(v)
    np.testing.assert_allclose(tahoe._dual_ridge_predict(x, y, v, alpha), expected, atol=1e-10)


def test_count_input_validation():
    bundle = {'X_ctrl_unique': np.ones((2, 3))}
    with pytest.raises(ValueError, match='X_ctrl_counts required'):
        tahoe.embedding_input(bundle)
    assert tahoe.embedding_input(bundle, True)[1] == 'legacy_log1p_explicit_opt_in'
    for bad in [np.full((2, 3), .5), np.full((2, 3), -1),
                np.full((2, 3), np.nan), np.full((2, 3), np.inf), np.ones((1, 3))]:
        bundle['X_ctrl_counts'] = bad
        with pytest.raises(ValueError, match='finite nonnegative integer-like'):
            tahoe.embedding_input(bundle)
    bundle['X_ctrl_counts'] = np.full((2, 3), 1000000.1)
    with pytest.raises(ValueError):
        tahoe.embedding_input(bundle)
    bundle['X_ctrl_counts'] = np.arange(6).reshape(2, 3)
    assert tahoe.embedding_input(bundle)[0] is bundle['X_ctrl_counts']


def test_unseen_subset_and_real_embedding_cache(fixture, monkeypatch):
    f = fixture
    b = dict(f.bundle, X_ctrl_counts=np.full((1, 6), 9, dtype=int))
    bp = f.bd/'op3_pseudobulk_bundle.npz'
    np.savez(bp, **b)
    calls = []
    def embed(ctrl, genes, path, batch):
        calls.append(ctrl.copy())
        return np.ones((1, 3)), dict(collator_cfg={'normalize_total': 10000}, model_cfg={'norm': 'test'},
                                    symbol_to_ensembl={'A': 'ENSG1'})
    monkeypatch.setattr(tahoe, 'tahoe_embeddings', embed)
    args = SimpleNamespace(bundle_dir=f.bd, out_dir=f.tmp/'real', test_donor='Donor 1',
        mode='tahoex1', precomputed_ctrl_emb=None, save_ctrl_emb=f.tmp/'ctrl.npz',
        force_tfidf=True, gene_map_json=None, batch_size=8, drug_subset='unseen',
        allow_unverified_bundle=True)
    first = tahoe.run(args)
    np.testing.assert_array_equal(calls[0], b['X_ctrl_counts'])
    assert first['n_strata'] == 1 and first['drug_subset'] == 'unseen'
    assert first['embedding_input_scale'] == 'X_ctrl_counts'
    assert first['collator_cfg']['normalize_total'] == 10000
    assert first['gene_mapping_coverage']['symbol_to_ensembl'] == {'A': 'ENSG1'}
    pred = dict(np.load(args.out_dir/'predictions.npz'))
    train, test = tahoe.fold_indices(f.meta, 'Donor 1', 'unseen')
    assert (~f.meta.iloc[test].is_seen_drug).all()
    np.testing.assert_array_equal(pred['ctrl_expr'], b['X_ctrl_unique'])
    args.precomputed_ctrl_emb = args.save_ctrl_emb
    args.save_ctrl_emb = None
    args.out_dir = f.tmp/'reuse'
    args.test_donor = 'Donor 2'
    second = tahoe.run(args)
    assert len(calls) == 1
    assert second['control_embedding_provenance'] == first['control_embedding_provenance']
    assert second['collator_cfg'] == first['collator_cfg']
    bad = dict(second['control_embedding_provenance'], control_row_order_sha256='wrong')
    with pytest.raises(ValueError, match='provenance mismatch'):
        tahoe.load_ctrl_cache(args.precomputed_ctrl_emb, bad)
    b['X_ctrl_counts'][0, 0] += 1
    np.savez(bp, **b)
    with pytest.raises(ValueError, match='provenance mismatch'):
        tahoe.run(args)
    legacy = f.tmp/'legacy.npy'
    np.save(legacy, np.ones((1, 3)))
    with pytest.raises(ValueError, match='lacks.*provenance'):
        tahoe.load_ctrl_cache(legacy, second['control_embedding_provenance'])
    args.precomputed_ctrl_emb = None
    args.feature_mode = 'expr_pca_or_raw'
    args.out_dir = f.tmp/'expression'
    assert tahoe.run(args)['model_family'] == 'raw_ctrl_expression_Ridge'
    assert len(calls) == 1


@pytest.mark.parametrize('forced,flash_available', [('auto', False), ('torch', True)])
def test_torch_attention_override_before_constructor(monkeypatch, forced, flash_available):
    observed = []
    class Composer:
        def __init__(self, model_config, collator_config):
            observed.append(dict(model_config['attn_config']))
        @classmethod
        def from_hf(cls, **kwargs):
            # Reproduce upstream's triton->flash rewrite before cls construction.
            cfg = {'attn_config': {'attn_impl': 'flash', 'use_attn_mask': False}}
            model = cls(model_config=cfg, collator_config={})
            return model, {}, cfg, {}
    monkeypatch.setattr(tahoe, 'flash_attention_available', lambda: flash_available)
    model, vocab, cfg, collator = tahoe.load_tahoe_model(Composer, forced)
    assert observed == [{'attn_impl': 'torch', 'use_attn_mask': True}]
    assert cfg['attn_config']['attn_impl'] == 'torch'


def test_extended_cache_provenance_and_mismatches(fixture):
    f = fixture
    mapping = f.tmp/'map.json'
    mapping.write_text('{"A": "ENSG1"}')
    provenance = tahoe.ctrl_cache_provenance(f.bundle, f.bd/'op3_pseudobulk_bundle.npz',
                                            checkpoint='a'*64, map_path=mapping)
    assert provenance['ctrl_ids'] == ['ctrl_idx:0']
    assert provenance['tahoex1_checkpoint_sha256'] == 'a'*64
    assert provenance['gene_map_sha256'] == hashlib.sha256(mapping.read_bytes()).hexdigest()
    path = f.tmp/'cache.npz'
    coverage = dict(vocab_coverage={'fraction_mapped_vocab': .5},
                    collator_cfg={'normalize': True}, model_cfg={'attn_impl_used': 'torch'})
    tahoe.save_ctrl_cache(path, np.ones((1, 2)), provenance, coverage)
    assert tahoe.load_ctrl_cache(path, provenance)[1] == coverage
    for key in ['ctrl_ids', 'tahoex1_checkpoint_sha256', 'gene_map_sha256',
                'vocab_coverage', 'collator_cfg', 'model_cfg']:
        bad = dict(provenance, **{key: 'tampered'})
        with pytest.raises(ValueError, match='provenance mismatch'):
            tahoe.load_ctrl_cache(path, bad)
    assert {'.venv', '.venv_tahoex1', 'current'} <= tahoe.rdkit_environment_report().keys()


def test_control_ids_follow_embedding_rows_not_metadata_order(fixture):
    f = fixture
    meta = f.meta.copy()
    # One exact context per control row, with treatment rows in arbitrary order.
    meta['donor_id'] = 'Donor 1'
    meta['plate_name'] = 'plateA'
    meta.to_csv(f.bd/'op3_pseudobulk_meta.csv', index=False)
    first = tahoe.ctrl_cache_provenance(f.bundle, f.bd/'op3_pseudobulk_bundle.npz')
    assert first['ctrl_ids'] == [['Donor 1', 'plateA', 'T cells', 0]]
    meta.iloc[::-1].to_csv(f.bd/'op3_pseudobulk_meta.csv', index=False)
    assert first == tahoe.ctrl_cache_provenance(f.bundle, f.bd/'op3_pseudobulk_bundle.npz')
    meta['plate_name'] = 'plateB'
    meta.to_csv(f.bd/'op3_pseudobulk_meta.csv', index=False)
    second = tahoe.ctrl_cache_provenance(f.bundle, f.bd/'op3_pseudobulk_bundle.npz')
    assert first['control_row_order_sha256'] != second['control_row_order_sha256']


def _setup_dummy_qlora_env(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import types
    import torch

    spec = importlib.util.spec_from_file_location('s02', Path(__file__).resolve().parent.parent / 'scripts' / '02_train_op3_decoder_and_qlora.py')
    s02 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s02)

    bdir = tmp_path / 'bundle'
    bdir.mkdir()
    genes = np.asarray(['G0', 'G1', 'G2', 'G3'])
    X_ctrl = np.ones((1, 4), dtype=np.float32)
    X_treat = np.array([[1.4, 0.7, 1.2, 0.9] for _ in range(6)], dtype=np.float32)
    np.savez(bdir / 'op3_pseudobulk_bundle.npz', X_ctrl_unique=X_ctrl, X_treat=X_treat, genes=genes)
    rows = [
        dict(stratum_id=f'Donor 2|p|{i}|T', donor_id='Donor 2', plate_name='p', sm_name=f'Drug{i}',
             cell_type='T', SMILES='CCO', dose_uM=1.0, ctrl_idx=0, is_seen_drug=True)
        for i in range(5)
    ] + [
        dict(stratum_id='Donor 1|p|test|T', donor_id='Donor 1', plate_name='p', sm_name='TestDrug',
             cell_type='T', SMILES='CCN', dose_uM=1.0, ctrl_idx=0, is_seen_drug=False)
    ]
    pd.DataFrame(rows).to_csv(bdir / 'op3_pseudobulk_meta.csv', index=False)
    (bdir / 'fold_mean_deltas.json').write_text(json.dumps({'Donor 1': {g: 0.0 for g in genes}}))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bdir.iterdir() if p.is_file()}
    (bdir / 'bundle_checksums.json').write_text(json.dumps(digests))

    vocab = {'<pad>': 0, '<eos>': 1, '<turn|>': 2}

    class DummyTokenizer:
        pad_token_id = 0
        eos_token = '<eos>'

        def __call__(self, text, add_special_tokens=False):
            ids = [vocab.setdefault(tok, len(vocab) + 1) for tok in str(text).replace('<turn|>', ' <turn|> ').split()]
            return {'input_ids': ids[:16] if len(ids) > 16 else ids}

    class DummyLoraLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(64, 8)
            self.drop = torch.nn.Dropout(0.1)
            self.head = torch.nn.Linear(8, 64, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
            h = self.drop(self.emb(input_ids))
            if logits_to_keep is not None:
                h = h[:, -int(logits_to_keep):, :]
            return types.SimpleNamespace(logits=self.head(h))

        def print_trainable_parameters(self):
            pass

        def save_pretrained(self, out_dir: str):
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), p / 'adapter_model.pt')
            (p / 'adapter_config.json').write_text('{}')

    import peft
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **kw: DummyTokenizer())
    monkeypatch.setattr(s02, 'load_cellgemma_model', lambda *a, **kw: (DummyLoraLM(), DummyTokenizer()))
    monkeypatch.setattr(peft, 'prepare_model_for_kbit_training', lambda m, **kw: m)
    monkeypatch.setattr(peft, 'get_peft_model', lambda m, cfg: m)

    def fake_from_pretrained(m, adapter_dir, is_trainable=False):
        assert is_trainable is True
        m.load_state_dict(torch.load(Path(adapter_dir) / 'adapter_model.pt', weights_only=True))
        for p in m.parameters():
            p.requires_grad_(True)
        return m

    monkeypatch.setattr(peft.PeftModel, 'from_pretrained', fake_from_pretrained)

    def make_args(out_dir: Path, resume: bool, **overrides):
        cfg = dict(
            frozen_gate_summary=None, allow_missing_frozen_gate_for_tests=True, allow_negative_stage1_gate=False,
            allow_unverified_bundle=False, allow_cpu_for_tests=True, mode='qlora', bundle_dir=bdir,
            test_donor='Donor 1', out_dir=out_dir, model_id='google/cellgemma-e4b', revision='rev1',
            attn_implementation='sdpa', pretokenize_only=False, vram_smoke_test=False,
            checkpoint_every_steps=1, hf_push_every_steps=0, resume_from_checkpoint=resume,
            hf_checkpoint_repo=None, hf_checkpoint_prefix=None, epochs=2, batch_size=1, grad_accum=2,
            lr=1e-2, lora_r=16, min_abs_res=0.05, max_target_genes=16, max_seq_len=512, seed=42,
        )
        cfg.update(overrides)
        return types.SimpleNamespace(**cfg)

    return s02, make_args


def test_qlora_deterministic_epoch_orders_and_atomic_checkpoint_resume(tmp_path, monkeypatch):
    import torch

    s02, make_args = _setup_dummy_qlora_env(tmp_path, monkeypatch)
    orders_a = s02.build_deterministic_epoch_orders(20, 2, seed=42)
    orders_b = s02.build_deterministic_epoch_orders(20, 2, seed=42)
    assert orders_a == orders_b
    assert orders_a[0] != orders_a[1]
    assert sorted(orders_a[0]) == list(range(20))

    real_save = s02.save_qlora_checkpoint_atomic
    def run_campaign(tag: str, interrupt_at: int | None):
        out_dir = tmp_path / tag
        def wrapped_save(model, opt, sched, od, meta, trainer_state, **kw):
            res = real_save(model, opt, sched, od, meta, trainer_state, **kw)
            if interrupt_at is not None and meta['completed_steps'] == interrupt_at:
                raise RuntimeError('SIMULATED_PREEMPTION')
            return res
        monkeypatch.setattr(s02, 'save_qlora_checkpoint_atomic', wrapped_save)
        torch.manual_seed(99)
        if interrupt_at is None:
            s02.train_qlora_mode(make_args(out_dir, resume=False))
        else:
            with pytest.raises(RuntimeError, match='SIMULATED_PREEMPTION'):
                s02.train_qlora_mode(make_args(out_dir, resume=False))
            monkeypatch.setattr(s02, 'save_qlora_checkpoint_atomic', real_save)
            s02.train_qlora_mode(make_args(out_dir, resume=True))
        state = torch.load(out_dir / 'adapter' / 'adapter_model.pt', weights_only=True)
        metrics = json.loads((out_dir / 'qlora_train_metrics.json').read_text(encoding='utf-8'))
        return state, metrics

    full_state, full_metrics = run_campaign('full', None)
    assert full_metrics['loss_weighting'] == 'equal_microbatch_mean_token_ce'
    assert len(full_metrics['loss_curve']) == 2

    # Mid-epoch resume (step 1 of windows=[2, 2, 1]) + Epoch-boundary resume (step 3)
    mid_state, mid_metrics = run_campaign('mid', 1)
    ep_state, ep_metrics = run_campaign('epoch_end', 3)
    for k in full_state:
        assert torch.allclose(full_state[k], mid_state[k], atol=1e-6), f'Mid-epoch mismatch on {k}'
        assert torch.allclose(full_state[k], ep_state[k], atol=1e-6), f'Epoch-boundary mismatch on {k}'
    assert mid_metrics['loss_curve'] == pytest.approx(full_metrics['loss_curve'], abs=1e-6)
    assert ep_metrics['loss_curve'] == pytest.approx(full_metrics['loss_curve'], abs=1e-6)

    # Mid-swap crash auto-recovery from checkpoint_prev + recipe provenance guards
    ckpt_root = tmp_path / 'mid'
    latest = ckpt_root / 'checkpoint_latest'
    prev = ckpt_root / 'checkpoint_prev'
    latest.rename(prev)
    assert s02.recover_qlora_checkpoint_dir(ckpt_root) == latest and (latest / 'checkpoint_meta.json').is_file()

    bad_meta = json.loads((latest / 'checkpoint_meta.json').read_text(encoding='utf-8'))
    with pytest.raises(ValueError, match='provenance mismatch'):
        s02.validate_qlora_checkpoint_meta({**bad_meta, 'max_target_genes': 128}, bad_meta)
    legacy_meta = {k: v for k, v in bad_meta.items() if k not in ('min_abs_res', 'max_target_genes', 'max_seq_len', 'examples_sha256')}
    s02.validate_qlora_checkpoint_meta(legacy_meta, bad_meta)


def test_qlora_every_step_local_hf_cadence_and_emergency_flush(tmp_path, monkeypatch):
    import signal

    s02, make_args = _setup_dummy_qlora_env(tmp_path, monkeypatch)
    real_save = s02.save_qlora_checkpoint_atomic
    real_loss = s02.compute_supervised_causal_lm_loss

    local_saved_steps = []
    hf_pushed_steps = []

    def tracking_save(model, opt, sched, od, meta, trainer_state, **kw):
        local_saved_steps.append(int(meta['completed_steps']))
        return real_save(model, opt, sched, od, meta, trainer_state, **kw)

    def tracking_push(latest_dir, meta, hf_repo, hf_prefix):
        assert hf_repo == 'owner/repo'
        assert hf_prefix == 'results_raw_pc/d1/adapter'
        assert (latest_dir / 'checkpoint_meta.json').is_file()
        saved_meta = json.loads((latest_dir / 'checkpoint_meta.json').read_text(encoding='utf-8'))
        assert int(saved_meta['completed_steps']) == int(meta['completed_steps'])
        hf_pushed_steps.append(int(meta['completed_steps']))
        return True

    monkeypatch.setattr(s02, 'save_qlora_checkpoint_atomic', tracking_save)
    monkeypatch.setattr(s02, 'push_qlora_checkpoint_to_hf', tracking_push)

    s02.train_qlora_mode(make_args(
        tmp_path / 'cadence',
        resume=False,
        checkpoint_every_steps=1,
        hf_push_every_steps=2,
        hf_checkpoint_repo='owner/repo',
        hf_checkpoint_prefix='results_raw_pc/d1/adapter',
    ))
    assert local_saved_steps == [1, 2, 3, 4, 5]
    assert hf_pushed_steps == [2, 3, 5]

    # Case 2: GPU disappears on step 2 microbatch -> pure-CPU emergency flush pushes step 1 to HF
    crash_local_saves = []
    crash_pushed = []
    mb_calls = {'n': 0}

    def crash_save(model, opt, sched, od, meta, trainer_state, **kw):
        crash_local_saves.append(int(meta['completed_steps']))
        return real_save(model, opt, sched, od, meta, trainer_state, **kw)

    def crash_push(latest_dir, meta, hf_repo, hf_prefix):
        crash_pushed.append(int(meta['completed_steps']))
        return True

    def failing_loss(*args, **kwargs):
        mb_calls['n'] += 1
        if mb_calls['n'] == 3:
            raise RuntimeError('CUDA error: device lost')
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(s02, 'save_qlora_checkpoint_atomic', crash_save)
    monkeypatch.setattr(s02, 'push_qlora_checkpoint_to_hf', crash_push)
    monkeypatch.setattr(s02, 'compute_supervised_causal_lm_loss', failing_loss)

    with pytest.raises(RuntimeError, match='CUDA error: device lost'):
        s02.train_qlora_mode(make_args(
            tmp_path / 'gpu_crash',
            resume=False,
            checkpoint_every_steps=1,
            hf_push_every_steps=2,
            hf_checkpoint_repo='owner/repo',
            hf_checkpoint_prefix='results_raw_pc/d1/adapter',
        ))
    assert crash_local_saves == [1]
    assert crash_pushed == [1]

    # Case 3: SIGTERM arrives mid-step 2 -> graceful SystemExit + step 1 pushed to HF
    sig_pushed = []
    sig_calls = {'n': 0}

    def sig_push(latest_dir, meta, hf_repo, hf_prefix):
        sig_pushed.append(int(meta['completed_steps']))
        return True

    def signaled_loss(*args, **kwargs):
        sig_calls['n'] += 1
        res = real_loss(*args, **kwargs)
        if sig_calls['n'] == 3:
            signal.raise_signal(signal.SIGTERM)
        return res

    monkeypatch.setattr(s02, 'save_qlora_checkpoint_atomic', real_save)
    monkeypatch.setattr(s02, 'push_qlora_checkpoint_to_hf', sig_push)
    monkeypatch.setattr(s02, 'compute_supervised_causal_lm_loss', signaled_loss)

    with pytest.raises(SystemExit) as exc_info:
        s02.train_qlora_mode(make_args(
            tmp_path / 'sigterm',
            resume=False,
            checkpoint_every_steps=1,
            hf_push_every_steps=2,
            hf_checkpoint_repo='owner/repo',
            hf_checkpoint_prefix='results_raw_pc/d1/adapter',
        ))
    assert exc_info.value.code == 128 + int(signal.SIGTERM)
    assert sig_pushed == [1]


def test_constant_pearson_is_nan_and_script04_requires_manifest(fixture):
    assert np.isnan(audit._safe_pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    f = fixture
    args = SimpleNamespace(
        bundle_dir=f.bd, out_dir=f.tmp / 'strict_manifest', test_donor='Donor 1',
        mode='dry_run_features', precomputed_ctrl_emb=None, force_tfidf=True,
    )
    with pytest.raises(ValueError, match='Missing bundle checksum manifest'):
        tahoe.run(args)


