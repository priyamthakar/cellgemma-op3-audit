"""Tahoe-x1 (Apache-2.0) pseudobulk-control embeddings + fold-local grouped-CV Ridge.
Dry-run features are a CPU pipeline check and must not be reported as Tahoe embeddings.
Embedding API follows tahoebio/tahoe-x1 scripts/inference/predict_embeddings.py.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import subprocess
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import verify_bundle_checksums


def seen_mask(meta):
    return meta.is_seen_drug.astype(str).str.lower().isin(['true', '1']).to_numpy()


def fold_indices(meta, test_donor, drug_subset="all"):
    train = np.flatnonzero((meta.donor_id != test_donor).to_numpy() & seen_mask(meta))
    if drug_subset not in ('all', 'unseen', 'seen'):
        raise ValueError('Invalid drug subset')
    mask = (meta.donor_id == test_donor).to_numpy(copy=True)
    if drug_subset != 'all':
        mask = mask & (seen_mask(meta) if drug_subset == 'seen' else ~seen_mask(meta))
    test = np.flatnonzero(mask)
    if not len(train) or not len(test):
        raise ValueError('Empty train or test fold')
    return train, test


def smiles_features(train_smiles, other_smiles, force_tfidf=False):
    """Fit TF-IDF only on training SMILES; Morgan is a stateless transform."""
    if not force_tfidf:
        try:
            from rdkit import Chem, DataStructs
            from rdkit.Chem import rdFingerprintGenerator
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
            def transform(items):
                result = np.zeros((len(items), 1024), dtype=np.float32)
                for i, text in enumerate(items):
                    mol = Chem.MolFromSmiles(str(text))
                    if mol is None:
                        raise ValueError(f'Invalid SMILES: {text}')
                    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), result[i])
                return result
            return transform(train_smiles), transform(other_smiles), 'rdkit_morgan_radius2_nbits1024'
        except ImportError:
            pass
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 5), dtype=np.float32)
    a = vectorizer.fit_transform(list(map(str, train_smiles))).toarray()
    b = vectorizer.transform(list(map(str, other_smiles))).toarray()
    return a, b, 'smiles_char_ngram_tfidf_train_fit'


def _dual_ridge_predict(x_fit, y_fit, x_val, alpha):
    """Exact Ridge with centered intercept; one solve for all gene targets."""
    x = np.asarray(x_fit, dtype=np.float64)
    v = np.asarray(x_val, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64)
    xm, ym = x.mean(0), y.mean(0)
    xc = x-xm
    gram = xc @ xc.T
    gram[np.diag_indices_from(gram)] += float(alpha)
    return ((v-xm) @ xc.T) @ np.linalg.solve(gram, y-ym) + ym


def embedding_input(bundle, allow_log1p_input=False):
    if 'X_ctrl_counts' not in bundle:
        if allow_log1p_input:
            return bundle['X_ctrl_unique'], 'legacy_log1p_explicit_opt_in'
        raise ValueError('X_ctrl_counts required for Tahoe-x1; legacy bundles need --allow-log1p-input')
    counts = bundle['X_ctrl_counts']
    if (counts.shape != bundle['X_ctrl_unique'].shape or not np.isfinite(counts).all()
            or (counts < 0).any() or not np.allclose(counts, np.round(counts), rtol=0, atol=1e-6)):
        raise ValueError('X_ctrl_counts must be finite nonnegative integer-like counts aligned with controls')
    return counts, 'X_ctrl_counts'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_sha256(local_files_only=True):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id='tahoebio/Tahoe-x1',
                           filename='70m-model/model.safetensors', local_files_only=local_files_only)
    return file_sha256(path)


def ctrl_cache_provenance(bundle, bundle_path, checkpoint='mock', map_path=None):
    # Hash ordered control rows and genes in addition to the entire immutable bundle.
    digest = hashlib.sha256()
    for key in ('genes', 'X_ctrl_unique', 'X_ctrl_counts'):
        if key in bundle:
            a = np.ascontiguousarray(bundle[key])
            digest.update(key.encode())
            digest.update(str((a.shape, a.dtype.str)).encode())
            digest.update(a.tobytes())
    ctrl_ids = [f'ctrl_idx:{i}' for i in range(len(bundle['X_ctrl_unique']))]
    meta_path = Path(bundle_path).with_name('op3_pseudobulk_meta.csv')
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        columns = ['donor_id', 'plate_name', 'cell_type', 'ctrl_idx']
        if set(columns) <= set(meta.columns):
            contexts = meta[columns].drop_duplicates()
            if contexts.ctrl_idx.duplicated().any() or set(contexts.ctrl_idx) != set(range(len(ctrl_ids))):
                raise ValueError('Control identifiers are not uniquely aligned with X_ctrl_unique rows')
            ctrl_ids = contexts.set_index('ctrl_idx').loc[range(len(ctrl_ids))].reset_index()[columns].values.tolist()
    digest.update(json.dumps(ctrl_ids, sort_keys=True).encode())
    return dict(bundle_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                control_row_order_sha256=digest.hexdigest(),
                n_control_rows=len(bundle['X_ctrl_unique']),
                ctrl_ids=ctrl_ids,
                tahoex1_checkpoint_sha256=checkpoint,
                gene_map_sha256=file_sha256(map_path) if map_path and Path(map_path).exists() else 'mock',
                model='tahoebio/Tahoe-x1:70m')


def save_ctrl_cache(path, emb, provenance, coverage):
    path = Path(path)
    provenance.update({key: coverage.get(key, {}) for key in ('vocab_coverage', 'collator_cfg', 'model_cfg')})
    path.parent.mkdir(parents=True, exist_ok=True)
    # A file handle preserves the exact requested filename, including legacy .npy names.
    with path.open('wb') as f:
        np.savez_compressed(f, embeddings=emb, provenance_json=json.dumps(provenance),
                            coverage_json=json.dumps(coverage))


def load_ctrl_cache(path, expected):
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        raise ValueError('Precomputed embedding cache lacks bundle/row-order provenance')
    with loaded as cache:
        provenance = json.loads(str(cache['provenance_json']))
        required = {'bundle_sha256', 'control_row_order_sha256', 'n_control_rows', 'ctrl_ids',
                    'tahoex1_checkpoint_sha256', 'gene_map_sha256', 'vocab_coverage', 'collator_cfg', 'model_cfg'}
        coverage = json.loads(str(cache['coverage_json']))
        if (not required <= provenance.keys() or any(provenance.get(k) != v for k, v in expected.items())
                or any(provenance[k] != coverage.get(k, {}) for k in ('vocab_coverage', 'collator_cfg', 'model_cfg'))
                or any(k in coverage and provenance[k] != coverage[k]
                       for k in ('tahoex1_checkpoint_sha256', 'gene_map_sha256'))):
            raise ValueError('Precomputed embedding cache provenance mismatch (bundle or control row order)')
        emb = cache['embeddings'].copy()
        if emb.ndim != 2 or len(emb) != provenance['n_control_rows'] or not np.isfinite(emb).all():
            raise ValueError('Precomputed embedding cache provenance mismatch (embedding rows)')
        return emb, coverage


def config_record(config):
    """Keep full loaded configs, including nested normalization settings."""
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(config):
            return OmegaConf.to_container(config, resolve=True)
    except ImportError:
        pass
    return json.loads(json.dumps(config, default=lambda obj: vars(obj) if hasattr(obj, '__dict__') else str(obj)))


def grouped_ridge(ctrl_train, smiles_train, target, groups, ctrl_test, smiles_test,
                  alphas=(.1, 1., 10., 100.), force_tfidf=False):
    groups = np.asarray(groups)
    if len(np.unique(groups)) < 2:
        raise ValueError('Grouped CV requires at least two training drugs')
    splits = list(GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(ctrl_train, target, groups))
    scores = {float(alpha): [] for alpha in alphas}
    cv_groups = []
    # Featurization, scaling, and even the mean-shift target are refit inside each CV fold.
    # target is true_lfc here: subtract a CV-training mean to form residual targets.
    for tr, va in splits:
        cv_groups.append(dict(train=sorted(set(groups[tr])), validation=sorted(set(groups[va]))))
        dtr, dva, feature_method = smiles_features(np.asarray(smiles_train)[tr], np.asarray(smiles_train)[va], force_tfidf)
        scaler = StandardScaler()
        xtr = scaler.fit_transform(np.column_stack([ctrl_train[tr], dtr]))
        xva = scaler.transform(np.column_stack([ctrl_train[va], dva]))
        mean = target[tr].mean(0)
        for alpha in alphas:
            prediction = _dual_ridge_predict(xtr, target[tr]-mean, xva, alpha)
            errors = ((prediction+mean-target[va])**2).mean(1)
            scores[float(alpha)].extend(float(errors[groups[va] == g].mean()) for g in np.unique(groups[va]))
    best = min(scores, key=lambda a: np.mean(scores[a]))
    dtr, dte, method = smiles_features(smiles_train, smiles_test, force_tfidf)
    scaler = StandardScaler()
    xtr = scaler.fit_transform(np.column_stack([ctrl_train, dtr]))
    xte = scaler.transform(np.column_stack([ctrl_test, dte]))
    mean = target.mean(0)
    prediction = _dual_ridge_predict(xtr, target-mean, xte, best)
    return prediction+mean, dict(ridge_alpha=best, cv_mse={str(k): float(np.mean(v)) for k,v in scores.items()}, cv_groups=cv_groups, drug_features=method)


def gene_map(genes, path):
    path = Path(path)
    if path.exists():
        mapping = json.loads(path.read_text())
    else:
        import mygene
        records = mygene.MyGeneInfo().querymany(list(map(str, genes)), scopes='symbol', fields='ensembl.gene', species='human', returnall=False)
        mapping = {}
        for record in records:
            entries = record.get('ensembl', [])
            if isinstance(entries, dict): entries = [entries]
            ids = sorted({e['gene'] for e in entries if 'gene' in e})
            if ids:
                mapping[str(record['query']).upper()] = ids[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    return {str(k).upper(): str(v).split('.')[0] for k,v in mapping.items()}


def flash_attention_available():
    try:
        import flash_attn  # noqa: F401
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def load_tahoe_model(composer_tx, attn_impl='auto'):
    """from_hf constructs cls after rewriting triton to flash: override at that seam.

    Inherit the upstream downloads, chem-token handling and strict weight loading.
    Patch only the config passed to the constructor, before any attention layers exist.
    """
    use_torch = attn_impl == 'torch' or not flash_attention_available()
    if not use_torch:
        return composer_tx.from_hf(repo_id='tahoebio/Tahoe-x1', model_size='70m')
    class TorchComposerTX(composer_tx):
        def __init__(self, model_config, collator_config, **kwargs):
            model_config['attn_config']['attn_impl'] = 'torch'
            model_config['attn_config']['use_attn_mask'] = True
            super().__init__(model_config=model_config, collator_config=collator_config, **kwargs)
    print('Tahoe attention fallback: attn_impl_used=torch, use_attn_mask=True')
    return TorchComposerTX.from_hf(repo_id='tahoebio/Tahoe-x1', model_size='70m')


def rdkit_environment_report():
    result = {'current': importlib.util.find_spec('rdkit') is not None}
    for name in ('.venv', '.venv_tahoex1'):
        env_dir = Path(__file__).resolve().parents[1]/name
        exe = env_dir/'Scripts/python.exe'
        if not exe.exists():
            exe = env_dir/'bin/python'
        if not exe.exists():
            result[name] = 'environment_absent'
        else:
            check = subprocess.run([str(exe), '-c', 'import importlib.util; print(importlib.util.find_spec("rdkit") is not None)'],
                                   capture_output=True, text=True, check=True)
            result[name] = check.stdout.strip() == 'True'
    return result


def tahoe_embeddings(ctrl, genes, map_path, batch_size=8, attn_impl='auto'):
    import torch
    torch.manual_seed(42)
    import anndata as ad
    from composer import Trainer
    from tahoe_x1.model import ComposerTX
    from tahoe_x1.utils.util import loader_from_adata
    model, vocab, model_cfg, collator_cfg = load_tahoe_model(ComposerTX, attn_impl)
    mapping = gene_map(genes, map_path)
    selected, ids, used = [], [], set()
    for i, symbol in enumerate(genes):
        ensembl = mapping.get(str(symbol).upper())
        if ensembl and ensembl in vocab and ensembl not in used:
            selected.append(i)
            ids.append(vocab[ensembl])
            used.add(ensembl)
    coverage = dict(n_input_genes=len(genes), n_symbol_mapped=sum(str(g).upper() in mapping for g in genes),
                    n_mapped_vocab_unique=len(selected), fraction_mapped_vocab=len(selected)/len(genes),
                    mapped_symbols=[str(genes[i]) for i in selected],
                    mapped_ensembl=[mapping[str(genes[i]).upper()] for i in selected],
                    symbol_to_ensembl={str(g): mapping.get(str(g).upper()) for g in genes},
                    n_symbol_mapped_in_vocab=sum(mapping.get(str(g).upper()) in vocab for g in genes),
                    collator_cfg=config_record(collator_cfg), model_cfg=config_record(model_cfg))
    coverage['model_cfg']['attn_impl_used'] = model_cfg['attn_config']['attn_impl']
    coverage['vocab_coverage'] = {k: v for k, v in coverage.items() if k not in ('model_cfg', 'collator_cfg')}
    coverage['tahoex1_checkpoint_sha256'] = checkpoint_sha256()
    coverage['gene_map_sha256'] = file_sha256(map_path)
    print(json.dumps(coverage))
    if not selected:
        raise ValueError('No HGNC-to-Ensembl genes match Tahoe vocabulary')
    adata = ad.AnnData(ctrl[:, selected].copy())
    loader = loader_from_adata(adata=adata, collator_cfg=collator_cfg, vocab=vocab,
                               batch_size=batch_size, max_length=1024, gene_ids=np.array(ids),
                               num_workers=1, prefetch_factor=2)
    if model_cfg['attn_config']['attn_impl'] == 'torch':
        enc = getattr(getattr(model, 'model', None), 'transformer_encoder', None)
        if enc is not None:
            def _torch_encoder_forward(total_embs, key_padding_mask=None, gen_mask=None):
                attn_bias = None
                if getattr(enc, 'use_attn_mask', False):
                    if gen_mask is not None:
                        attention_mask = enc._make_mask(gen_mask, total_embs.device)
                        attn_bias = torch.zeros_like(
                            attention_mask, dtype=total_embs.dtype, device=attention_mask.device, requires_grad=False
                        ).masked_fill(~attention_mask, torch.finfo(total_embs.dtype).min)
                        attn_bias = attn_bias.unsqueeze(1) if attn_bias.dim() == 3 else attn_bias.unsqueeze(0).unsqueeze(1)
                    if key_padding_mask is not None:
                        b_size, s_k = key_padding_mask.shape[:2]
                        if attn_bias is None:
                            attn_bias = torch.zeros((b_size, 1, 1, s_k), dtype=total_embs.dtype, device=total_embs.device)
                        attn_bias = attn_bias.masked_fill(
                            ~key_padding_mask.view((b_size, 1, 1, s_k)), torch.finfo(total_embs.dtype).min
                        )
                for mod in enc.layers:
                    total_embs = mod(total_embs, attn_bias=attn_bias, flash_attn_padding_info=None)
                if getattr(enc, 'use_norm', False):
                    total_embs = enc.norm(total_embs)
                return total_embs
            enc.forward = _torch_encoder_forward
    trainer = Trainer(model=model, device='gpu' if torch.cuda.is_available() else 'cpu')
    outputs = trainer.predict(loader, return_outputs=True)
    embeddings = torch.cat([o['cell_emb'].detach().cpu() for o in outputs]).float().numpy()
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    return embeddings, coverage


def run(args):
    verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, 'allow_unverified_bundle', False))
    started = time.perf_counter()
    np.random.seed(42)
    bundle_path = args.bundle_dir/'op3_pseudobulk_bundle.npz'
    with np.load(bundle_path, allow_pickle=False) as loaded:
        z = dict(loaded)
    meta = pd.read_csv(args.bundle_dir/'op3_pseudobulk_meta.csv')
    train, test = fold_indices(meta, args.test_donor, getattr(args, 'drug_subset', 'all'))
    ctrl = z['X_ctrl_unique'][meta.ctrl_idx.to_numpy(int)].astype(np.float32)
    coverage = {}
    map_path = getattr(args, 'gene_map_json', None) or args.bundle_dir/'hgnc_to_ensembl.json'
    checkpoint = 'mock'
    if args.precomputed_ctrl_emb:
        # A genuine cache must be checked against the locally downloaded weights.
        cached = np.load(args.precomputed_ctrl_emb, allow_pickle=False)
        if isinstance(cached, np.ndarray):
            raise ValueError('Precomputed embedding cache lacks bundle/row-order provenance')
        with cached:
            recorded = json.loads(str(cached['provenance_json']))
        if recorded.get('tahoex1_checkpoint_sha256') not in ('mock', 'dry_run'):
            checkpoint = checkpoint_sha256()
    provenance = ctrl_cache_provenance(z, bundle_path, checkpoint, map_path)
    feature_mode = getattr(args, 'feature_mode', 'tx1_emb')
    input_scale = 'X_ctrl_unique_log1p_depth1543'
    if feature_mode == 'tx1_emb' and args.mode != 'dry_run_features':
        counts, input_scale = embedding_input(z, getattr(args, 'allow_log1p_input', False))
    if feature_mode == 'expr_pca_or_raw':
        emb = z['X_ctrl_unique'].astype(np.float32)
        model_family = 'raw_ctrl_expression_Ridge'
    elif args.precomputed_ctrl_emb:
        emb, coverage = load_ctrl_cache(args.precomputed_ctrl_emb, provenance)
        if (getattr(args, 'attn_impl', 'auto') == 'torch'
                and coverage.get('model_cfg', {}).get('attn_impl_used') != 'torch'):
            raise ValueError('Precomputed embedding cache attention implementation mismatch')
        cached_scale = coverage.get('embedding_input_scale', 'unknown')
        if cached_scale == 'legacy_log1p_explicit_opt_in' and not getattr(args, 'allow_log1p_input', False):
            raise ValueError('Legacy log1p embedding cache requires --allow-log1p-input')
        if args.mode != 'dry_run_features' and cached_scale != input_scale:
            raise ValueError('Precomputed embedding cache input scale mismatch')
        input_scale = cached_scale
        model_family = 'Tahoe-x1-70M_precomputed_ctrl_embeddings'
    elif args.mode == 'dry_run_features':
        emb = z['X_ctrl_unique'].astype(np.float32)
        model_family = 'dry_run_ctrl_expression_Ridge'
    else:
        counts, input_scale = embedding_input(z, getattr(args, 'allow_log1p_input', False))
        embed_kwargs = {'attn_impl': args.attn_impl} if hasattr(args, 'attn_impl') else {}
        emb, coverage = tahoe_embeddings(counts, z['genes'], map_path, args.batch_size, **embed_kwargs)
        model_family = 'Tahoe-x1-70M'
    provenance['tahoex1_checkpoint_sha256'] = coverage.get('tahoex1_checkpoint_sha256', checkpoint)
    provenance['gene_map_sha256'] = coverage.get('gene_map_sha256', provenance['gene_map_sha256'])
    provenance.update({key: coverage.get(key, {}) for key in ('vocab_coverage', 'collator_cfg', 'model_cfg')})
    coverage['embedding_input_scale'] = input_scale
    if emb.ndim != 2 or len(emb) != len(z['X_ctrl_unique']) or not np.isfinite(emb).all():
        raise ValueError('Invalid embedding matrix')
    if getattr(args, 'save_ctrl_emb', None):
        if feature_mode != 'tx1_emb' or args.mode == 'dry_run_features':
            raise ValueError('Only real Tahoe embeddings can be saved as a reusable Tahoe cache')
        save_ctrl_cache(args.save_ctrl_emb, emb, provenance, coverage)
    emb = emb[meta.ctrl_idx.to_numpy(int)]
    # No test expression participates in CV, scaling, or regression.
    train_delta = z['X_treat'][train]-ctrl[train]
    pred_delta, diagnostics = grouped_ridge(emb[train], meta.SMILES.iloc[train].to_numpy(), train_delta,
                                            meta.sm_name.iloc[train].to_numpy(), emb[test], meta.SMILES.iloc[test].to_numpy(),
                                            force_tfidf=args.force_tfidf)
    baseline = np.maximum(0, ctrl[test]+train_delta.mean(0))
    pred = np.maximum(0, ctrl[test]+pred_delta).astype(np.float32)
    true = z['X_treat'][test].astype(np.float32)
    residual = pred-baseline
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir/'predictions.npz', stratum_ids=meta.stratum_id.iloc[test].to_numpy(str), genes=z['genes'].astype(str),
                        ctrl_expr=ctrl[test], true_expr=true, baseline_expr=baseline.astype(np.float32), pred_expr=pred,
                        pred_lfc=(pred-ctrl[test]).astype(np.float32), true_lfc=(true-ctrl[test]).astype(np.float32),
                        n_up_parsed=np.zeros(len(test), np.int32), n_down_parsed=np.zeros(len(test), np.int32),
                        frac_non_zero_residuals=(residual != 0).mean(1).astype(np.float32))
    peak = 0.
    if args.mode != 'dry_run_features' and feature_mode == 'tx1_emb' and not args.precomputed_ctrl_emb:
        import torch
        if torch.cuda.is_available(): peak = torch.cuda.max_memory_allocated()/1024**3
    summary = dict(test_donor=args.test_donor, split_role='test', model_family=model_family, decoder='GroupedCV_Ridge',
                   mean_source='fold_local', lora_adapter=None, n_strata=len(test), avg_sec_per_stratum=(time.perf_counter()-started)/len(test),
                   mean_up_parsed=0., mean_down_parsed=0., mean_frac_non_zero_residuals=float((residual != 0).mean()),
                   bundle_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest(), peak_vram_gb=peak,
                   seed=42, ridge_solver='exact_centered_dual_gram', drug_subset=getattr(args, 'drug_subset', 'all'), feature_mode=feature_mode,
                   embedding_input_scale=input_scale, control_embedding_provenance=provenance,
                   rdkit_installed=rdkit_environment_report(),
                   smiles_featurizer=diagnostics['drug_features'], force_tfidf=args.force_tfidf,
                   collator_cfg=coverage.get('collator_cfg'), model_cfg=coverage.get('model_cfg'),
                   embedding_input='pseudobulk_ctrl', embedding_source=('X_ctrl_unique' if feature_mode == 'expr_pca_or_raw' else
                                     str(args.precomputed_ctrl_emb) if args.precomputed_ctrl_emb else args.mode),
                   stage1_parsing_note='not applicable to Ridge; parsed counts are zero', gene_mapping_coverage=coverage,
                   n_train_strata=len(train), train_stratum_ids=meta.stratum_id.iloc[train].tolist(), **diagnostics)
    (args.out_dir/'run_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--test-donor', default='Donor 1')
    ap.add_argument('--mode', choices=['tahoex1', 'dry_run_features'], default='tahoex1')
    ap.add_argument('--precomputed-ctrl-emb', type=Path, help='Provenance-checked cache from --save-ctrl-emb')
    ap.add_argument('--save-ctrl-emb', type=Path)
    ap.add_argument('--allow-log1p-input', action='store_true')
    ap.add_argument('--drug-subset', choices=['all', 'unseen', 'seen'], default='all')
    ap.add_argument('--feature-mode', choices=['tx1_emb', 'expr_pca_or_raw'], default='tx1_emb')
    ap.add_argument('--gene-map-json', type=Path)
    ap.add_argument('--attn-impl', choices=['auto', 'torch'], default='auto')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--force-tfidf', action='store_true')
    ap.add_argument('--allow-unverified-bundle', action='store_true')
    run(ap.parse_args())

if __name__ == '__main__':
    main()
