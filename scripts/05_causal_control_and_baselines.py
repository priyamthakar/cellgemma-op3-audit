"""Same-scale OP3 baselines and paired Stage-1 reassignment gate.

All deltas are natural-log expression differences, never log2 fold changes.
Undefined correlations/sign accuracies are NaN (JSON null), not evidence of signal.
No LLM generation or decoder fitting is performed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import atomic_write_text, sha256_file, validate_fold_artifact_provenance, verify_bundle_checksums


def correlation(a, b, spearman=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    if spearman:
        a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 1e-12 else np.nan


def seen_mask(meta):
    values = meta.is_seen_drug.astype(str).str.lower().map(
        {'true': True, 'false': False, '1': True, '0': False})
    if values.isna().any():
        raise ValueError('Invalid is_seen_drug labels')
    return values.to_numpy(bool)


def split_masks(meta, donor, subset):
    seen = seen_mask(meta)
    train = (meta.donor_id != donor).to_numpy() & seen
    test = (meta.donor_id == donor).to_numpy(copy=True)
    if subset != 'all_drugs':
        test = test & (seen if subset == 'seen_drugs' else ~seen)
    if not train.any() or not test.any():
        raise ValueError('Empty training or evaluation selection')
    return train, test


def intrinsic_metrics(text, genes, residual, score_idx, parser=None):
    if parser is None:
        from src.cellgemma_client import parse_genes
        parser = parse_genes
    up, down = parser(text, {g: i for i, g in enumerate(genes)},
                      parser_mode='first_wins', conflict_policy='first_wins')
    # Ranks are within sign lists, exactly as in Stage-2 features. Top-50 is
    # interleaved by within-sign rank; ties use + before -, then gene symbol.
    emitted = [(r, -s, g, s) for s, gs in ((1, up), (-1, down))
               for r, g in enumerate(gs)]
    allowed = set(map(int, score_idx))
    lookup = {g: i for i, g in enumerate(genes)}
    emitted = sorted(e for e in emitted if lookup[e[2]] in allowed)
    idx = np.array([lookup[e[2]] for e in emitted], dtype=int)
    signs = np.array([e[3] for e in emitted])
    correct = signs == np.sign(residual[idx])
    scores = np.array([e[3] / (1 + e[0]) for e in emitted])
    top = np.asarray(score_idx)[np.argsort(-np.abs(residual[score_idx]), kind='stable')[:100]]
    hits = {int(i) for i, ok in zip(idx, correct) if ok}
    return dict(stage1_emitted_gene_frac=len(idx) / len(score_idx), stage1_n_emitted=len(idx),
                stage1_sign_accuracy=float(correct.mean()) if len(idx) else np.nan,
                stage1_top50_sign_accuracy=float(correct[:50].mean()) if len(idx) else np.nan,
                stage1_emitted_rank_spearman=correlation(scores, residual[idx], True),
                stage1_true_top100_recall=sum(int(i) in hits for i in top) / len(top))


def reassign_texts(meta, texts, n_perms=20, seed=42, token_counts=None):
    """Bijective different-drug assignments; fail rather than silently drop strata.

    Minimum-cost bipartite matching prefers dose and then token length. Random
    tie jitter gives deterministic seeded permutations (repeats can occur).
    No expression labels enter the assignment.
    """
    meta = meta.reset_index(drop=True)
    if meta[['donor_id', 'cell_type', 'ctrl_idx', 'sm_name']].isna().any().any():
        raise ValueError('Missing reassignment context')
    rng = np.random.default_rng(seed)
    lengths = np.asarray(token_counts if token_counts is not None else
                         [len(t.split()) for t in texts], float)
    assignments = []
    for _ in range(n_perms):
        mapping = np.full(len(meta), -1, dtype=int)
        for _, group in meta.groupby(['donor_id', 'cell_type', 'ctrl_idx'], sort=True, dropna=False):
            ii = group.index.to_numpy(int)
            drugs = group.sm_name.to_numpy()
            dose = pd.to_numeric(group.dose_uM, errors='coerce').to_numpy(float)
            diff = np.abs(dose[:, None] - dose[None, :])
            finite = diff[np.isfinite(diff)]
            scale = max(float(finite.max()), 1e-12) if finite.size else 1.
            diff = np.nan_to_num(diff / scale, nan=1.)
            length = np.abs(lengths[ii, None] - lengths[None, ii])
            length /= max(float(length.max()), 1.)
            cost = 100 * diff + length + rng.uniform(0, .1, (len(ii), len(ii)))
            cost[drugs[:, None] == drugs[None, :]] = np.inf
            try:
                row, col = linear_sum_assignment(cost)
            except ValueError as exc:
                raise ValueError('No different-drug bijection within donor/cell type/exact control') from exc
            mapping[ii[row]] = ii[col]
        assert np.array_equal(np.sort(mapping), np.arange(len(meta))), 'Assignment is not bijective'
        for key in ('ctrl_idx', 'donor_id', 'cell_type'):
            values = meta[key].to_numpy()
            assert np.all(values == values[mapping]), 'Reassignment crossed '+key
        drugs = meta.sm_name.to_numpy()
        assert np.all(drugs != drugs[mapping]), 'Reassignment used the same drug'
        assignments.append(mapping)
    return np.asarray(assignments)


def uniform_reassignments(meta, n_perms=200, seed=42):
    """Uniform rejection sampling of bijections within exact context AND dose.

    Accepted shuffles are uniform over all valid permutations, including repeats.
    Fail on infeasible blocks; never drop destinations or relax dose matching.
    """
    if n_perms < 1:
        raise ValueError('Positive uniform permutation count required')
    meta = meta.reset_index(drop=True).copy()
    keys = ['donor_id', 'cell_type', 'ctrl_idx', 'dose_uM', 'sm_name']
    if meta[keys].isna().any().any():
        raise ValueError('Missing uniform reassignment context/dose')
    rng = np.random.default_rng(seed)
    result = np.empty((n_perms, len(meta)), dtype=int)
    for _, block in meta.groupby(keys[:-1], sort=True, dropna=False):
        ii = block.index.to_numpy(int)
        drugs = block.sm_name.to_numpy()
        if block.sm_name.value_counts().max() * 2 > len(block):
            raise ValueError('No different-drug bijection within exact control and dose')
        for k in range(n_perms):
            for attempt in range(1000000):
                perm = rng.permutation(len(ii))
                if np.all(drugs != drugs[perm]):
                    result[k, ii] = ii[perm]
                    break
            else:
                raise ValueError('Uniform rejection sampler exhausted; no biased fallback used')
    diag = reassignment_diagnostics(meta, result)
    if diag['exact_control_matched_fraction'] != 1. or diag['different_drug_fraction'] != 1. or diag['mean_abs_dose_diff'] != 0.:
        raise AssertionError('Uniform exact-context derangement invariant failed')
    return result


def reassignment_diagnostics(meta, mappings):
    """Describe exact context matching and diversity across the sampled null."""
    dose = pd.to_numeric(meta.dose_uM, errors='coerce').to_numpy(float)
    drugs = meta.sm_name.to_numpy()
    diversity = [len(set(drugs[mappings[:, i]])) for i in range(len(meta))]
    return dict(
        exact_control_matched_fraction=float(np.mean(
            meta.ctrl_idx.to_numpy()[None, :] == meta.ctrl_idx.to_numpy()[mappings])),
        mean_abs_dose_diff=float(np.mean(np.abs(dose[None, :] - dose[mappings]))),
        n_unique_permutations=len(np.unique(mappings, axis=0)),
        different_drug_fraction=float(np.mean(drugs[None, :] != drugs[mappings])),
        n_dest_with_1_distinct_source=int(np.sum(np.asarray(diversity) == 1)),
        frac_dest_with_1_distinct_source=float(np.mean(np.asarray(diversity) == 1)),
        min_distinct_source_drugs_per_dest=int(min(diversity)),
        mean_distinct_source_drugs_per_dest=float(np.mean(diversity)),
        conditional_on_approx_length_match=True)


def _dual_ridge_predict(x_fit, y_fit, x_val, alpha: float) -> np.ndarray:
    """
    Exact multi-output Ridge regression with intercept via the dual Gram matrix (n_fit x n_fit).
    Mathematically identical to `sklearn.linear_model.Ridge(alpha=alpha)` while solving all
    13,691 target genes simultaneously in a single BLAS solve (~5,000x faster than `lsqr`).
    """
    X_tr = x_fit.toarray().astype(np.float64) if hasattr(x_fit, 'toarray') else np.asarray(x_fit, dtype=np.float64)
    X_te = x_val.toarray().astype(np.float64) if hasattr(x_val, 'toarray') else np.asarray(x_val, dtype=np.float64)
    Y_tr = np.asarray(y_fit, dtype=np.float64)
    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Yc = Y_tr - y_mean
    K = Xc @ Xc.T
    K[np.diag_indices_from(K)] += float(alpha)
    dual_coef = np.linalg.solve(K, Yc)
    return (X_te - x_mean) @ (Xc.T @ dual_coef) + y_mean


def fit_ridge(train_meta, train_delta, train_ctrl, test_meta, test_ctrl, alphas=(.1, 1., 10., 100.)):
    """Tune strictly inside training donors/seen drugs, including feature fits/means."""
    def fit_features(fit, apply):
        tf = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), lowercase=False)
        oh = OneHotEncoder(handle_unknown='ignore')
        x = hstack([tf.fit_transform(fit.SMILES.fillna('')), oh.fit_transform(fit[['cell_type']])]).tocsr()
        y = hstack([tf.transform(apply.SMILES.fillna('')), oh.transform(apply[['cell_type']])]).tocsr()
        return x, y

    groups = train_meta.sm_name.to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError('GroupedCV_Ridge needs at least two training drugs')
    losses = np.zeros(len(alphas))
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    for fit, val in cv.split(train_meta, groups=groups):
        x, v = fit_features(train_meta.iloc[fit], train_meta.iloc[val])
        mean = train_delta[fit].mean(0)
        fit_base = np.maximum(0, train_ctrl[fit] + mean) - train_ctrl[fit]
        val_base = np.maximum(0, train_ctrl[val] + mean) - train_ctrl[val]
        for k, alpha in enumerate(alphas):
            pred_res = _dual_ridge_predict(x, train_delta[fit] - fit_base, v, alpha=float(alpha))
            err = np.mean((pred_res + val_base - train_delta[val])**2, axis=1)
            losses[k] += pd.DataFrame({'drug': groups[val], 'loss': err}).groupby('drug').loss.mean().sum()
    alpha = float(alphas[int(np.argmin(losses))])
    x, v = fit_features(train_meta, test_meta)
    mean = train_delta.mean(0)
    base = np.maximum(0, train_ctrl + mean) - train_ctrl
    pred_res = _dual_ridge_predict(x, train_delta - base, v, alpha=alpha)
    pred = np.maximum(0, test_ctrl + mean) + pred_res
    return np.maximum(0, pred) - test_ctrl, alpha


def same_drug_mean(train_meta, train_delta, test_meta):
    out = []
    for row in test_meta.itertuples():
        same = (train_meta.sm_name == row.sm_name).to_numpy()
        cell = same & (train_meta.cell_type == row.cell_type).to_numpy()
        selected = cell if cell.any() else same
        if not selected.any():
            raise ValueError('SameDrug baseline has no training example for seen drug')
        # Average replicate strata within donor, then donors equally.
        selected_values = pd.DataFrame(train_delta[selected])
        selected_values['donor_id'] = train_meta.loc[selected, 'donor_id'].to_numpy()
        out.append(selected_values.groupby('donor_id').mean().mean(0).to_numpy())
    return np.asarray(out)


def metric_frame(meta, pred_delta, true_delta, base_delta, paths):
    records = []
    for i in range(len(meta)):
        p, t, b = pred_delta[i], true_delta[i], base_delta[i]
        r = correlation(p, t)
        rec = dict(delta_natlog_pearson=r, delta_natlog_spearman=correlation(p, t, True),
                   delta_natlog_rmse=float(np.sqrt(np.mean((p-t)**2))),
                   residual_lift_pearson=r-correlation(b, t))
        for name, idx in paths.items():
            rec[name+'_true'] = float(t[idx].mean()) if len(idx) else np.nan
            rec[name+'_pred'] = float(p[idx].mean()) if len(idx) else np.nan
        records.append(rec)
    return pd.DataFrame(records).assign(sm_name=meta.sm_name.to_numpy())


def _mean_strict_na(series: pd.Series) -> float:
    return float(series.mean(skipna=False))


def summarize(frame, n_boot=1000, seed=42):
    num_cols = [c for c in frame.select_dtypes(include=[np.number]).columns]
    drugs = frame.groupby('sm_name', sort=True)[num_cols].agg(_mean_strict_na)
    draws = np.random.default_rng(seed).integers(len(drugs), size=(n_boot, len(drugs)))
    result = {'n_drugs': len(drugs), 'n_strata': len(frame)}
    for key in drugs:
        if key.endswith(('_true', '_pred')) or key == 'stage1_sign_accuracy_conditional_on_emission':
            continue
        values = drugs[key].to_numpy()
        # Missing per-drug metrics remain undefined; do not silently reweight.
        if np.isfinite(values).all():
            point = float(np.mean(values))
            samples = np.mean(values[draws], axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
        else:
            point, lo, hi = np.nan, np.nan, np.nan
        result.update({key: point, key+'_ci95_lo': float(lo), key+'_ci95_hi': float(hi)})
    if 'stage1_sign_accuracy' in frame:
        s_col = frame['stage1_sign_accuracy'].to_numpy(float)
        result['n_finite_strata_sign_acc'] = int(np.isfinite(s_col).sum())
        result['n_finite_drugs_sign_acc'] = int(np.isfinite(drugs['stage1_sign_accuracy'].to_numpy(float)).sum())
        cond_src = frame['stage1_sign_accuracy_conditional_on_emission'] if 'stage1_sign_accuracy_conditional_on_emission' in frame else frame['stage1_sign_accuracy']
        cond_drugs = cond_src.groupby(frame['sm_name'], sort=True).mean()
        result['stage1_sign_accuracy_conditional_on_emission'] = (
            float(cond_drugs.mean()) if cond_drugs.notna().any() else np.nan
        )
    for name in ('ifng', 'ifna'):
        a, b = drugs[name+'_pred'].to_numpy(), drugs[name+'_true'].to_numpy()
        vals = [correlation(a[d], b[d], True) for d in draws]
        finite = np.asarray(vals)[np.isfinite(vals)]
        lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        result.update({name+'_drug_spearman': correlation(a, b, True),
                       name+'_drug_spearman_ci95_lo': float(lo),
                       name+'_drug_spearman_ci95_hi': float(hi),
                       name+'_n_finite_boot': int(len(finite))})
    return result


def paired_frame(a, b):
    if not np.array_equal(a.sm_name, b.sm_name):
        raise ValueError('Unpaired strata')
    cols = [c for c in a if c != 'sm_name' and not c.endswith(('_true', '_pred')) and c in b]
    out = a.copy()
    out[cols] = a[cols] - b[cols]
    # Pathway contrasts use their own nonlinear paired bootstrap below.
    return out


def paired_summary(a, b, n_boot=1000, seed=42):
    result = summarize(paired_frame(a, b), n_boot, seed)
    ad, bd = [f.groupby('sm_name', sort=True)[f.select_dtypes(include=[np.number]).columns].agg(_mean_strict_na) for f in (a, b)]
    draws = np.random.default_rng(seed).integers(len(ad), size=(n_boot, len(ad)))
    for name in ('ifng', 'ifna'):
        def stat(frame, ii):
            return correlation(frame[name+'_pred'].to_numpy()[ii], frame[name+'_true'].to_numpy()[ii], True)
        values = np.asarray([stat(ad, d)-stat(bd, d) for d in draws])
        finite = values[np.isfinite(values)]
        lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        result.update({name+'_drug_spearman': stat(ad, np.arange(len(ad)))-stat(bd, np.arange(len(ad))),
                       name+'_drug_spearman_ci95_lo': float(lo), name+'_drug_spearman_ci95_hi': float(hi),
                       name+'_n_finite_boot': int(len(finite))})
    return result


def null_pathways(permutations, n_boot, seed, matched=None):
    """Average nonlinear pathway correlations across permutations with paired draws."""
    tables = [f.groupby('sm_name', sort=True)[f.select_dtypes(include=[np.number]).columns].agg(_mean_strict_na) for f in permutations]
    mt = matched.groupby('sm_name', sort=True)[matched.select_dtypes(include=[np.number]).columns].agg(_mean_strict_na) if matched is not None else None
    n = len(tables[0])
    draws = np.random.default_rng(seed).integers(n, size=(n_boot, n))
    out = {}
    for name in ('ifng', 'ifna'):
        pred = np.stack([t[name+'_pred'].to_numpy() for t in tables])
        true = np.stack([t[name+'_true'].to_numpy() for t in tables])
        def rho(a, b):
            a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
            a, b = a-a.mean(-1, keepdims=True), b-b.mean(-1, keepdims=True)
            den = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
            return np.divide(np.sum(a*b, axis=-1), den,
                             out=np.full(den.shape, np.nan), where=den > 1e-12)
        def statistic(ii):
            null = np.mean(rho(pred[:, ii], true[:, ii]), axis=0)
            if mt is not None:
                null = rho(mt[name+'_pred'].to_numpy()[ii], mt[name+'_true'].to_numpy()[ii])-null
            return null
        # Limit temporary arrays while retaining identical paired bootstrap draws.
        samples = np.concatenate([np.atleast_1d(statistic(d)) for d in np.array_split(draws, max(1, (n_boot+49)//50))])
        finite = samples[np.isfinite(samples)]
        lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        out.update({name+'_drug_spearman': float(statistic(np.arange(n))),
                    name+'_drug_spearman_ci95_lo': float(lo), name+'_drug_spearman_ci95_hi': float(hi),
                    name+'_n_finite_boot': int(len(finite))})
    return out


def validate_cached(z, summary, meta, bundle, mean_vec, args):
    if summary.get('test_donor') != args.test_donor or summary.get('split_role') != 'test':
        raise ValueError('Prediction fold/split mismatch')
    if summary.get('mean_source') != args.mean_source:
        raise ValueError('Prediction mean-source mismatch')
    expected_decoder = str(args.custom_decoder_path) if args.decoder == 'custom' else args.decoder
    actual_decoder = str(summary.get('decoder') or '')
    if (actual_decoder.replace('\\', '/') != expected_decoder.replace('\\', '/')
            if args.decoder == 'custom' else actual_decoder != expected_decoder):
        raise ValueError('Prediction decoder mismatch')
    if summary.get('model_id', args.model_id) != args.model_id or summary.get('revision', args.revision) != args.revision:
        raise ValueError('Prediction model/revision mismatch')
    digest = sha256_file(args.bundle_dir/'op3_pseudobulk_bundle.npz')
    if summary.get('bundle_sha256') != digest:
        raise ValueError('Prediction bundle checksum mismatch')
    stage1_sha = summary.get('stage1_generations_sha256')
    if stage1_sha is not None:
        stage1_path = args.pred_dir/'stage1_generations.jsonl'
        if not stage1_path.is_file() or sha256_file(stage1_path) != stage1_sha:
            raise ValueError('Stage-1 generations checksum mismatch')
    if not np.array_equal(z['genes'].astype(str), bundle['genes'].astype(str)):
        raise ValueError('Prediction gene mismatch')
    ids = z['stratum_ids'].astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate prediction strata')
    lookup = meta.set_index('stratum_id')
    if not set(ids) <= set(lookup.index):
        raise ValueError('Unknown prediction strata')
    rows = lookup.loc[ids]
    if not (rows.donor_id == args.test_donor).all():
        raise ValueError('Predictions include other donors')
    ctrl = bundle['X_ctrl_unique'][rows.ctrl_idx.to_numpy(int)]
    truth = bundle['X_treat'][meta.set_index('stratum_id').index.get_indexer(ids)]
    base = np.maximum(0, ctrl + mean_vec)
    for key, expected in [('ctrl_expr', ctrl), ('true_expr', truth), ('baseline_expr', base)]:
        if z[key].shape != expected.shape or not np.allclose(z[key], expected, atol=1e-6, rtol=1e-6):
            raise ValueError('Prediction input mismatch: '+key)
    return {sid: i for i, sid in enumerate(ids)}


def run(args):
    if args.n_perms < 1 or args.n_boot < 1 or getattr(args, "n_uniform_perms", 200) < 1:
        raise ValueError('Positive permutation/bootstrap counts required')
    verified = verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, 'allow_unverified_bundle', False))
    bundle_path = args.bundle_dir/'op3_pseudobulk_bundle.npz'
    digest = verified.get(bundle_path.name) or sha256_file(bundle_path)
    if args.custom_decoder_path is not None:
        validate_fold_artifact_provenance(
            args.custom_decoder_path,
            'decoder',
            args.test_donor,
            digest,
            expected_revision=getattr(args, 'revision', None),
        )
    with np.load(bundle_path, allow_pickle=False) as f:
        bundle = dict(f)
    # Counts are mandatory: transformed-X legacy bundles cannot masquerade as raw/X.
    for key in ('X_ctrl_counts', 'X_treat_counts'):
        counts = bundle[key]
        if not np.isfinite(counts).all() or (counts < 0).any() or not np.allclose(counts, np.round(counts)):
            raise ValueError('Expected integer UMI pseudobulk counts: '+key)
    for expr, counts in [('X_ctrl_unique', 'X_ctrl_counts'), ('X_treat', 'X_treat_counts')]:
        c = bundle[counts].astype(float)
        normalized = np.log1p(c / np.maximum(c.sum(1, keepdims=True), 1) * 1543)
        if not np.allclose(bundle[expr], normalized, atol=2e-6):
            raise ValueError('Bundle does not use raw-count target-depth 1543 log1p normalization')
    meta = pd.read_csv(args.bundle_dir/'op3_pseudobulk_meta.csv')
    if meta.stratum_id.duplicated().any() or len(meta) != len(bundle['X_treat']):
        raise ValueError('Invalid bundle metadata alignment')
    train, test = split_masks(meta, args.test_donor, args.subset)
    tm, em = meta.loc[train].reset_index(drop=True), meta.loc[test].reset_index(drop=True)
    genes = bundle['genes'].astype(str).tolist()
    ctrl = bundle['X_ctrl_unique'][meta.ctrl_idx.to_numpy(int)]
    delta = bundle['X_treat'] - ctrl
    mean = delta[train].mean(0)
    ec, truth = ctrl[test], delta[test]
    base_delta = np.maximum(0, ec + mean) - ec
    idx = np.arange(len(genes)) if args.gene_scope == 'full_genome' else bundle['panel_idx_donor'+args.test_donor.split()[-1]].astype(int)
    if not len(idx) or len(np.unique(idx)) != len(idx) or (idx < 0).any() or (idx >= len(genes)).any():
        raise ValueError('Invalid scored gene set')
    paths = {name: np.flatnonzero(np.isin(np.asarray(genes)[idx], bundle[name+'_genes'])) for name in ('ifng', 'ifna')}
    def frame(pred, baseline=base_delta):
        return metric_frame(em, pred[:, idx], truth[:, idx], baseline[:, idx], paths)
    ridge, alpha = fit_ridge(tm, delta[train], ctrl[train], em, ec)
    baselines = {'Identity': np.zeros_like(truth), 'FoldLocal_MeanShift': base_delta, 'GroupedCV_Ridge': ridge}
    if args.subset == 'seen_drugs':
        baselines['SameDrug_TrainDonor_Mean'] = same_drug_mean(tm, delta[train], em)
    common = dict(test_donor=args.test_donor, subset=args.subset, gene_scope=args.gene_scope,
                  n_genes=len(idx), delta_units='natural_log', ridge_alpha=alpha)
    baseline_rows = [dict(common, condition=name, **summarize(frame(pred), args.n_boot, args.seed))
                     for name, pred in baselines.items()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(baseline_rows).to_csv(args.out_dir/'clean_baselines_summary.csv', index=False)
    print(pd.DataFrame(baseline_rows)[['condition', 'delta_natlog_pearson', 'delta_natlog_rmse']].to_string(index=False))
    if args.pred_dir is None:
        return {'baselines': baseline_rows, 'verdict': 'NOT_EVALUATED'}
    from src.cellgemma_client import load_pretrained_decoder, reconstruct_from_text
    if args.decoder == 'custom' and args.custom_decoder_path is None:
        raise ValueError('--custom-decoder-path required')
    decoder, shipped_mean = load_pretrained_decoder(args.custom_decoder_path if args.decoder == 'custom' else args.decoder,
                                                   is_local_dir=args.decoder == 'custom',
                                                   model_id=args.model_id, revision=args.revision)
    decoder = decoder.to(args.device).eval()
    mean_vec = mean if args.mean_source == 'fold_local' else np.array([shipped_mean.get(g, 0.) for g in genes], np.float32)
    baseline = np.maximum(0, ec + mean_vec)
    with np.load(args.pred_dir/'predictions.npz', allow_pickle=False) as f:
        saved = dict(f)
    summary = json.loads((args.pred_dir/'run_summary.json').read_text())
    lookup = validate_cached(saved, summary, meta, bundle, mean_vec, args)
    records = {}
    for line in (args.pred_dir/'stage1_generations.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line)
        if rec['stratum_id'] in records:
            raise ValueError('Duplicate Stage-1 cache record')
        records[rec['stratum_id']] = rec
    ids = em.stratum_id.tolist()
    if not set(ids) <= set(lookup) or not set(ids) <= set(records):
        raise ValueError('Incomplete requested subset; partial evaluation cannot pass gate')
    texts = [records[s]['stage1_text'] for s in ids]
    mappings = reassign_texts(em, texts, args.n_perms, args.seed,
                             [records[s].get('generated_tokens', len(records[s]['stage1_text'].split())) for s in ids])
    fixed_base = baseline - ec
    evaluation_cache = {}
    def evaluate(selected, parser_mode='first_wins', clamp=True):
        records_out = []
        for i, text in enumerate(selected):
            key = (i, text, parser_mode, clamp)
            if key not in evaluation_cache:
                pred = reconstruct_from_text(text, genes, ec[i], baseline[i], decoder,
                    device=args.device, parser_mode=parser_mode, clamp_nonneg=clamp)[0] - ec[i]
                rec = metric_frame(em.iloc[[i]], pred[None, idx], truth[i:i+1, idx],
                                   fixed_base[i:i+1, idx], paths).iloc[0].to_dict()
                rec.update(intrinsic_metrics(text, genes,
                    bundle['X_treat'][np.flatnonzero(test)[i]]-baseline[i], idx))
                evaluation_cache[key] = rec
            records_out.append(evaluation_cache[key])
        return pd.DataFrame(records_out)
    matched = evaluate(texts)
    hf = evaluate(texts, 'hf_reference', True)
    hf_noclamp = evaluate(texts, 'hf_reference', False)
    mean_only = evaluate([''] * len(texts))
    permutations = [evaluate([texts[j] for j in mapping]) for mapping in mappings]
    # Average metrics, NOT expression vectors, over null assignments before inference.
    def average_frames(items):
        cat = pd.concat(items, keys=range(len(items)))
        num_cols = [c for c in cat.select_dtypes(include=[np.number]).columns]
        grp = cat.groupby(level=1)[num_cols]
        out = grp.agg(_mean_strict_na)
        out['sm_name'] = em.sm_name.to_numpy()
        out['stage1_sign_accuracy_conditional_on_emission'] = cat.groupby(level=1)['stage1_sign_accuracy'].mean()
        n_finite_perms = cat.groupby(level=1)['stage1_sign_accuracy'].count().to_numpy(int)
        return out, n_finite_perms
    reassigned, reassigned_n_finite_perms = average_frames(permutations)
    n_uniform = getattr(args, 'n_uniform_perms', 200)
    uniform_maps = uniform_reassignments(em, n_uniform, args.seed)
    uniform_frames = [evaluate([texts[j] for j in m]) for m in uniform_maps]
    uniform, uniform_n_finite_perms = average_frames(uniform_frames)
    stability_maps = uniform_reassignments(em, n_uniform, args.seed+1000)
    stability, _ = average_frames([evaluate([texts[j] for j in m]) for m in stability_maps])
    stability_diff = abs(float(uniform.groupby('sm_name').delta_natlog_pearson.mean().mean()) -
                         float(stability.groupby('sm_name').delta_natlog_pearson.mean().mean()))
    frames = {'Matched_first_wins': matched, 'Matched_hf_reference': hf,
              'Matched_hf_reference_noclamp': hf_noclamp,
              'Reassigned_first_wins': reassigned,
              'Reassigned_uniform_first_wins': uniform, 'MeanShift': mean_only}
    rows = [dict(common, condition=k, **summarize(v, args.n_boot, args.seed)) for k, v in frames.items()]
    by_name = {r['condition']: r for r in rows}
    for name, comparator, perms in [('Matched_minus_Reassigned', reassigned, permutations),
                                   ('Matched_minus_Reassigned_uniform', uniform, uniform_frames),
                                   ('Matched_minus_MeanShift', mean_only, None)]:
        rec = dict(common, condition=name, **paired_summary(matched, comparator, args.n_boot, args.seed))
        if perms is not None:
            rec.update(null_pathways(perms, args.n_boot, args.seed, matched))
            prefix = 'matched_minus_reassigned_uniform_pearson' if 'uniform' in name else 'matched_minus_reassigned_pearson'
            for suffix in ('', '_ci95_lo', '_ci95_hi'):
                rec[prefix+suffix] = rec['delta_natlog_pearson'+suffix]
        rows.append(rec)
        by_name[name] = rec
    by_name['Reassigned_first_wins'].update(null_pathways(permutations, args.n_boot, args.seed))
    by_name['Reassigned_uniform_first_wins'].update(null_pathways(uniform_frames, args.n_boot, args.seed))
    def gate(contrast_name, null_name):
        lo = by_name[contrast_name]['delta_natlog_pearson_ci95_lo']
        m_sign = by_name['Matched_first_wins']['stage1_sign_accuracy']
        n_sign = by_name[null_name]['stage1_sign_accuracy']
        return ('SIGNAL_CONFIRMED'
                if np.isfinite(lo) and np.isfinite(m_sign) and np.isfinite(n_sign) and lo > 0 and m_sign > n_sign
                else 'NO_DRUG_SPECIFIC_STAGE1_SIGNAL')
    verdict = gate('Matched_minus_Reassigned', 'Reassigned_first_wins')
    verdict_uniform = gate('Matched_minus_Reassigned_uniform', 'Reassigned_uniform_first_wins')
    paired = em.reindex(columns=['stratum_id', 'donor_id', 'plate_name', 'sm_name', 'cell_type', 'ctrl_idx', 'is_seen_drug']).copy()
    for prefix, f, metrics in [
        ('matched', matched, ['pearson', 'spearman', 'rmse']),
        ('reassigned_mean', reassigned, ['pearson', 'rmse']),
        ('reassigned_uniform_mean', uniform, ['pearson', 'rmse']),
        ('meanshift', mean_only, ['pearson', 'rmse']),
        ('fold_local_meanshift', frame(base_delta), ['pearson', 'rmse']),
        ('ridge', frame(ridge), ['pearson', 'rmse'])]:
        for metric in metrics:
            paired[prefix+'_'+metric] = f['delta_natlog_'+metric].to_numpy()
    for col, f, source in [('stage1_n_emitted', matched, 'stage1_n_emitted'),
        ('stage1_sign_acc', matched, 'stage1_sign_accuracy'),
        ('stage1_reassigned_sign_acc', reassigned, 'stage1_sign_accuracy'),
        ('stage1_uniform_sign_acc', uniform, 'stage1_sign_accuracy')]:
        paired[col] = f[source].to_numpy()
    for name in ('ifng', 'ifna'):
        paired['matched_'+name+'_delta'] = matched[name+'_pred'].to_numpy()
        paired['true_'+name+'_delta'] = matched[name+'_true'].to_numpy()
    paired['stage1_top100_signed_recall'] = matched['stage1_true_top100_recall'].to_numpy()
    paired['stage1_emitted_fraction'] = matched['stage1_emitted_gene_frac'].to_numpy()
    paired['stage1_reassigned_sign_acc_n_finite_perms'] = reassigned_n_finite_perms
    paired['stage1_uniform_sign_acc_n_finite_perms'] = uniform_n_finite_perms
    atomic_write_text(args.out_dir/'per_stratum_paired_metrics.csv', paired.to_csv(index=False))
    eligible = (args.subset == 'unseen_drugs' and getattr(args, 'gene_scope', 'full_genome') == 'full_genome'
                and em.sm_name.nunique() == 28 and args.n_perms >= 20 and n_uniform >= 200 and args.n_boot >= 1000)
    uniform_diag = reassignment_diagnostics(em, uniform_maps)
    uniform_diag['conditional_on_approx_length_match'] = False
    output = dict(test_donor=args.test_donor, gene_scope=getattr(args, 'gene_scope', 'full_genome'), bundle_sha256=digest,
                  verdict=verdict, verdict_uniform_sensitivity=verdict_uniform,
                  uniform_sensitivity_disagrees=(verdict != verdict_uniform),
                  n_uniform_perms=n_uniform, uniform_seed_stability_abs_diff=stability_diff,
                  uniform_reassignment_diagnostics=uniform_diag,
                  uniform_assignment_indices=uniform_maps.tolist(), mandatory_unseen_gate_eligible=eligible,
                  n_perms=args.n_perms, n_boot=args.n_boot, seed=args.seed,
                  mean_source=args.mean_source, decoder=str(args.custom_decoder_path or args.decoder),
                  bootstrap_note='Paired drug clusters; conditional on fixed generated texts and seeded reassignments.',
                  assignment_indices=mappings.tolist(), stratum_ids=ids, conditions=rows, baselines=baseline_rows,
                  **reassignment_diagnostics(em, mappings))
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return None if isinstance(obj, float) and not np.isfinite(obj) else obj
    for row in rows:
        row.update(reassignment_diagnostics(em, mappings))
        row.update(n_uniform_perms=n_uniform, uniform_seed_stability_abs_diff=stability_diff,
                   verdict_uniform_sensitivity=verdict_uniform)
        if row['condition'].startswith('Matched_hf_reference'):
            row['parser_mode'] = 'hf_reference'
            row['clamp_nonneg'] = row['condition'] != 'Matched_hf_reference_noclamp'
    atomic_write_text(args.out_dir/'causal_control_summary.csv', pd.DataFrame(rows).to_csv(index=False))
    atomic_write_text(args.out_dir/'causal_control_summary.json', json.dumps(clean(output), indent=2, allow_nan=False))
    print(pd.DataFrame(rows)[['condition', 'delta_natlog_pearson', 'delta_natlog_pearson_ci95_lo',
                              'delta_natlog_pearson_ci95_hi', 'stage1_sign_accuracy']].to_string(index=False))
    print('STAGE-1 CAUSAL GATE VERDICT:', verdict)
    if not eligible:
        print('Diagnostic only: mandatory gate needs 28 unseen drugs, >=20 permutations, >=1000 bootstraps.')
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-dir', type=Path, default=ROOT/'data/op3_raw_pc_pseudobulk')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--test-donor', required=True, choices=['Donor 1', 'Donor 2', 'Donor 3'])
    ap.add_argument('--subset', choices=['unseen_drugs', 'seen_drugs', 'all_drugs'], default='unseen_drugs')
    ap.add_argument('--gene-scope', choices=['full_genome', 'locked_panel'], default='full_genome')
    ap.add_argument('--pred-dir', type=Path)
    ap.add_argument('--decoder', default='tahoe')
    ap.add_argument('--custom-decoder-path', type=Path)
    ap.add_argument('--mean-source', choices=['fold_local', 'decoder_pretrained'], default='fold_local')
    ap.add_argument('--model-id', default='google/cellgemma-e4b')
    ap.add_argument('--revision')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n-uniform-perms', type=int, default=200)
    ap.add_argument('--n-perms', type=int, default=20)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--allow-unverified-bundle', action='store_true')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
