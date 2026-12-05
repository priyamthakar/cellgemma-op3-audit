"""Leak-free pseudobulk audit; uncertainty resamples drugs, preserving paired contrasts."""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _safe_pearson(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denom) if denom > 1e-12 else float("nan")


def _safe_spearman(a, b):
    return _safe_pearson(rankdata(a), rankdata(b))


def _drug_bootstrap_ci(df, col, n_boot=1000, seed=42):
    g = df.groupby('sm_name')[col].mean().to_numpy(float)
    if not len(g):
        return dict(mean=np.nan, ci95_lo=np.nan, ci95_hi=np.nan, n_drugs=0)
    idx = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    lo, hi = np.quantile(g[idx].mean(1), [.025, .975])
    return dict(mean=float(g.mean()), ci95_lo=float(lo), ci95_hi=float(hi), n_drugs=len(g))


def seen_mask(meta):
    return meta.is_seen_drug.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False}).fillna(False).to_numpy(bool)


def validate_predictions(z, summary, meta, genes, allow_partial=False):
    if summary.get('split_role') != 'test':
        raise ValueError('Audit requires split_role == test')
    ids = z['stratum_ids'].astype(str)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate stratum_ids')
    expected = set(meta.loc[meta.donor_id == summary['test_donor'], 'stratum_id'].astype(str))
    if set(ids)-expected:
        raise ValueError('Unexpected strata outside test fold')
    if not expected or not len(ids):
        raise ValueError('Empty test fold or predictions')
    if set(ids) != expected:
        if not allow_partial:
            raise ValueError('Missing test-fold strata; use --allow-partial for smoke runs')
        warnings.warn('Partial test-fold coverage (smoke run)', stacklevel=2)
    if not np.array_equal(z['genes'].astype(str), np.asarray(genes).astype(str)):
        raise ValueError('Prediction gene order mismatch against bundle')
    for key in ('ctrl_expr', 'true_expr', 'baseline_expr', 'pred_expr', 'pred_lfc', 'true_lfc'):
        a = z[key]
        if a.shape != (len(ids), len(genes)) or not np.isfinite(a).all():
            raise ValueError(f'Invalid shape or nonfinite values: {key}')
    for key in ('n_up_parsed', 'n_down_parsed', 'frac_non_zero_residuals'):
        if z[key].shape != (len(ids),) or not np.isfinite(z[key]).all():
            raise ValueError(f'Invalid per-stratum array: {key}')


def pathway_stats(drugs):
    result = {}
    for name in ('ifng', 'ifna'):
        t, p = drugs[name+'_mean_true'].to_numpy(), drugs[name+'_mean_pred'].to_numpy()
        if not np.isfinite(t).all() or not np.isfinite(p).all():
            continue
        result[name+'_pathway_pearson'] = _safe_pearson(p, t)
        result[name+'_pathway_spearman'] = _safe_spearman(p, t)
        for tail, q in [('upper', .9), ('lower', .1)]:
            threshold = float(np.quantile(t, q))
            mask = t > threshold if tail == 'upper' else t < threshold
            result[f'{name}_{tail}_threshold'] = threshold
            result[f'{name}_{tail}_n_drugs'] = int(mask.sum())
            result[f'{name}_{tail}_signed_error'] = float((p-t)[mask].mean()) if mask.any() else np.nan
    return result


def summarize(df, pred, true, n_boot=1000, seed=42):
    drugs = df.groupby('sm_name', sort=True).mean(numeric_only=True)
    linear = ['delta_pearson', 'delta_spearman', 'delta_rmse', 'delta_rmse_id',
              'delta_rmse_mean_shift', 'meanshift_pearson', 'residual_lift_pearson',
              'residual_lift_rmse', 'std_ratio', 'mean_up_parsed', 'mean_down_parsed',
              'mean_frac_non_zero_residuals']
    out = {k: float(drugs[k].mean()) for k in linear}
    out.update(pathway_stats(drugs))
    # Equal-drug weights for across-stratum variance: each stratum has 1/(D*n_drug) weight.
    groups = [np.flatnonzero(df.sm_name.to_numpy() == d) for d in drugs.index]
    pm = np.stack([pred[g].mean(0) for g in groups]).astype(float)
    tm = np.stack([true[g].mean(0) for g in groups]).astype(float)
    p2 = np.stack([(pred[g].astype(float)**2).mean(0) for g in groups])
    t2 = np.stack([(true[g].astype(float)**2).mean(0) for g in groups])
    def contraction(idx):
        return float(np.mean(p2[idx].mean(0)-pm[idx].mean(0)**2 < t2[idx].mean(0)-tm[idx].mean(0)**2))
    out['frac_var_contracted_across_strata'] = contraction(np.arange(len(groups)))
    boot = {k: [] for k in out}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.integers(len(drugs), size=len(drugs))
        sample = drugs.iloc[idx]
        vals = {k: float(sample[k].mean()) for k in linear}
        vals.update(pathway_stats(sample))
        vals['frac_var_contracted_across_strata'] = contraction(idx)
        for k, v in vals.items():
            boot[k].append(v)
    for k, values in boot.items():
        finite = np.asarray(values)[np.isfinite(values)]
        lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        out[k+'_ci95_lo'], out[k+'_ci95_hi'] = float(lo), float(hi)
    return out, drugs.reset_index()


def evaluate_prediction_dir(pred_dir, meta_df, ifng_idx=None, ifna_idx=None, n_boot=1000,
                            *, bundle=None, allow_partial=False, details=None):
    pred_dir = Path(pred_dir)
    with np.load(pred_dir/'predictions.npz', allow_pickle=False) as f:
        z = dict(f)
    summary = json.loads((pred_dir/'run_summary.json').read_text())
    if bundle is None:
        raise ValueError('Bundle is required for gene order validation')
    genes = bundle['genes'].astype(str)
    validate_predictions(z, summary, meta_df, genes, allow_partial)
    lookup = meta_df.set_index('stratum_id').loc[z['stratum_ids'].astype(str)].reset_index()
    donor_num = str(summary['test_donor']).split()[-1]
    scopes = {'full_genome': np.arange(len(genes))}
    panel_key = 'panel_idx_donor'+donor_num
    if panel_key in bundle:
        scopes['locked_panel_pseudobulk'] = np.asarray(bundle[panel_key], dtype=int)
    else:
        warnings.warn('Older bundle lacks locked panel; reporting full_genome only', stacklevel=2)
    rows = []
    for scope, idx in scopes.items():
        if len(idx) == 0 or len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= len(genes)):
            raise ValueError('Invalid locked panel indices')
        paths = {}
        for name, supplied in [('ifng', ifng_idx), ('ifna', ifna_idx)]:
            members = set(map(str.upper, bundle[name+'_genes'].astype(str)))
            paths[name] = np.flatnonzero(np.isin(np.char.upper(genes[idx]), list(members)))
        p, t = z['pred_lfc'][:, idx], z['true_lfc'][:, idx]
        b = (z['baseline_expr']-z['ctrl_expr'])[:, idx]
        records = []
        for i, m in lookup.iterrows():
            rec = dict(stratum_id=m.stratum_id, sm_name=m.sm_name, cell_type=m.cell_type,
                       is_seen_drug=bool(seen_mask(lookup)[i]))
            rec.update(delta_pearson=_safe_pearson(p[i], t[i]), delta_spearman=_safe_spearman(p[i], t[i]),
                       delta_rmse=float(np.sqrt(np.mean((p[i]-t[i])**2))),
                       delta_rmse_id=float(np.sqrt(np.mean(t[i]**2))),
                       delta_rmse_mean_shift=float(np.sqrt(np.mean((b[i]-t[i])**2))),
                       meanshift_pearson=_safe_pearson(b[i], t[i]),
                       std_ratio=float(p[i].std()/max(t[i].std(), 1e-12)),
                       mean_up_parsed=float(z['n_up_parsed'][i]), mean_down_parsed=float(z['n_down_parsed'][i]),
                       mean_frac_non_zero_residuals=float(z['frac_non_zero_residuals'][i]))
            rec['residual_lift_pearson'] = rec['delta_pearson']-rec['meanshift_pearson']
            rec['residual_lift_rmse'] = rec['delta_rmse_mean_shift']-rec['delta_rmse']
            for name, g in paths.items():
                rec[name+'_mean_true'] = float(t[i, g].mean()) if len(g) else np.nan
                rec[name+'_mean_pred'] = float(p[i, g].mean()) if len(g) else np.nan
            records.append(rec)
        df = pd.DataFrame(records)
        common = dict(run_name=pred_dir.name, test_donor=summary['test_donor'], decoder=summary.get('decoder'),
                      gene_scope=scope, estimand_note='pseudobulk_equal_drug',
                      variance_note='equal-drug-weighted across-stratum pseudobulk variance; not single-cell variance')
        if details is not None:
            details['strata'].append(df.assign(**common))
        for subset, mask in [('all_drugs', np.ones(len(df), bool)), ('seen_drugs', df.is_seen_drug.to_numpy()), ('unseen_drugs', ~df.is_seen_drug.to_numpy())]:
            if not mask.any():
                continue
            values, drugs = summarize(df.loc[mask].reset_index(drop=True), p[mask], t[mask], n_boot)
            rows.append(dict(common, subset=subset, n_strata=int(mask.sum()), n_genes=len(idx), n_drugs=len(drugs), **values))
            if details is not None:
                details['drugs'].append(drugs.assign(**common, subset=subset))
    return rows


def extract_baseline_rows(path):
    data = json.loads(Path(path).read_text())
    rows = []
    for key, value in data.get('donor_results', {}).items():
        if not isinstance(value, dict):
            continue
        parts = key.split('|')
        row = dict(value)
        for field, v in zip(['test_donor', 'subset', 'model', 'seed'], parts):
            row.setdefault(field, v)
        row['test_donor'] = row.pop('donor', row.get('test_donor'))
        row.update(estimand_note='single_cell_2draw_panel', gene_scope='locked_panel_single_cell', source_summary=Path(path).name)
        rows.append(row)
    for donor, subsets in data.get('op3_all3donors', {}).get('donors', {}).items():
        for subset, models in subsets.items():
            for model, metrics in models.items():
                rows.append(dict(metrics, test_donor=donor, subset=subset, model=model,
                                 estimand_note='single_cell_2draw_panel', gene_scope='locked_panel_single_cell',
                                 source_summary=Path(path).name))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-dir', type=Path, required=True)
    ap.add_argument('--pred-dirs', type=Path, nargs='+', required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--baseline-summary', type=Path)
    ap.add_argument('--chemcpa-summary', type=Path)
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    if args.n_boot < 1:
        ap.error('--n-boot must be positive')
    bundle = np.load(args.bundle_dir/'op3_pseudobulk_bundle.npz', allow_pickle=False)
    meta = pd.read_csv(args.bundle_dir/'op3_pseudobulk_meta.csv')
    details = dict(strata=[], drugs=[])
    rows = []
    for path in args.pred_dirs:
        rows.extend(evaluate_prediction_dir(path, meta, bundle=bundle, n_boot=args.n_boot, allow_partial=args.allow_partial, details=details))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir/'audit_summary.csv', index=False)
    def clean(x):
        if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list): return [clean(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x): return None
        return x
    (args.out_dir/'audit_summary.json').write_text(json.dumps(clean(rows), indent=2, allow_nan=False))
    for key, filename in [('strata', 'per_stratum_metrics.csv'), ('drugs', 'per_drug_metrics.csv')]:
        pd.concat(details[key], ignore_index=True).to_csv(args.out_dir/filename, index=False)
    bases = [extract_baseline_rows(p) for p in (args.baseline_summary, args.chemcpa_summary) if p]
    if bases:
        pd.concat(bases, ignore_index=True).to_csv(args.out_dir/'baseline_comparison.csv', index=False)
    print(pd.DataFrame(rows)[['run_name', 'test_donor', 'gene_scope', 'subset', 'delta_pearson', 'residual_lift_pearson']].to_string(index=False))

if __name__ == '__main__':
    main()
