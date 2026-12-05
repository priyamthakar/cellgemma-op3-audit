"""Fail-closed A100 readiness checks. No model download or training is performed."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify_bundle_checksums(bundle_dir):
    bundle_dir = Path(bundle_dir).resolve()
    checksums = json.loads((bundle_dir/'bundle_checksums.json').read_text())
    required = {'op3_pseudobulk_bundle.npz', 'op3_pseudobulk_meta.csv', 'fold_mean_deltas.json', 'normalization_audit.json', 'panel_genes.json'}
    if not required.issubset(checksums):
        raise ValueError('Checksum manifest missing required bundle files')
    result = {}
    for name, expected in checksums.items():
        path = (bundle_dir/name).resolve()
        if path.parent != bundle_dir:
            raise ValueError('Checksum filename escapes bundle directory')
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f'SHA-256 mismatch: {name}')
        result[name] = actual
    return result


def run_checks(bundle_dir, min_disk_gb=35, min_vram_gb=35):
    checks = []
    def check(name, fn):
        try:
            details = fn()
            checks.append(dict(check=name, passed=True, details=details))
        except Exception as exc:
            checks.append(dict(check=name, passed=False, details=f'{type(exc).__name__}: {exc}'))
    def disk():
        free = shutil.disk_usage(ROOT).free/1024**3
        if free < min_disk_gb:
            raise RuntimeError(f'{free:.1f} GiB free; need >= {min_disk_gb}')
        return dict(free_gb=free)
    def gpu():
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        prop = torch.cuda.get_device_properties(0)
        vram = prop.total_memory/1024**3
        bf16 = torch.cuda.is_bf16_supported()
        if vram < min_vram_gb or not bf16:
            raise RuntimeError(f'{prop.name}, {vram:.1f} GiB, BF16={bf16}')
        return dict(name=prop.name, vram_gb=vram, bf16=bf16)
    def gemma():
        from transformers import Gemma4ForCausalLM
        return Gemma4ForCausalLM.__name__
    def hf():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            'google/cellgemma-e4b',
            'config.json',
            revision='6212145e0131d3744171739ea5232afc6aaa7c76',
            force_download=True,
        )
        config = json.loads(Path(path).read_text())
        return dict(repo='google/cellgemma-e4b', model_type=config.get('model_type'))
    def decoder():
        import torch
        sys.path.insert(0, str(ROOT))
        from src.cellgemma_client import ExpressionDecoder
        torch.manual_seed(42)
        model = ExpressionDecoder()
        features = torch.randn(8, 12)
        ctrl = torch.ones(8)
        output = model(features, ctrl)
        loss = output.square().mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        if not torch.isfinite(output).all() or not all(g is not None and torch.isfinite(g).all() for g in grads):
            raise RuntimeError('Nonfinite decoder outputs/gradients')
        return dict(loss=float(loss.detach()), device='cpu')
    check('gpu', gpu)
    check('disk', disk)
    for package in ['torch', 'transformers', 'peft', 'bitsandbytes', 'safetensors']:
        check('package:'+package, lambda p=package: importlib.metadata.version(p))
    check('Gemma4ForCausalLM', gemma)
    check('bundle_integrity', lambda: verify_bundle_checksums(bundle_dir))
    check('HF_reachability', hf)
    check('ExpressionDecoder_forward_backward', decoder)
    return dict(status='GO' if all(c['passed'] for c in checks) else 'NO-GO', checks=checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-dir', type=Path, default=ROOT/'data/op3_raw_pc_pseudobulk')
    args = ap.parse_args()
    report = run_checks(args.bundle_dir)
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'GO' else 1

if __name__ == '__main__':
    raise SystemExit(main())
