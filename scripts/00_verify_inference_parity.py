"""GPU gate: actual manual cached generation versus fresh uncached greedy forwards."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cellgemma_client import (MODEL_ID, atomic_write_text, build_prompt,
    build_small_molecule_perturbation_text, format_gemma4_turn,
    generate_residual_texts_batch, load_cellgemma_model,
    resolve_lora_adapter_dir, sha256_directory, sha256_file,
    verify_bundle_checksums)


def pick_prompts(bundle_dir, tokenizer):
    bundle = np.load(bundle_dir / "op3_pseudobulk_bundle.npz", allow_pickle=False)
    meta = pd.read_csv(bundle_dir / "op3_pseudobulk_meta.csv")
    genes = [str(g).upper() for g in bundle["genes"]]
    # A fold-local mean is sufficient for this inference mechanics gate.
    train = (meta.donor_id != "Donor 1") & meta.is_seen_drug
    idx = np.flatnonzero(train)
    mean = (bundle["X_treat"][idx] - bundle["X_ctrl_unique"][meta.loc[train, "ctrl_idx"].to_numpy(int)]).mean(0)
    selected, lengths = [], []
    for _, row in meta.iterrows():
        ctrl = bundle["X_ctrl_unique"][int(row.ctrl_idx)]
        pert = build_small_molecule_perturbation_text(str(row.sm_name), str(row.SMILES), float(row.dose_uM) if pd.notna(row.dose_uM) else None)
        prompt = build_prompt(pert, genes, ctrl, np.maximum(0, ctrl + mean))
        length = len(tokenizer(format_gemma4_turn(prompt), add_special_tokens=False)["input_ids"])
        if not selected or (length != lengths[0] and len(prompt) != len(selected[0])):
            selected.append(prompt)
            lengths.append(length)
        if len(selected) == 2:
            return selected, lengths
    raise ValueError("Could not find two unequal-length OP3 prompts")


@torch.no_grad()
def verify(model, tokenizer, prompts, n_steps):
    reference = []
    for prompt in prompts:
        seq = tokenizer(format_gemma4_turn(prompt), return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        steps = []
        for _ in range(n_steps):
            out = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
            logits = out.logits[:, -1, :].detach().float().cpu()
            token = logits.argmax(-1).item()
            steps.append((token, logits[0]))
            seq = torch.cat((seq, torch.tensor([[token]], device=seq.device)), dim=1)
            del out
        reference.append(steps)
    results = []
    for indices in ([0], [1], [0, 1]):
        observed = []
        def capture(_module, _args, out):
            observed.append(out.logits[:, -1, :].detach().float().cpu())
        handle = model.register_forward_hook(capture)
        try:
            _, metadata = generate_residual_texts_batch(model, tokenizer, [prompts[i] for i in indices], temperature=0.0, max_new_tokens=n_steps, return_token_ids=True)
        finally:
            handle.remove()
        for bi, pi in enumerate(indices):
            expected = [x[0] for x in reference[pi]]
            actual = [int(step[bi].argmax()) for step in observed]
            emitted = metadata[bi]["generated_token_ids"]
            # Include the stop token when checking the actual sampler output; the public
            # client deliberately excludes it from generated_token_ids.
            sampled = emitted + ([metadata[bi]["stop_token_id"]] if metadata[bi]["stop_token_id"] is not None else [])
            sampled_matches = sampled == expected[:len(sampled)] and (metadata[bi]["stopped_by_eos"] or len(sampled) == n_steps)
            diagnostics = {}
            for step in sorted({0, n_steps - 1}):
                if step < len(observed):
                    ref = reference[pi][step][1]
                    got = observed[step][bi]
                    diagnostics[str(step)] = {"reference_top1_logit": float(ref.max()), "cached_top1_logit": float(got.max()), "max_abs_logit_diff": float((got-ref).abs().max())}
            results.append({"batch_size": len(indices), "prompt_index": pi, "passed": actual == expected and sampled_matches, "reference_token_ids": expected, "cached_token_ids": actual, "generated_token_ids": metadata[bi]["generated_token_ids"], "logits": diagnostics})
    return {"passed": all(r["passed"] for r in results), "checks": results}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, default=ROOT / "data/op3_raw_pc_pseudobulk")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision")
    ap.add_argument("--n-steps", type=int, default=8)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--lora-adapter", type=Path)
    ap.add_argument("--allow-unverified-bundle", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    if args.n_steps < 1:
        ap.error("--n-steps must be positive")
    verify_bundle_checksums(args.bundle_dir, require_manifest=not args.allow_unverified_bundle)
    bundle_sha = sha256_file(args.bundle_dir / "op3_pseudobulk_bundle.npz")
    resolved_adapter = resolve_lora_adapter_dir(args.lora_adapter)
    adapter_sha = sha256_directory(resolved_adapter)
    model, tokenizer = load_cellgemma_model(args.model_id, revision=args.revision, load_in_4bit=args.load_in_4bit, lora_adapter=resolved_adapter, require_cuda=True)
    model.eval()
    prompts, lengths = pick_prompts(args.bundle_dir, tokenizer)
    result = verify(model, tokenizer, prompts, args.n_steps)
    result.update(
        prompt_token_lengths=lengths,
        revision=args.revision,
        load_in_4bit=args.load_in_4bit,
        lora_adapter=str(resolved_adapter) if resolved_adapter else None,
        lora_adapter_sha256=adapter_sha,
        bundle_sha256=bundle_sha,
    )
    atomic_write_text(args.out_json, json.dumps(result, indent=2))
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
