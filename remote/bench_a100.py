"""Print every single line of generate_residual_texts_batch on bs=16 to catch the exact abort line."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.cellgemma_client import (
    build_prompt, build_small_molecule_perturbation_text, format_gemma4_turn,
    load_cellgemma_model, _sample_next_token, _get_eos_ids
)

b = np.load("data/op3_raw_pc_pseudobulk/op3_pseudobulk_bundle.npz", allow_pickle=False)
meta = pd.read_csv("data/op3_raw_pc_pseudobulk/op3_pseudobulk_meta.csv")
genes = [str(g).upper() for g in b["genes"].tolist()]
fmd = json.loads(Path("data/op3_raw_pc_pseudobulk/fold_mean_deltas.json").read_text())["Donor 1"]
mv = np.array([fmd[g] for g in genes], dtype=np.float32)

d1 = meta[(meta["donor_id"] == "Donor 1") & (~meta["is_seen_drug"])].iloc[:16]
prompts = [format_gemma4_turn(build_prompt(
    build_small_molecule_perturbation_text(str(r["sm_name"]), str(r["SMILES"]), float(r["dose_uM"])),
    genes, b["X_ctrl_unique"][int(r["ctrl_idx"])].astype(np.float32),
    np.maximum(0.0, b["X_ctrl_unique"][int(r["ctrl_idx"])].astype(np.float32) + mv)
)) for _, r in d1.iterrows()]

model, tok = load_cellgemma_model(require_cuda=True, attn_implementation="sdpa")
tok.padding_side = "left"
inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
print("A. tokenized shape:", inp["input_ids"].shape, flush=True)
with torch.no_grad():
    print("B. running prefill...", flush=True)
    out = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], use_cache=True, logits_to_keep=1)
    print("C. prefill OK! logits:", out.logits.shape, flush=True)
    cache = out.past_key_values
    print("D. calling _sample_next_token...", flush=True)
    nxt = _sample_next_token(out.logits[:, -1, :], temperature=0.7)
    print("E. sample OK! nxt:", nxt.squeeze(-1).tolist()[:5], flush=True)
    am = inp["attention_mask"]
    print("F. running step 0 decode...", flush=True)
    am = torch.cat([am, torch.ones((16, 1), dtype=am.dtype, device=am.device)], dim=1)
    out2 = model(input_ids=nxt, attention_mask=am, cache=cache, use_cache=True, logits_to_keep=1)
    print("G. step 0 decode OK!", flush=True)
    nxt2 = _sample_next_token(out2.logits[:, -1, :], temperature=0.7)
    print("H. step 0 sample OK!", nxt2.squeeze(-1).tolist()[:5], flush=True)
    t0 = time.time()
    cache = out2.past_key_values
    nxt = nxt2
    for s in range(1, 64):
        am = torch.cat([am, torch.ones((16, 1), dtype=am.dtype, device=am.device)], dim=1)
        out2 = model(input_ids=nxt, attention_mask=am, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out2.past_key_values
        nxt = _sample_next_token(out2.logits[:, -1, :], temperature=0.7)
    print(f"I. ALL 64 STEPS OK in {time.time()-t0:.2f}s ({16*63/(time.time()-t0):.1f} tok/s)!", flush=True)
