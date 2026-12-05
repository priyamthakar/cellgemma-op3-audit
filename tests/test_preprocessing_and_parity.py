"""CPU tests for raw UMI validation, KV-cache generation, and inference parity gate."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _load("scripts/00_prepare_op3_pseudobulk.py")
parity = _load("scripts/00_verify_inference_parity.py")
client = _load("src/cellgemma_client.py")


class _MockRaw:
    def __init__(self, mat):
        self.X = mat
        self.n_vars = mat.shape[1]


class _MockAnnData:
    def __init__(self, mat):
        self.raw = _MockRaw(mat)


def test_sum_rows_raw_validates_nonnegative_finite_integers():
    mat = sp.csr_matrix(np.array([[1, 2, 0], [3, 4, 5], [0, 1, 2]], dtype=np.float32))
    out = prep._sum_rows_raw(_MockAnnData(mat), np.array([2, 0]), col_indices=np.array([0, 2]), batch_size=1)
    np.testing.assert_allclose(out, [1.0, 2.0])

    for bad, msg in [
        (np.array([[1.0, -1.0]]), "negative"),
        (np.array([[1.0, np.nan]]), "non-finite"),
        (np.array([[1.0, np.inf]]), "non-finite"),
        (np.array([[1.0, 1.25]]), "non-integer"),
    ]:
        with pytest.raises(ValueError, match=msg):
            prep._sum_rows_raw(_MockAnnData(bad), np.array([0]))


class _Encoding(dict):
    def to(self, _device):
        return self


class _MockTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.eos_token_id = 2
        self._eot_id = 3
        self.padding_side = "left"
        self._tok = {"<turn|>": self._eot_id}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok.get(tok, self.unk_token_id)

    def _encode_one(self, text: str):
        ids = []
        for c in text:
            if c == "Z":
                ids.append(20)
            elif c == "Y":
                ids.append(21)
            else:
                ids.append(4 + (ord(c) % 10))
        return ids

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        seqs = [self._encode_one(t) for t in batch]
        max_len = max(len(s) for s in seqs)
        padded, masks = [], []
        for s in seqs:
            pad_n = (max_len - len(s)) if padding else 0
            padded.append(([self.pad_token_id] * pad_n) + s)
            masks.append(([0] * pad_n) + ([1] * len(s)))
        if return_tensors == "pt":
            return _Encoding(
                input_ids=torch.tensor(padded, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )
        return {"input_ids": padded[0] if single else padded, "attention_mask": masks[0] if single else masks}

    def decode(self, ids, skip_special_tokens=True) -> str:
        special = {self.pad_token_id, self.unk_token_id, self.eos_token_id, self._eot_id}
        kept = [str(i) for i in ids if not (skip_special_tokens and i in special)]
        return " ".join(f"+G{k}" for k in kept)


def test_generate_residual_texts_batch_stop_reasons_and_context_guard():
    tok = _MockTokenizer()

    class _PosMockLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(max_position_embeddings=80)

        def forward(self, input_ids, attention_mask=None, use_cache=False, cache=None, past_key_values=None, logits_to_keep=None):
            bs = input_ids.shape[0]
            state = cache if cache is not None else past_key_values
            if state is None:
                tags = ["Z" if 20 in input_ids[b].tolist() else "Y" for b in range(bs)]
                step = 0
            else:
                tags, step = state
            logits = torch.full((bs, 1, 32), -20.0, dtype=torch.float32)
            for b, tag in enumerate(tags):
                seq = [22, 23, 3] if tag == "Z" else [24, 2, 25]
                logits[b, 0, seq[min(step, len(seq) - 1)]] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=(tags, step + 1) if use_cache else None)

    lm = _PosMockLM()
    texts, metas = client.generate_residual_texts_batch(
        lm, tok, ["ZZZ", "YYYYYYYY"], temperature=0.0, max_new_tokens=4, return_token_ids=True,
    )
    assert len(texts) == 2
    assert metas[0]["generated_token_ids"] == [22, 23] and metas[0]["stop_reason"] == "turn_end"
    assert metas[1]["generated_token_ids"] == [24] and metas[1]["stop_reason"] == "eos"

    _, trunc_metas = client.generate_residual_texts_batch(
        lm, tok, ["ZZZ"], temperature=0.0, max_new_tokens=1, return_token_ids=True,
    )
    assert trunc_metas[0]["stop_reason"] == "max_new_tokens" and trunc_metas[0]["hit_max_new_tokens"] is True

    with pytest.raises(ValueError, match="exceeds operating context limit"):
        client.generate_residual_texts_batch(lm, tok, ["Z" * 50], temperature=0.0, max_new_tokens=40)


def test_verify_inference_parity_detects_pass_and_divergence():
    tok = _MockTokenizer()

    class _ExactParityLM(nn.Module):
        def __init__(self, mismatch: bool = False):
            super().__init__()
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(max_position_embeddings=256)
            self.mismatch = mismatch
            self._scripts = {0: [22, 23, 24, 25], 1: [26, 27, 28, 3]}

        def forward(self, input_ids, attention_mask=None, use_cache=False, cache=None, past_key_values=None, logits_to_keep=None):
            bs = input_ids.shape[0]
            state = cache if cache is not None else past_key_values
            if state is None:
                tags = [0 if 20 in input_ids[b].tolist() else 1 for b in range(bs)]
                step = 0
            else:
                tags, step = state
            logits = torch.full((bs, 1, 32), -20.0, dtype=torch.float32)
            for b, tag in enumerate(tags):
                row = input_ids[b].tolist()
                step_i = max(0, sum(1 for x in row if x >= 22)) if not use_cache else step
                seq = self._scripts[tag]
                tok_id = seq[min(step_i, len(seq) - 1)]
                if self.mismatch and use_cache and step_i >= 1:
                    tok_id = 29
                logits[b, 0, tok_id] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=(tags, step + 1) if use_cache else None)

    res_ok = parity.verify(_ExactParityLM(mismatch=False), tok, ["ZZZ", "YYYYYYYY"], n_steps=4)
    assert res_ok["passed"] is True
    assert len(res_ok["checks"]) == 4

    res_bad = parity.verify(_ExactParityLM(mismatch=True), tok, ["ZZZ", "YYYYYYYY"], n_steps=4)
    assert res_bad["passed"] is False
