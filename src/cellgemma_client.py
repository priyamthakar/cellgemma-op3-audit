"""
Verified CellGemma (`google/cellgemma-e4b`) prompt formatter, ExpressionDecoder,
provenance-safe JSONL cache recovery, and crash-free batched KV-cache A100 inference helpers.

Prompt format, model loading, and ExpressionDecoder math match the official
Hugging Face `google/cellgemma-e4b` model card and technical report.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

MODEL_ID = "google/cellgemma-e4b"
OPERATING_CONTEXT_LIMIT = 16384  # Documented operating envelope per CellGemma model card

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


class ExpressionDecoder(nn.Module):
    """MLP decoder predicting signed expression residual relative to baseline."""

    def __init__(self, input_dim: int = 12, hidden_dims: Sequence[int] = (32, 32, 32), max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.max_exp_arg = float(max_exp_arg)
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: List[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_lora_adapter_dir(lora_adapter: Optional[Path]) -> Optional[Path]:
    """Resolve either `<adapter_dir>` or `<out_dir>` containing `<out_dir>/adapter/adapter_config.json`."""
    if lora_adapter is None:
        return None
    adapter_path = Path(lora_adapter)
    if (adapter_path / "adapter_config.json").is_file():
        return adapter_path
    nested = adapter_path / "adapter"
    if (nested / "adapter_config.json").is_file():
        return nested
    return adapter_path


def sha256_directory(directory: Optional[Path]) -> Optional[str]:
    """Hash relative POSIX names and file contents in platform-independent order."""
    if directory is None:
        return None
    directory = Path(directory)
    if not directory.is_dir():
        return None
    names = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(sha256_file(directory / name).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_bundle_checksums(bundle_dir: Path, require_manifest: bool = False) -> Dict[str, str]:
    """Verify required bundle inputs and any present optional manifest entries."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest = bundle_dir / "bundle_checksums.json"
    if not manifest.exists():
        if require_manifest:
            raise ValueError(f"Missing bundle checksum manifest: {manifest}")
        return {}
    required = {"op3_pseudobulk_bundle.npz", "op3_pseudobulk_meta.csv", "fold_mean_deltas.json"}
    checksums = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(checksums, dict) or not required <= checksums.keys():
        raise ValueError(f"Bundle checksum manifest lacks required entries: {manifest}")
    verified = {}
    for name, expected in checksums.items():
        path = (bundle_dir / name).resolve()
        if path.parent != bundle_dir:
            raise ValueError(f"Invalid bundle checksum path: {name}")
        if not path.exists() and name not in required:
            continue
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Bundle checksum mismatch: {path}")
        verified[name] = expected
    return verified


def validate_fold_artifact_provenance(
    artifact_dir: Path, kind: str, expected_donor: str, expected_bundle_sha: str,
    allow_mismatch: bool = False, expected_revision: Optional[str] = None,
) -> Dict[str, Any]:
    """Check that a decoder or adapter was trained for the requested fold and bundle."""
    if kind not in {"decoder", "qlora"}:
        raise ValueError(f"Unknown fold artifact kind: {kind}")
    artifact_dir = Path(artifact_dir)
    path = artifact_dir / f"{kind}_provenance.json"
    if kind == "qlora" and not path.exists():
        path = artifact_dir.parent / path.name
    if not path.is_file():
        if allow_mismatch:
            return {}
        raise ValueError(f"Missing {kind} provenance: {path}")
    provenance = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(provenance, dict):
        raise ValueError(f"Invalid {kind} provenance: {path}")
    expected = {"test_donor": expected_donor, "bundle_sha256": expected_bundle_sha}
    if expected_revision is not None:
        expected["revision"] = expected_revision
    mismatches = [key for key, value in expected.items() if provenance.get(key) != value]
    if mismatches and not allow_mismatch:
        raise ValueError(f"{kind} provenance mismatch in {path}: {', '.join(mismatches)}")
    return provenance


def sha256_json_obj(obj: Any) -> str:
    """Compute stable SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via a temporary file in the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_savez_compressed(path: Path, **arrays: Any) -> None:
    """Atomically save a compressed NPZ archive via temp file + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_jsonl_with_recovery(
    jsonl_path: Path,
    repair_truncated_tail: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Load a Stage-1 JSONL cache safely:
    - Recovers a torn/truncated FINAL line (e.g., from SSH drop) by truncating to the last valid boundary.
    - Rejects malformed INTERIOR lines with ValueError.
    - Rejects conflicting duplicate `stratum_id` records with ValueError.
    """
    jsonl_path = Path(jsonl_path)
    records: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records

    raw_bytes = jsonl_path.read_bytes()
    if not raw_bytes:
        return records

    lines = raw_bytes.splitlines(keepends=True)
    valid_end_offset = 0
    offset = 0
    truncated_tail = False

    for line_idx, raw_line in enumerate(lines):
        is_last = line_idx == (len(lines) - 1)
        stripped = raw_line.strip()
        if not stripped:
            offset += len(raw_line)
            valid_end_offset = offset
            continue
        try:
            rec = json.loads(stripped.decode("utf-8"))
            if not isinstance(rec, dict) or "stratum_id" not in rec or "stage1_text" not in rec:
                raise ValueError("Missing required keys 'stratum_id'/'stage1_text'")
        except Exception as exc:
            if is_last and repair_truncated_tail:
                truncated_tail = True
                warnings.warn(
                    f"Recovering torn final JSONL line in {jsonl_path} at byte {offset}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            raise ValueError(f"Malformed JSONL record at line {line_idx + 1} in {jsonl_path}: {exc}") from exc

        sid = str(rec["stratum_id"])
        txt = str(rec["stage1_text"])
        if sid in records and str(records[sid]["stage1_text"]) != txt:
            raise ValueError(f"Conflicting duplicate stratum_id '{sid}' in {jsonl_path}")
        records[sid] = rec
        offset += len(raw_line)
        valid_end_offset = offset

    if truncated_tail and repair_truncated_tail:
        with jsonl_path.open("r+b") as f:
            f.truncate(valid_end_offset)
            f.flush()
            os.fsync(f.fileno())
    elif raw_bytes and not raw_bytes.endswith(b"\n") and repair_truncated_tail:
        with jsonl_path.open("ab") as f:
            f.write(b"\n")
            f.flush()

    return records


def load_hf_json(filename: str, model_id: str = MODEL_ID, revision: Optional[str] = None) -> Any:
    """Download and parse a JSON file from the Hugging Face Hub repo."""
    kwargs: Dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    with open(hf_hub_download(model_id, filename, **kwargs), encoding="utf-8") as f:
        return json.load(f)


def load_pretrained_decoder(
    name_or_dir: str | Path,
    model_id: str = MODEL_ID,
    is_local_dir: bool = False,
    revision: Optional[str] = None,
) -> Tuple[ExpressionDecoder, Dict[str, float]]:
    """Load either a named HF ExpressionDecoder (`tahoe`, `sciplex`, `parse`, ...) or a local directory."""
    if is_local_dir:
        d = Path(name_or_dir)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        decoder.load_state_dict(safetensors.torch.load_file(str(d / "model.safetensors")))
        mean_deltas = json.loads((d / "mean_delta_global.json").read_text(encoding="utf-8"))
    else:
        name = str(name_or_dir)
        cfg = load_hf_json(f"decoders/{name}/config.json", model_id=model_id, revision=revision)
        decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        dl_kwargs: Dict[str, Any] = {}
        if revision is not None:
            dl_kwargs["revision"] = revision
        weights = hf_hub_download(model_id, f"decoders/{name}/model.safetensors", **dl_kwargs)
        decoder.load_state_dict(safetensors.torch.load_file(weights))
        mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json", model_id=model_id, revision=revision)
    mean_deltas = {str(k).upper(): float(v) for k, v in mean_deltas.items()}
    return decoder.eval(), mean_deltas


def compute_fold_mean_delta_global(
    train_deltas: np.ndarray,
    genes: Sequence[str],
) -> Dict[str, float]:
    """Compute per-gene mean delta strictly from training-fold strata."""
    if train_deltas.ndim != 2 or train_deltas.shape[1] != len(genes):
        raise ValueError("train_deltas must have shape (n_train_strata, len(genes))")
    if train_deltas.shape[0] == 0:
        raise ValueError("train_deltas must contain at least one training stratum")
    mean_vec = np.mean(np.asarray(train_deltas, dtype=np.float64), axis=0)
    if not np.all(np.isfinite(mean_vec)):
        raise ValueError("Non-finite values encountered in compute_fold_mean_delta_global")
    return {str(g).upper(): float(v) for g, v in zip(genes, mean_vec)}


def top_genes(v: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format top-k positive-expression genes sorted descending."""
    arr = np.asarray(v, dtype=np.float32)
    order = np.argsort(arr, kind="stable")[::-1]
    ranked = [str(genes[i]).upper() for i in order if arr[i] > 0.0]
    return " ".join(ranked[:k])


def build_small_molecule_perturbation_text(
    drug_name: str,
    smiles: str,
    dose_uM: Optional[float] = None,
    warn_missing_dose: bool = True,
) -> str:
    """Format drug name, SMILES, and concentration per CellGemma small-molecule schema."""
    lines = [f"Drug name: {drug_name}", f"Drug SMILES: {smiles}"]
    if dose_uM is not None and np.isfinite(dose_uM) and float(dose_uM) > 0.0:
        lines.append(f"Concentration: {float(dose_uM):g} uM")
    elif warn_missing_dose:
        warnings.warn(
            f"Missing or non-positive dose_uM ({dose_uM}) for drug '{drug_name}'; omitting Concentration line.",
            RuntimeWarning,
            stacklevel=2,
        )
    return "\n".join(lines)


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 1000,
) -> str:
    """Build exact CellGemma Stage-1 prompt body."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k=top_k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k=top_k)}\n"
        "Target: "
    )


def format_gemma4_turn(prompt: str) -> str:
    """Wrap prompt in exact Gemma 4 turn structure without extra BOS/think tokens."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_genes_detailed(
    text: str,
    gene_to_idx: Dict[str, int],
    deduplicate: bool = True,
    conflict_policy: str = "first_wins",
    parser_mode: Optional[str] = None,
) -> Tuple[List[str], List[str], Dict[str, int]]:
    """
    Extract ranked upregulated (+GENE) and downregulated (-GENE) symbols present in gene_to_idx,
    with explicit duplicate and cross-direction conflict diagnostics.

    parser_mode (overrides deduplicate/conflict_policy when set):
      - "first_wins": deduplicate within each direction and ignore later opposite-direction conflicts.
      - "hf_reference": exact parity with Google's official snippet (retains duplicates & lets later tokens overwrite).
    """
    if parser_mode is not None:
        if parser_mode == "hf_reference":
            deduplicate = False
            conflict_policy = "allow_overwrite"
        elif parser_mode == "first_wins":
            deduplicate = True
            conflict_policy = "first_wins"
        else:
            raise ValueError(f"Unknown parser_mode: {parser_mode}")

    if conflict_policy not in ("first_wins", "allow_overwrite"):
        raise ValueError(f"Unknown conflict_policy: {conflict_policy}")

    up: List[str] = []
    down: List[str] = []
    seen_up = set()
    seen_down = set()
    n_unknown = 0
    n_dup = 0
    n_conflict = 0
    tokens = text.split()

    for tok in tokens:
        if tok.startswith("+") and len(tok) > 1:
            g = tok[1:].upper()
            if g not in gene_to_idx:
                n_unknown += 1
                continue
            if g in seen_down:
                n_conflict += 1
                if conflict_policy == "first_wins":
                    continue
            if g in seen_up:
                n_dup += 1
                if deduplicate:
                    continue
            up.append(g)
            seen_up.add(g)
        elif tok.startswith("-") and len(tok) > 1:
            g = tok[1:].upper()
            if g not in gene_to_idx:
                n_unknown += 1
                continue
            if g in seen_up:
                n_conflict += 1
                if conflict_policy == "first_wins":
                    continue
            if g in seen_down:
                n_dup += 1
                if deduplicate:
                    continue
            down.append(g)
            seen_down.add(g)
        else:
            n_unknown += 1

    diag = {
        "n_up_parsed": len(up),
        "n_down_parsed": len(down),
        "n_total_tokens": len(tokens),
        "n_unknown_tokens": n_unknown,
        "n_dup_tokens": n_dup,
        "n_conflict_tokens": n_conflict,
    }
    return up, down, diag


def parse_genes(
    text: str,
    gene_to_idx: Dict[str, int],
    deduplicate: bool = True,
    conflict_policy: str = "first_wins",
    parser_mode: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Extract ranked upregulated (+GENE) and downregulated (-GENE) symbols present in gene_to_idx."""
    up, down, _ = parse_genes_detailed(
        text,
        gene_to_idx,
        deduplicate=deduplicate,
        conflict_policy=conflict_policy,
        parser_mode=parser_mode,
    )
    return up, down


def build_decoder_features(
    up: Sequence[str],
    down: Sequence[str],
    gene_to_idx: Dict[str, int],
    baseline: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct the 12-D scalar feature matrix expected by ExpressionDecoder."""
    task_oh = [0.0] * 7 + [1.0]
    feats: List[List[float]] = []
    ctrl_vals: List[float] = []
    idxs: List[int] = []
    n_up = float(len(up))
    n_down = float(len(down))
    for is_up, g_list in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(g_list):
            idx = gene_to_idx[g]
            feats.append([is_up, float(rank), n_up, n_down] + task_oh)
            ctrl_vals.append(float(baseline[idx]))
            idxs.append(idx)
    if not feats:
        return (
            np.zeros((0, 12), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(ctrl_vals, dtype=np.float32),
        np.asarray(idxs, dtype=np.int64),
    )


def reconstruct_from_text(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
    device: Optional[torch.device | str] = None,
    conflict_policy: str = "first_wins",
    parser_mode: Optional[str] = None,
    clamp_nonneg: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Map Stage-1 residual text + baseline to (predicted_expr, predicted_delta, parse_stats)."""
    gene_to_idx = {str(g).upper(): i for i, g in enumerate(genes)}
    up, down, diag = parse_genes_detailed(
        text,
        gene_to_idx,
        deduplicate=True,
        conflict_policy=conflict_policy,
        parser_mode=parser_mode,
    )
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    feats, ctrl_vals, idxs = build_decoder_features(up, down, gene_to_idx, baseline)
    if len(idxs) > 0:
        t_feats = torch.from_numpy(feats)
        t_ctrl = torch.from_numpy(ctrl_vals)
        if device is not None:
            t_feats = t_feats.to(device)
            t_ctrl = t_ctrl.to(device)
        with torch.no_grad():
            deltas = decoder(t_feats, t_ctrl).detach().cpu().numpy().reshape(-1)
        if not np.all(np.isfinite(deltas)):
            raise ValueError("Non-finite residuals returned by ExpressionDecoder")
        residual_vec[idxs] = deltas.astype(np.float32)
    baseline_f32 = np.asarray(baseline, dtype=np.float32)
    raw_pred = baseline_f32 + residual_vec
    predicted_expr = np.maximum(0.0, raw_pred) if clamp_nonneg else raw_pred
    predicted_lfc = predicted_expr - np.asarray(ctrl_expr, dtype=np.float32)
    frac_nz = float(np.mean(np.abs(predicted_expr - baseline_f32) > 1e-7)) if len(baseline_f32) > 0 else 0.0
    stats: Dict[str, Any] = dict(diag)
    stats["frac_non_zero_residuals"] = frac_nz
    return predicted_expr, predicted_lfc, stats


def load_cellgemma_model(
    model_id: str = MODEL_ID,
    lora_adapter: Optional[str | Path] = None,
    load_in_4bit: bool = False,
    revision: Optional[str] = None,
    require_cuda: bool = False,
    attn_implementation: Optional[str] = "sdpa",
):
    """Load CellGemma Stage-1 model and tokenizer (optionally attaching a PEFT LoRA adapter)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    has_cuda = torch.cuda.is_available()
    if require_cuda and not has_cuda:
        raise RuntimeError("CUDA GPU required but torch.cuda.is_available() is False.")

    if has_cuda and os.environ.get("CELLGEMMA_SDPA_MATH_ONLY") == "1":
        for fn_name, val in (
            ("enable_flash_sdp", False),
            ("enable_mem_efficient_sdp", False),
            ("enable_cudnn_sdp", False),
            ("enable_math_sdp", True),
        ):
            fn = getattr(torch.backends.cuda, fn_name, None)
            if fn is not None:
                fn(val)

    tok_kwargs: Dict[str, Any] = {}
    if revision is not None:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if eot_id is None or eot_id == tokenizer.unk_token_id:
        raise RuntimeError("Tokenizer missing required Gemma-4 '<turn|>' end-of-turn stop token.")

    kwargs: Dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    if has_cuda:
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["device_map"] = "cpu"

    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
        if "dtype" in sig.parameters:
            kwargs["dtype"] = torch.bfloat16 if has_cuda else torch.float32
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if has_cuda else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if lora_adapter is not None:
        from peft import PeftModel

        adapter_path = resolve_lora_adapter_dir(Path(lora_adapter))
        model = PeftModel.from_pretrained(model, str(adapter_path))
    return model.eval(), tokenizer


def _get_eos_ids(tokenizer) -> List[int]:
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids: List[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    if eot_id is not None and eot_id != tokenizer.unk_token_id and int(eot_id) not in eos_ids:
        eos_ids.append(int(eot_id))
    return eos_ids


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int = 64,
    top_p: float = 0.95,
) -> torch.Tensor:
    """
    Exact sampling matching `google/cellgemma-e4b/generation_config.json` (`top_k=64, top_p=0.95`).
    Runs top-k/top-p/multinomial on CPU (only bs x 282k x 2B ~ 9 MB) to avoid CUDA topk/sort/multinomial
    SIGABRT bugs on virtualized GPUs with Gemma-4's 282,240-token vocabulary.
    """
    if float(temperature) <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    dev = logits.device
    scaled = logits.detach().to(device="cpu", dtype=torch.float32) / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, idx = torch.topk(scaled, int(top_k), dim=-1, sorted=True)
    else:
        vals, idx = torch.sort(scaled, descending=True, dim=-1)
    probs = torch.softmax(vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        vals = vals.masked_fill(remove, float("-inf"))
        probs = torch.softmax(vals, dim=-1)
    sampled_pos = torch.multinomial(probs, num_samples=1)
    return idx.gather(-1, sampled_pos).to(dev)


def generate_residual_texts_batch(
    model,
    tokenizer,
    prompts: Sequence[str],
    temperature: float = 0.7,
    max_new_tokens: int = 8192,
    top_k: int = 64,
    top_p: float = 0.95,
    enforce_operating_context: bool = True,
    return_token_ids: bool = False,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Crash-free left-padded batched Stage-1 KV-cache decoder using `cache=` + `logits_to_keep=1`.
    Avoids `transformers 5.25` `model.generate()` multi-batch StaticCache aborts and eliminates
    ~40 GB discarded `lm_head` prefill allocations over CellGemma's 282,240-token vocabulary.
    Records exact `stop_token_id` and `stop_reason` (`turn_end`, `eos`, `pad`, `max_new_tokens`)
    and optionally `generated_token_ids` for exact multi-cap trajectory analysis.
    """
    if not prompts:
        return [], []

    tokenizer.padding_side = "left"
    formatted = [format_gemma4_turn(p) for p in prompts]
    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)

    padded_prompt_len = int(inputs["input_ids"].shape[1])
    model_max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    eff_limit = OPERATING_CONTEXT_LIMIT if enforce_operating_context else (int(model_max_pos) if model_max_pos else OPERATING_CONTEXT_LIMIT)
    if model_max_pos is not None:
        eff_limit = min(eff_limit, int(model_max_pos))
    if (padded_prompt_len + int(max_new_tokens)) > eff_limit:
        raise ValueError(
            f"Prompt ({padded_prompt_len}) + max_new_tokens ({max_new_tokens}) = "
            f"{padded_prompt_len + int(max_new_tokens)} exceeds operating context limit ({eff_limit})."
        )

    eot_raw = tokenizer.convert_tokens_to_ids("<turn|>")
    eot_id = int(eot_raw) if (eot_raw is not None and eot_raw != tokenizer.unk_token_id) else None
    eos_tok_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    eos_ids = _get_eos_ids(tokenizer)
    eos_set = set(eos_ids)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    bs = int(inputs["input_ids"].shape[0])

    # Transformers 5.x Gemma4ForCausalLM wraps forward() with decorators, hiding `cache` & `logits_to_keep`
    # from inspect.signature(). Always pass `cache=` and `logits_to_keep=1` under transformers >= 5!
    import transformers as _tf
    _tf_major = int(str(_tf.__version__).split(".")[0]) if str(_tf.__version__).split(".")[0].isdigit() else 4
    fwd_sig = inspect.signature(model.forward)
    use_cache_kw = "cache" if (_tf_major >= 5 or "cache" in fwd_sig.parameters) else "past_key_values"
    has_logits_to_keep = _tf_major >= 5 or ("logits_to_keep" in fwd_sig.parameters)

    finished: List[bool] = [False] * bs
    stop_token_ids: List[Optional[int]] = [None] * bs
    attn_mask = inputs["attention_mask"]
    ones_col = torch.ones((bs, 1), dtype=attn_mask.dtype, device=model.device)
    generated_rows: List[List[int]] = [[] for _ in range(bs)]

    with torch.no_grad():
        prefill_kwargs: Dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "attention_mask": attn_mask,
            "use_cache": True,
        }
        if has_logits_to_keep:
            prefill_kwargs["logits_to_keep"] = 1
        out = model(**prefill_kwargs)
        kv_cache = out.past_key_values
        next_tok = _sample_next_token(out.logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)

        for step in range(int(max_new_tokens)):
            tids = next_tok.squeeze(-1).detach().cpu().tolist()
            for bi, tid in enumerate(tids):
                if not finished[bi]:
                    if tid in eos_set or tid == pad_id:
                        finished[bi] = True
                        stop_token_ids[bi] = int(tid)
                    else:
                        generated_rows[bi].append(int(tid))
            if all(finished) or (step + 1 >= int(max_new_tokens)):
                break
            attn_mask = torch.cat([attn_mask, ones_col], dim=1)
            step_kwargs: Dict[str, Any] = {
                "input_ids": next_tok,
                "attention_mask": attn_mask,
                use_cache_kw: kv_cache,
                "use_cache": True,
            }
            if has_logits_to_keep:
                step_kwargs["logits_to_keep"] = 1
            out = model(**step_kwargs)
            kv_cache = out.past_key_values
            next_tok = _sample_next_token(out.logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)

    attn_sums = inputs["attention_mask"].sum(dim=1).detach().cpu().tolist()

    texts: List[str] = []
    metas: List[Dict[str, Any]] = []
    for i, effective_ids in enumerate(generated_rows):
        stopped_by_eos = bool(finished[i])
        st_id = stop_token_ids[i]
        if st_id is None:
            stop_reason = "max_new_tokens"
        elif eot_id is not None and st_id == eot_id:
            stop_reason = "turn_end"
        elif eos_tok_id is not None and st_id == eos_tok_id:
            stop_reason = "eos"
        elif st_id == pad_id:
            stop_reason = "pad"
        else:
            stop_reason = "other_stop"
        txt = tokenizer.decode(effective_ids, skip_special_tokens=True).strip()
        texts.append(txt)
        m: Dict[str, Any] = {
            "prompt_tokens": int(attn_sums[i]),
            "generated_tokens": int(len(effective_ids)),
            "stopped_by_eos": stopped_by_eos,
            "stop_token_id": st_id,
            "stop_reason": stop_reason,
            "hit_max_new_tokens": bool((not stopped_by_eos) and len(effective_ids) >= int(max_new_tokens)),
        }
        if return_token_ids:
            m["generated_token_ids"] = effective_ids
        metas.append(m)
    return texts, metas


def generate_residual_text(
    model,
    tokenizer,
    prompt: str,
    temperature: float = 0.7,
    max_new_tokens: int = 8192,
) -> str:
    """Run single-example Stage-1 autoregressive residual generation with exact Gemma-4 stop tokens."""
    texts, _ = generate_residual_texts_batch(
        model,
        tokenizer,
        [prompt],
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    return texts[0]
