"""
Private Hugging Face checkpoint & results sync utility for CellGemma A100 runs.

Enforces `private=True` before uploading anything so checkpoints, QLoRA adapters,
Stage-1 JSONL caches, and audit tables are safely backed up to a private HF Hub repo.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import time
from tempfile import TemporaryDirectory
from pathlib import Path

from huggingface_hub import HfApi, get_token, snapshot_download


class NonRetryableSyncError(RuntimeError):
    """Error that should fail immediately without backoff retries."""


def _retry_hf(fn, *, label: str, max_retries: int = 5, base_delay: float = 2.0):
    """Retry transient Hugging Face Hub/network errors with jittered exponential backoff."""
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        try:
            return fn()
        except (FileNotFoundError, ValueError, NonRetryableSyncError):
            raise
        except Exception as exc:
            msg = str(exc)
            if "REFUSING SYNC:" in msg or "No matching files pulled" in msg:
                raise
            if attempt + 1 >= attempts:
                raise
            delay = float(base_delay) * (2 ** attempt) + random.uniform(0.0, 0.5)
            print(
                f"[hf_sync] Retry {attempt + 1}/{attempts - 1} for {label} after {type(exc).__name__}: {exc} "
                f"(sleeping {delay:.2f}s)",
                flush=True,
            )
            time.sleep(delay)


def _resolve_token() -> str:
    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("No HF_TOKEN env var or cached Hugging Face login token found.")
    return tok


def _ensure_private_repo(api: HfApi, repo_id: str, repo_type: str = "model") -> None:
    if repo_id.startswith("unconfigured/"):
        raise NonRetryableSyncError(f"REFUSING SYNC: Set HF_SYNC_REPO or pass a real private repo id (got '{repo_id}').")
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if not info.private:
        raise NonRetryableSyncError(f"REFUSING SYNC: Hugging Face repo '{repo_id}' is NOT private!")


def push_folder(
    repo_id: str,
    local_dir: Path,
    path_in_repo: str = "results",
    commit_message: str = "Sync CellGemma OP3 checkpoints",
    repo_type: str = "model",
    max_retries: int = 5,
) -> None:
    local_dir = Path(local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(f"Push source directory does not exist: {local_dir}")
    api = HfApi(token=_resolve_token())
    _ensure_private_repo(api, repo_id, repo_type=repo_type)
    _retry_hf(
        lambda: api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(local_dir),
            path_in_repo=path_in_repo,
            commit_message=commit_message,
            ignore_patterns=["*.tmp", "__pycache__/*", "*.pyc", ".hf_push_complete", "*.in_progress.json"],
            delete_patterns=["*.in_progress.json", "*.tmp"],
        ),
        label=f"push {repo_id}/{path_in_repo}",
        max_retries=max_retries,
    )
    print(f"[hf_sync] Pushed {local_dir} -> https://huggingface.co/{repo_id} (private, /{path_in_repo})", flush=True)


def pull_folder(
    repo_id: str,
    local_dir: Path,
    path_in_repo: str = "results",
    repo_type: str = "model",
    max_retries: int = 5,
) -> None:
    prefix = path_in_repo.strip("/")
    rel_parts = Path(prefix).parts
    if not rel_parts or Path(prefix).anchor or ".." in rel_parts:
        raise ValueError(f"Invalid repository folder: {path_in_repo!r}")
    tok = _resolve_token()
    api = HfApi(token=tok)
    _ensure_private_repo(api, repo_id, repo_type=repo_type)
    local_dir = Path(local_dir)
    with TemporaryDirectory() as staging:
        _retry_hf(
            lambda: snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                token=tok,
                local_dir=staging,
                allow_patterns=[f"{prefix}/*"],
                ignore_patterns=["*.in_progress.json", "*.tmp"],
            ),
            label=f"pull {repo_id}/{prefix}",
            max_retries=max_retries,
        )
        source = Path(staging).joinpath(*rel_parts)
        if not any(path.is_file() for path in source.rglob("*")):
            raise NonRetryableSyncError(f"No matching files pulled from {repo_id}/{prefix}")
        shutil.copytree(source, local_dir, dirs_exist_ok=True)
    print(f"[hf_sync] Pulled {repo_id}/{path_in_repo} -> {local_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Private Hugging Face checkpoint sync for CellGemma.")
    ap.add_argument("action", choices=["push", "pull", "verify"])
    ap.add_argument("--repo-id", type=str, required=True)
    ap.add_argument("--local-dir", type=Path, default=Path("results"))
    ap.add_argument("--path-in-repo", type=str, default="results")
    ap.add_argument("--message", type=str, default="Sync CellGemma OP3 checkpoints")
    args = ap.parse_args()

    if args.action == "verify":
        api = HfApi(token=_resolve_token())
        _ensure_private_repo(api, args.repo_id)
        print(f"[hf_sync] Verified private repo: {args.repo_id}", flush=True)
    elif args.action == "push":
        push_folder(args.repo_id, args.local_dir, path_in_repo=args.path_in_repo, commit_message=args.message)
    else:
        pull_folder(args.repo_id, args.local_dir, path_in_repo=args.path_in_repo)


if __name__ == "__main__":
    main()
