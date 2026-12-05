import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from remote import hf_sync


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def private_api(monkeypatch):
    api = Mock()
    api.repo_info.return_value.private = True
    monkeypatch.setattr(hf_sync, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(hf_sync, "_resolve_token", lambda: "test-token")
    return api


@pytest.mark.parametrize("prefix,destination", [
    ("results_raw_pc/donor1_qlora_factorial", "results_raw_pc/donor1_qlora_factorial"),
    ("/results/", "custom_destination"),
])
def test_pull_maps_prefix_directly_into_destination(tmp_path, monkeypatch, private_api, prefix, destination):
    def snapshot(*, local_dir, allow_patterns, **kwargs):
        assert allow_patterns == [f"{prefix.strip('/')}/*"]
        file = Path(local_dir) / prefix.strip("/") / "subfolder" / "summary.json"
        file.parent.mkdir(parents=True)
        file.write_text("test payload")
    monkeypatch.setattr(hf_sync, "snapshot_download", snapshot)
    local = tmp_path / destination
    hf_sync.pull_folder("owner/repo", local, prefix)
    assert list(local.rglob("*.json")) == [local / "subfolder" / "summary.json"]
    assert (local / "subfolder" / "summary.json").read_text() == "test payload"
    private_api.repo_info.assert_called_once()


def test_pull_refuses_empty_snapshot(tmp_path, monkeypatch, private_api):
    monkeypatch.setattr(hf_sync, "snapshot_download", Mock())
    with pytest.raises(RuntimeError, match="No matching files pulled"):
        hf_sync.pull_folder("owner/repo", tmp_path / "dest", "nested/result")
    assert not (tmp_path / "dest").exists()


def test_push_fails_for_missing_source_and_excludes_local_marker(tmp_path, private_api):
    local = tmp_path / "source"
    with pytest.raises(FileNotFoundError, match="Push source directory does not exist"):
        hf_sync.push_folder("owner/repo", local, "nested/result")
    private_api.upload_folder.assert_not_called()
    local.mkdir()
    hf_sync.push_folder("owner/repo", local, "nested/result")
    kwargs = private_api.upload_folder.call_args.kwargs
    assert kwargs["folder_path"] == str(local)
    assert kwargs["path_in_repo"] == "nested/result"
    assert ".hf_push_complete" in kwargs["ignore_patterns"]


def test_all_remote_shell_scripts_have_lf_line_endings():
    for script in (ROOT / "remote").glob("*.sh"):
        assert b"\r" not in script.read_bytes(), script


@pytest.fixture
def bash():
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    binary = str(git_bash) if os.name == "nt" and git_bash.is_file() else shutil.which("bash")
    if binary is None:
        pytest.skip("Bash is required for launcher integration tests")
    return binary


def test_chain_retries_only_jobs_missing_their_upload_marker(tmp_path, bash):
    remote = tmp_path / "remote"
    remote.mkdir()
    shutil.copyfile(ROOT / "remote/run_autonomous_chain.sh", remote / "run_autonomous_chain.sh")
    for n in range(1, 4):
        out = tmp_path / f"results_raw_pc/donor{n}_unseen_pinned"
        summary = out / "causal_calibrated_fold_local_op3_local/causal_control_summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text("{}")
        if n == 1:
            (out / ".hf_push_complete").touch()
        out = tmp_path / f"results_raw_pc/donor{n}_qlora_factorial"
        for rel in ["causal_eval_4bit_qlora_op3_local/causal_control_summary.json",
                    "adapter/adapter/adapter_config.json", "adapter/qlora_provenance.json"]:
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        if n != 2:
            (out / ".hf_push_complete").touch()
    (remote / "run_qlora_donor.sh").write_bytes(b'echo "called $1"\n')
    result = subprocess.run([bash, "remote/run_autonomous_chain.sh"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "called Donor 2" in result.stdout
    assert "called Donor 1" not in result.stdout and "called Donor 3" not in result.stdout
    assert "ALL_CAMPAIGN_COMPLETE" in result.stdout


def test_launchers_fail_closed_and_write_marker_only_after_success(tmp_path, bash):
    remote = tmp_path / "remote"
    remote.mkdir()
    for name in ("run_qlora_donor.sh", "run_job6_donor1_pinned.sh"):
        shutil.copyfile(ROOT / "remote" / name, remote / name)
    result = subprocess.run([bash, "remote/run_qlora_donor.sh"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 1 and "Missing frozen gate summary" in result.stderr
    out = tmp_path / "results_raw_pc/donor1_unseen_pinned"
    summary = out / "causal_calibrated_fold_local_op3_local/causal_control_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text("{}")
    fake_python = tmp_path / ".venv/bin/python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_bytes(b'#!/usr/bin/env bash\n[[ $1 == remote/hf_sync.py ]] || exit 9\nexit "${STUB_PUSH_STATUS}"\n')
    fake_python.chmod(0o755)
    for code in [7, 0]:
        result = subprocess.run([bash, "remote/run_job6_donor1_pinned.sh"], cwd=tmp_path,
                                env={**os.environ, "STUB_PUSH_STATUS": str(code)},
                                capture_output=True, text=True, timeout=20)
        assert result.returncode == code, result.stderr
        assert (out / ".hf_push_complete").exists() == (code == 0)


def test_qlora_launcher_refuses_wrong_donor_and_trains_if_provenance_is_missing(tmp_path, bash):
    remote = tmp_path / "remote"
    remote.mkdir()
    shutil.copyfile(ROOT / "remote/run_qlora_donor.sh", remote / "run_qlora_donor.sh")
    gate = tmp_path / "results_raw_pc/donor1_unseen_pinned/causal_calibrated_fold_local_tahoe/causal_control_summary.json"
    gate.parent.mkdir(parents=True)
    gate.write_text("{}")
    adapter = tmp_path / "results_raw_pc/donor1_qlora_factorial/adapter"
    (adapter / "adapter").mkdir(parents=True)
    (adapter / "adapter/adapter_config.json").write_text("{}")
    fake_python = tmp_path / ".venv/bin/python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_bytes(b'#!/usr/bin/env bash\nif [[ $1 == - ]]; then exec "$TEST_PY" "$@"; fi\nexit 23\n')
    fake_python.chmod(0o755)
    env = {**os.environ, "TEST_PY": Path(sys.executable).as_posix(), "PYTHONPATH": str(ROOT)}
    command = [bash, "remote/run_qlora_donor.sh"]
    missing = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert missing.returncode == 23 and "Mandatory VRAM smoke test" in missing.stdout
    (adapter / "qlora_provenance.json").write_text('{"test_donor": "Donor 2"}')
    wrong = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert wrong.returncode == 1 and "Adapter donor mismatch" in wrong.stderr


def test_hf_sync_retries_transient_errors_and_skips_permanent_errors(tmp_path, monkeypatch, private_api):
    monkeypatch.setattr(hf_sync.time, "sleep", lambda _secs: None)

    src = tmp_path / "src"
    src.mkdir()
    (src / "payload.txt").write_text("ok")
    private_api.upload_folder.side_effect = [
        RuntimeError("412 Precondition Failed"),
        ConnectionError("connection reset"),
        None,
    ]
    hf_sync.push_folder("owner/repo", src, "nested/result", max_retries=5)
    assert private_api.upload_folder.call_count == 3

    pull_calls = {"n": 0}

    def flaky_snapshot(*, local_dir, allow_patterns, **kwargs):
        pull_calls["n"] += 1
        if pull_calls["n"] < 3:
            raise RuntimeError("429 Too Many Requests")
        out = Path(local_dir) / "nested" / "result"
        out.mkdir(parents=True, exist_ok=True)
        (out / "pulled.txt").write_text("restored")

    monkeypatch.setattr(hf_sync, "snapshot_download", flaky_snapshot)
    dest = tmp_path / "dest"
    hf_sync.pull_folder("owner/repo", dest, "nested/result", max_retries=5)
    assert pull_calls["n"] == 3
    assert (dest / "pulled.txt").read_text() == "restored"

    with pytest.raises(FileNotFoundError):
        hf_sync.push_folder("owner/repo", tmp_path / "does_not_exist", "nested/result", max_retries=5)

    private_api.repo_info.reset_mock()
    private_api.repo_info.return_value.private = False
    with pytest.raises(RuntimeError, match="NOT private"):
        hf_sync.push_folder("owner/repo", src, "nested/result", max_retries=5)
    assert private_api.repo_info.call_count == 1

    private_api.repo_info.return_value.private = True
    empty_calls = {"n": 0}

    def empty_snapshot(*args, **kwargs):
        empty_calls["n"] += 1

    monkeypatch.setattr(hf_sync, "snapshot_download", empty_snapshot)
    with pytest.raises(RuntimeError, match="No matching files pulled"):
        hf_sync.pull_folder("owner/repo", tmp_path / "dest_empty", "nested/result", max_retries=5)
    assert empty_calls["n"] == 1
