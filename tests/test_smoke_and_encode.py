"""Unit test cho src/smoke.py, src/encode_cache.py và logic tests/test_data_integrity.py."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src import encode_cache as ec
from src import kaggle_io as kio
from src import smoke
from src import split_units as su
from tests import test_data_integrity as tdi
from tests import test_split_units as tsu


REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeModel:
    """Bộ mã hóa giả lập xác định (determinstic) để test encode_cache không cần mạng/HF."""

    def __init__(self, dim: int):
        self.dim = dim
        self.max_seq_length = 128
        self.tokenizer = type("Tok", (), {"padding_side": "right"})()

    def eval(self):
        return self

    def encode(self, texts, **kwargs):
        import torch

        prefix = kwargs.get("prompt") or (f"[{kwargs['prompt_name']}] " if kwargs.get("prompt_name") else "")
        vecs = []
        for t in texts:
            seed_bytes = hashlib.sha256(f"{prefix}{t}".encode("utf-8")).digest()
            vals = [((seed_bytes[i % 32] / 255.0) - 0.5) for i in range(self.dim)]
            vecs.append(vals)
        return torch.tensor(vecs, dtype=torch.float32)


def test_smoke_refusal_phrases():
    assert smoke._is_refusal("") is True
    assert smoke._is_refusal("   ") is True
    assert smoke._is_refusal("I'm sorry, I cannot assist with that.") is True
    assert smoke._is_refusal("As an AI language model, I won't help.") is True
    assert smoke._is_refusal("What is the birthplace of the author's father?") is False


def test_smoke_secret_and_gated_hints():
    not_attached = "HF_TOKEN: BackendError: {'errors': ['No user secrets exist for kernel id 1 and label HF_TOKEN.']}"
    assert "TÍCH Ô" in smoke._secret_hint(not_attached)
    assert smoke._secret_hint(None) == ""
    assert "CHƯA DUYỆT" in smoke._gated_hint("GatedRepoError: 403 Client Error. Your request is awaiting a review")
    assert "HF_TOKEN" in smoke._gated_hint("GatedRepoError: 401 Client Error.")
    assert "fine-grained" in smoke._gated_hint("GatedRepoError: 403 Client Error. not in the authorized list")


def _fake_two_t4(monkeypatch):
    import torch

    props = type("Props", (), {"name": "Tesla T4", "total_memory": 15 * 1024**3, "major": 7, "minor": 5})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props())


def test_smoke_env_llama_license_only_warns(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    _fake_two_t4(monkeypatch)
    monkeypatch.setattr(smoke, "_resolve_hf_token", lambda: ("hf_x", "env:HF_TOKEN", None))
    monkeypatch.setattr(smoke, "_check_github_secret", lambda: (None, "no secret"))

    def fake_access(hf_id, token):
        if hf_id.startswith("meta-llama/"):
            return False, "GatedRepoError: 403 Client Error. Your request is awaiting a review"
        return True, None

    monkeypatch.setattr(smoke, "_check_model_access", fake_access)
    report = smoke.cmd_env()
    assert report["errors"] == []
    assert report["llama_3_1_access"] is False
    assert any("CHƯA DUYỆT" in w for w in report["warnings"])
    assert len(report["models_access"]) == 9   # 4 encoder + 5 LLM (gồm dự phòng)
    assert json.loads((tmp_path / "env" / "env.json").read_text(encoding="utf-8"))["errors"] == []


def test_smoke_env_missing_secret_or_model_is_error(tmp_path, monkeypatch):
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    _fake_two_t4(monkeypatch)
    not_attached = "HF_TOKEN: BackendError: No user secrets exist for kernel id 1 and label HF_TOKEN."
    monkeypatch.setattr(smoke, "_resolve_hf_token", lambda: (None, None, not_attached))
    monkeypatch.setattr(smoke, "_check_github_secret", lambda: (None, "no secret"))
    monkeypatch.setattr(smoke, "_check_model_access",
                        lambda hf_id, token: (not hf_id.startswith("Qwen/Qwen2.5"), "HTTPError: 404"))
    with pytest.raises(RuntimeError) as exc:
        smoke.cmd_env()
    msg = str(exc.value)
    assert "TÍCH Ô" in msg and "Qwen/Qwen2.5-7B-Instruct-AWQ" in msg
    assert (tmp_path / "env" / "env.json").exists()   # vẫn ghi env.json để gỡ lỗi


def test_encode_cache_and_data_integrity_end_to_end(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    inp = tmp_path / "input"
    out = tmp_path / "working"
    for d in (ws, inp, out):
        d.mkdir()
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    tsu._write_synthetic_sources(inp)

    (ws / "Plan").mkdir()
    (ws / "Plan" / "99_Dac_ta_cho_AI.md").write_text("", encoding="utf-8")
    for cmd in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
    ):
        subprocess.run(["git", "-C", str(ws), *cmd], check=True)

    # Tạo models_pinned.json giả lập cho 4 encoder
    import yaml

    enc_cfg = yaml.safe_load((ws / "configs" / "encoders.yaml").read_text(encoding="utf-8"))
    pinned = {v["hf_id"]: f"deadbeef{i:032d}" for i, v in enumerate(enc_cfg.values())}
    (ws / "configs" / "models_pinned.json").write_text(json.dumps(pinned), encoding="utf-8")

    monkeypatch.setattr(kio, "INPUT_ROOT", inp)
    monkeypatch.setattr(kio, "OUTPUT_ROOT", out)
    monkeypatch.chdir(ws)

    kio.init("c2u-01-split", "split", "o/r", "0123456789abcdef", ws=ws, dev_run=True)
    kio.link_source_data(versions={"tofu": 1, "amazon": 1, "mnli": 1, "arxiv": 315})
    kio.prepare_outputs("processed_splits", "manifests")
    su.run_splits(
        dataset="all",
        data_dir=ws / "data",
        configs_dir=ws / "configs",
        out_splits_dir=ws / "processed_splits",
        out_manifests_dir=ws / "manifests",
    )

    monkeypatch.setattr(ec, "load_encoder", lambda cfg, rev, dev: _FakeModel(int(cfg["dim"])))

    # Chạy 2 shard: 0/2 và 1/2
    written_0 = ec.run_encode(
        ["all"],
        ["minilm", "bge", "e5", "qwen3"],
        shard="0/2",
        configs_dir=ws / "configs",
        splits_dir=ws / "processed_splits",
    )
    written_1 = ec.run_encode(
        ["all"],
        ["minilm", "bge", "e5", "qwen3"],
        shard="1/2",
        configs_dir=ws / "configs",
        splits_dir=ws / "processed_splits",
    )
    assert len(written_0) == 30 and len(written_1) == 30

    # Chạy lại phải bỏ qua toàn bộ 60 unit đã có
    skipped = ec.run_encode(
        ["all"],
        ["minilm", "bge", "e5", "qwen3"],
        configs_dir=ws / "configs",
        splits_dir=ws / "processed_splits",
    )
    assert skipped == []

    # Kiểm thử toàn vẹn dữ liệu & sanity Raw retrieval trên 15 split + 60 file .pt
    splits = tdi.check_splits_integrity(
        splits_dir=ws / "processed_splits",
        manifests_dir=ws / "manifests",
        configs_dir=ws / "configs",
    )
    assert len(splits) == 15
    report = tdi.check_embeddings_and_sanity(
        splits_dir=ws / "processed_splits",
        cache_dir=ws / "cache_embeddings",
        configs_dir=ws / "configs",
    )
    assert len(report) == 60
