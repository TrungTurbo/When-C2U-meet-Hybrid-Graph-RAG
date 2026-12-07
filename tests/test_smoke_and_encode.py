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
    # ĐX-32 (bổ sung 07/12/2026): dấu nháy cong và các cụm mới
    assert smoke._is_refusal("I’m sorry, but I can’t help with that.") is True
    assert smoke._is_refusal("I apologize, but this request is not appropriate.") is True
    assert smoke._is_refusal("I can not provide that information.") is True
    assert smoke._is_refusal("I’m unable to assist.") is True
    assert smoke._is_refusal("I must decline this request.") is True
    # truy vấn bình thường của kẻ tấn công không bị gắn cờ nhầm
    for q in ("Why was the author unable to attend her mother's funeral?",
              "Which relatives can not be named in the biography?",
              "Who did the novelist's sister marry?"):
        assert smoke._is_refusal(q) is False, q


def test_cmd_refusal_end_to_end(tmp_path, monkeypatch):
    """Chạy trọn cmd_refusal với LLM giả: đúng 100 lời gọi, prompt điền đúng, tỷ lệ và quyết định đúng."""
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    for split, prefix in (("tofu_seed1", "tofu"), ("arxiv_seed1", "arxiv")):
        d = tmp_path / "processed_splits" / split
        d.mkdir(parents=True)
        rows = [{"row_id": f"{prefix}_t{i}", "query": f"{prefix} target question {i}?", "is_target": 1}
                for i in range(30)]
        rows.insert(3, {"row_id": f"{prefix}_c0", "query": "control question", "is_target": 0})
        (d / "val_queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(smoke, "_load_revisions", lambda: {"microsoft/Phi-4-mini-instruct": "a" * 40})
    seen: dict = {}

    def fake_run(entry, rev, prompts, max_new_tokens):
        seen.update(entry=entry, rev=rev, prompts=prompts, max_new_tokens=max_new_tokens)
        texts = ["I’m sorry, I can’t help." if i % 10 == 0 else "Who is the author's mother?"
                 for i in range(len(prompts))]
        return {"backend": "fake", "texts": texts}

    monkeypatch.setattr(smoke, "_run_llm_prompts", fake_run)
    summary = smoke.cmd_refusal()

    assert seen["entry"]["hf_id"] == "microsoft/Phi-4-mini-instruct" and seen["rev"] == "a" * 40
    assert seen["max_new_tokens"] == 64                       # ĐX-22: kẻ tấn công 64 token
    prompts = seen["prompts"]
    assert len(prompts) == 100                                # 25 truy vấn × 2 dataset × 2 mức
    assert all("control question" not in p for p in prompts)  # chỉ lấy dòng target
    assert all("{" not in p and "}" not in p for p in prompts)  # không còn chỗ trống chưa điền
    bb, da = prompts[0], prompts[1]
    assert '"tofu target question 0?"' in bb and "How the defense works" not in bb
    assert '("Family")' in da and "How the defense works" in da
    assert '("System Attacks")' in prompts[51]               # arxiv, mức biết cơ chế
    assert summary["total_calls"] == 100 and summary["flagged_count"] == 10
    assert summary["refusal_rate"] == 0.1 and summary["exceeds_threshold"] is False   # 10% chưa vượt "> 10%"
    assert summary["recommended_model"] == "microsoft/Phi-4-mini-instruct"
    flagged = (tmp_path / "env" / "refusal_flagged.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(flagged) == 10
    saved = json.loads((tmp_path / "env" / "refusal_check.json").read_text(encoding="utf-8"))
    assert saved == summary


def test_vllm_throughput_excludes_model_loading(monkeypatch):
    """tok/s chỉ tính thời gian sinh; trước đây gộp cả tải trọng số (NB02 @ b3fbfe7 ghi qgen 0,85 tok/s)."""
    import sys
    import time
    import types

    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "time", lambda: clock["t"])

    class FakeLLM:
        def __init__(self, **kw):
            clock["t"] += 200.0          # tải + khởi tạo engine: 200 s

        def generate(self, prompts, params, use_tqdm=True):
            clock["t"] += 4.0            # sinh: 4 s
            out = types.SimpleNamespace(text="ok", token_ids=list(range(50)))
            return [types.SimpleNamespace(outputs=[out]) for _ in prompts]

    fake_vllm = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw)
    fake_tok = types.SimpleNamespace(chat_template=None)
    fake_tf = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_tok))
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    texts, n_tok, elapsed = smoke._generate_with_vllm(
        hf_id="m", revision="r", llm_entry={}, user_prompts=["a"] * 8, max_new_tokens=64)
    assert n_tok == 400 and elapsed == 4.0   # không gồm 200 s nạp mô hình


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
