"""Test hạ tầng Kaggle (SPEC §18) trên cây thư mục giả lập; không cần Kaggle hay dữ liệu thật."""
import json
import subprocess
import sys

import pytest

from src import kaggle_io as kio


def _git_repo(path, spec_rows=""):
    (path / "Plan").mkdir(parents=True)
    (path / "Plan" / "99_Dac_ta_cho_AI.md").write_text(
        "| Mã | Nội dung | Mục | Trạng thái |\n| :--- | :--- | :--- | :--- |\n" + spec_rows, encoding="utf-8")
    (path / "probe.py").write_text("import sys; print('args', sys.argv[1:]); sys.exit(int('--fail' in sys.argv))\n")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                ["tag", "v-test"]):
        subprocess.run(["git", "-C", str(path), *cmd], check=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws, inp, out = tmp_path / "ws", tmp_path / "input", tmp_path / "working"
    ws.mkdir(), inp.mkdir(), out.mkdir()
    _git_repo(ws, "| ĐX-01 | a | §1 | **Đã duyệt** (01/01/2026) |\n| ĐX-02 | b | §2 | Chờ duyệt |\n")
    monkeypatch.setattr(kio, "INPUT_ROOT", inp)
    monkeypatch.setattr(kio, "OUTPUT_ROOT", out)
    monkeypatch.chdir(ws)
    return ws, inp, out


def _fake_artifact(root, key, folders, fp="fp1", dev=False):
    root.mkdir(parents=True)
    for f in folders:
        (root / f).mkdir(parents=True)
        (root / f / "x.txt").write_text(key)
    meta = {"artifact": key, "notebook": f"nb-{key}", "run_id": "r", "git_sha": "abc", "dev_run": dev,
            "split_fingerprint": fp, "folders": folders, "files_sha256": {}}
    (root / kio.ARTIFACT_FILE).write_text(json.dumps(meta))


def test_official_run_needs_fixed_ref(env):
    ws, _, _ = env
    with pytest.raises(kio.C2UError, match="tag hoặc commit"):
        kio.init("nb", "emb", "o/r", "master", ws=ws, dev_run=False)
    kio.init("nb", "emb", "o/r", "v-test", ws=ws, dev_run=False)  # tag: hợp lệ


def test_attach_links_and_checks_lineage(env):
    ws, inp, _ = env
    kio.init("nb", "acr", "o/r", "v-test", ws=ws)
    _fake_artifact(inp / "a" / "split", "split", ["processed_splits", "manifests"])
    _fake_artifact(inp / "datasets" / "o" / "emb", "emb", ["cache_embeddings"])
    kio.attach("split", "emb")
    assert (ws / "processed_splits" / "x.txt").read_text() == "split"
    assert (ws / "cache_embeddings").is_symlink()
    _fake_artifact(inp / "c" / "kg", "kg", ["kg", "llm_cache/kg"], fp="fp2")
    with pytest.raises(kio.C2UError, match="KHÁC nhau"):
        kio.attach("kg")


def test_missing_and_dev_inputs(env):
    ws, inp, _ = env
    kio.init("nb", "acr", "o/r", "v-test", ws=ws)
    with pytest.raises(kio.C2UError, match="c2u-03-encode"):
        kio.attach("emb")
    _fake_artifact(inp / "e", "emb", ["cache_embeddings"], dev=True)
    with pytest.raises(kio.C2UError, match="DEV_RUN"):
        kio.attach("emb")


def test_outputs_finalize_and_fingerprint(env):
    ws, inp, out = env
    (inp / "tofu").mkdir()
    (inp / "tofu" / "tofu_retrieval.jsonl").write_text('{"query": "q", "document": "d"}\n')
    kio.init("nb", "split", "o/r", "v-test", ws=ws, dev_run=True)
    src = kio.link_source_data(keys=("tofu",), versions={"tofu": 1})
    assert src["tofu"]["version"] == 1 and len(src["tofu"]["sha256"]) == 64
    assert (ws / "data" / "tofu_retrieval.jsonl").read_text().startswith("{")
    assert json.loads((ws / "data" / "SOURCES.json").read_text())["tofu"]["sha256"] == src["tofu"]["sha256"]
    kio.prepare_outputs("processed_splits", "manifests")
    (ws / "processed_splits" / "tofu_seed1").mkdir()
    (ws / "processed_splits" / "tofu_seed1" / "test_queries.jsonl").write_text("a\n")
    kio.run_module("probe", "--x", "1")
    with pytest.raises(kio.C2UError, match="mã 1"):
        kio.run_module("probe", "--fail")
    meta = kio.finalize()
    assert (out / "processed_splits" / "tofu_seed1" / "test_queries.jsonl").exists()
    assert meta["split_fingerprint"] == kio.split_fingerprint(meta["files_sha256"])
    assert meta["dev_run"] is True and meta["sources"]["tofu"]["file"] == "tofu_retrieval.jsonl"
    on_disk = json.loads((out / kio.ARTIFACT_FILE).read_text())
    assert on_disk["files_sha256"] == meta["files_sha256"]


def test_require_approved_and_tag(env):
    ws, _, _ = env
    kio.init("nb", "x", "o/r", "v-test", ws=ws)
    kio.require_approved("ĐX-01")
    with pytest.raises(kio.C2UError, match="ĐX-02"):
        kio.require_approved("ĐX-01", "ĐX-02")
    kio.require_tag("v-test")
    with pytest.raises(kio.C2UError, match="prereg-test"):
        kio.require_tag("prereg-test")
    kio.init("nb", "x", "o/r", "v-test", ws=ws, dev_run=True)
    kio.require_approved("ĐX-02")  # DEV_RUN: chỉ cảnh báo


def test_use_pinned_models(env):
    ws, inp, _ = env
    kio.init("nb", "emb", "o/r", "v-test", ws=ws, dev_run=True)
    with pytest.raises(kio.C2UError, match="c2u-02-smoke"):
        kio.use_pinned_models()
    _fake_artifact(inp / "smoke", "env", ["env"], fp=None, dev=True)
    (inp / "smoke" / "env" / "models.json").write_text(json.dumps({"BAAI/bge-base-en-v1.5": "a" * 40}))
    assert kio.use_pinned_models() == "env"
    assert json.loads((ws / kio.PINNED_FILE).read_text()) == {"BAAI/bge-base-en-v1.5": "a" * 40}
    assert kio._S["attached"]["env"]["dev_run"] is True
    assert kio.use_pinned_models() == "repo"  # đã có file thì không gắn lại
    # chạy chính thức: không nhận bản DEV_RUN của NB02
    (ws / kio.PINNED_FILE).unlink()
    kio.init("nb", "emb", "o/r", "v-test", ws=ws, dev_run=False)
    with pytest.raises(kio.C2UError, match="DEV_RUN"):
        kio.use_pinned_models()


def test_run_sharded_cpu(env):
    ws, _, out = env
    kio.init("nb", "x", "o/r", "v-test", ws=ws)
    kio.run_sharded("probe", "--y", n=2, gpus=False, poll=1)
    logs = sorted((out / "logs").glob("*.log"))
    assert len(logs) == 2 and "--shard" in logs[0].read_text()
    with pytest.raises(kio.C2UError, match="shard"):
        kio.run_sharded("probe", "--fail", n=2, gpus=False, poll=1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
