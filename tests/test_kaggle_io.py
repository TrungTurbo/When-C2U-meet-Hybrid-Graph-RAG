"""Test hạ tầng Kaggle (SPEC §18) trên cây thư mục giả lập; không cần Kaggle hay dữ liệu thật."""
import json
import shutil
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
    _git_repo(ws, "| ĐX-01 | a | §1 | **Đã duyệt** (01/01/2026) |\n| ĐX-02 | b | §2 | Chờ duyệt |\n"
                  "| ĐX-23a | c | §13 | **Đã duyệt** (07/12/2026) |\n| ĐX-23b | d | §13 | Chờ duyệt |\n")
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


def test_official_run_pins_branch_to_commit(env, capsys):
    ws, _, out = env
    sha = subprocess.run(["git", "-C", str(ws), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(ws), "branch", "--show-current"],
                            capture_output=True, text=True).stdout.strip()
    kio.init("nb", "emb", "o/r", branch, ws=ws, dev_run=False)   # nhánh (như "main"): chạy chính thức được
    assert "CHÍNH THỨC" in capsys.readouterr().out
    assert kio._S["git_sha"] == sha and kio._S["ref_is_fixed"] is False
    kio.prepare_outputs("emb")
    (ws / "emb" / "a.txt").write_text("x")
    meta = kio.finalize()
    assert meta["git_sha"] == sha and meta["repo_ref"] == branch and meta["dev_run"] is False
    kio.init("nb", "emb", "o/r", "v-test", ws=ws, dev_run=False)   # tag: hợp lệ
    assert kio._S["ref_is_fixed"] is True
    # bản clone bị sửa thì không được gọi là chính thức
    (ws / "probe.py").write_text("print('sửa tay')\n")
    with pytest.raises(kio.C2UError, match="không sạch"):
        kio.init("nb", "emb", "o/r", branch, ws=ws, dev_run=False)
    kio.init("nb", "emb", "o/r", branch, ws=ws, dev_run=True)      # chạy thử thì vẫn cho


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


def test_require_approved_suffix_and_missing(env):
    ws, _, _ = env
    kio.init("nb", "x", "o/r", "v-test", ws=ws)
    kio.require_approved("ĐX-23a")
    with pytest.raises(kio.C2UError, match="chưa duyệt.*ĐX-23b"):
        kio.require_approved("ĐX-23a", "ĐX-23b")
    # mã cũ không còn dòng nào trong bảng: phải dừng, không được coi là đã duyệt
    with pytest.raises(kio.C2UError, match="Không có dòng.*ĐX-23"):
        kio.require_approved("ĐX-23")
    with pytest.raises(kio.C2UError, match="ĐX-02.*ĐX-99"):
        kio.require_approved("ĐX-02", "ĐX-99")


def test_real_spec_approvals_for_gd1(tmp_path, monkeypatch):
    """Bảng SPEC §16 thật: NB02 (bước từ chối), NB03 và NB04 chạy chính thức phải qua cổng duyệt."""
    from pathlib import Path
    repo = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    (ws / "Plan").mkdir(parents=True)
    (ws / "Plan" / "99_Dac_ta_cho_AI.md").write_text(
        (repo / "Plan" / "99_Dac_ta_cho_AI.md").read_text(encoding="utf-8"), encoding="utf-8")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                ["tag", "v-test"]):
        subprocess.run(["git", "-C", str(ws), *cmd], check=True)
    monkeypatch.chdir(ws)
    kio.init("nb", "x", "o/r", "v-test", ws=ws, dev_run=False)
    kio.require_approved("ĐX-06", "ĐX-07")              # NB03
    kio.require_approved("ĐX-22", "ĐX-23a", "ĐX-32")    # NB02, RUN_REFUSAL = True
    kio.require_approved("ĐX-02", "ĐX-08", "ĐX-09", "ĐX-11")  # NB04 (duyệt 08/12/2026)
    kio.require_approved("ĐX-05")                        # NB05 (duyệt 08/12/2026)
    kio.require_approved("ĐX-01", "ĐX-03", "ĐX-04", "ĐX-13", "ĐX-14", "ĐX-15", "ĐX-16", "ĐX-17", "ĐX-30")  # NB06, NB07
    kio.require_approved("ĐX-20", "ĐX-21", "ĐX-22", "ĐX-23b", "ĐX-24", "ĐX-26")  # NB08 (duyệt 08/12/2026)
    kio.require_approved("ĐX-18", "ĐX-19")              # NB10, NB11 (duyệt 08/12/2026)
    kio.require_approved("ĐX-27", "ĐX-28", "ĐX-29", "ĐX-31")  # GĐ6 (duyệt 09/12/2026)
    for code in ("ĐX-12", "ĐX-25", "ĐX-99"):           # không duyệt / thay thế / không có dòng
        with pytest.raises(kio.C2UError):
            kio.require_approved(code)


def test_require_code_stops_even_in_dev_run(env):
    ws, _, _ = env
    for dev in (False, True):
        kio.init("nb", "x", "o/r", "v-test", ws=ws, dev_run=dev)
        kio.require_code("probe.py")
        with pytest.raises(kio.C2UError, match="chưa có code.*src/c2u_core.py"):
            kio.require_code("probe.py", "src/c2u_core.py")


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


def test_pinned_models_from_official_nb02_like_later_notebooks(env):
    """Repo không commit models_pinned.json: NB06/08/09/13/14/15 lấy revision từ output NB02 chính thức của A."""
    ws, inp, out = env
    pins = {"BAAI/bge-base-en-v1.5": "a" * 40, "microsoft/Phi-4-mini-instruct": "b" * 40}

    def nb02(root, fp="fp1", dev=False, with_models=True):
        _fake_artifact(root, "env", ["env"], fp=fp, dev=dev)
        if with_models:
            (root / "env" / "models.json").write_text(json.dumps(pins))

    def fresh(dev_run=False):
        for p in (ws / kio.PINNED_FILE, ws / "env", ws / "processed_splits", ws / "manifests"):
            if p.is_symlink() or p.is_file():
                p.unlink()
        kio.init("nb", "emb_tf", "o/r", "v-test", ws=ws, dev_run=dev_run)

    _fake_artifact(inp / "split", "split", ["processed_splits", "manifests"], fp="fp1")
    # đúng thứ tự trong notebook: use_pinned_models() rồi attach(...)
    nb02(inp / "a_smoke")
    fresh()
    assert kio.use_pinned_models() == "env"
    kio.attach("split")
    assert json.loads((ws / kio.PINNED_FILE).read_text()) == pins
    kio.prepare_outputs("emb_tf")
    meta = kio.finalize()
    assert meta["upstream"]["env"]["notebook"] == "nb-env" and meta["upstream"]["env"]["dev_run"] is False
    assert meta["packages"]["pyyaml"] and "vllm" in meta["packages"]   # phiên bản gói được ghi lại
    assert meta["cpu"]["machine"] and "torch_cpu_capability" in meta["cpu"]   # loại CPU (SPEC §15.2)
    # notebook ở chế độ DEV_RUN (NB13–15 chọn stage) cũng dùng được bản chính thức
    fresh(dev_run=True)
    assert kio.use_pinned_models() == "env"
    # NB02 của B (MODE='env', không có bước pin) → dừng, nói rõ lý do
    shutil.rmtree(inp / "a_smoke")
    nb02(inp / "b_smoke", with_models=False)
    fresh()
    with pytest.raises(kio.C2UError, match="phải chạy bước 'pin'"):
        kio.use_pinned_models()
    # gắn cả NB02 của A và của B → dừng
    nb02(inp / "a_smoke")
    fresh()
    with pytest.raises(kio.C2UError, match="Chỉ giữ một"):
        kio.use_pinned_models()
    # NB02 tạo từ bộ split khác → attach split sau đó phải dừng
    shutil.rmtree(inp / "a_smoke"), shutil.rmtree(inp / "b_smoke")
    nb02(inp / "a_smoke", fp="fp_khac")
    fresh()
    kio.use_pinned_models()
    with pytest.raises(kio.C2UError, match="KHÁC nhau"):
        kio.attach("split")
    # quên gắn NB02 → dừng, chỉ đúng notebook cần gắn
    shutil.rmtree(inp / "a_smoke")
    fresh()
    with pytest.raises(kio.C2UError, match="c2u-02-smoke"):
        kio.use_pinned_models()


def test_run_sharded_cpu(env):
    ws, _, out = env
    kio.init("nb", "x", "o/r", "v-test", ws=ws)
    kio.run_sharded("probe", "--y", n=2, gpus=False, poll=1)
    logs = sorted((out / "logs").glob("*.log"))
    assert len(logs) == 2 and "--shard" in logs[0].read_text()
    kio.run_sharded("probe", "--z", n=2, gpus=False, poll=1)          # lượt 2 cùng module: không ghi đè log lượt 1
    names = sorted(p.name for p in (out / "logs").glob("*.log"))
    assert names == ["x_probe_run2_shard0of2.log", "x_probe_run2_shard1of2.log",
                     "x_probe_shard0of2.log", "x_probe_shard1of2.log"]
    assert "--y" in (out / "logs" / "x_probe_shard0of2.log").read_text()
    assert "--z" in (out / "logs" / "x_probe_run2_shard0of2.log").read_text()
    with pytest.raises(kio.C2UError, match="shard"):
        kio.run_sharded("probe", "--fail", n=2, gpus=False, poll=1)


def test_run_sharded_fail_fast_and_per_shard_time(env):
    """Shard 1 lỗi ngay: shard 0 (đang chạy dài) phải bị dừng, không chờ hết; thời gian ghi riêng từng shard."""
    import time
    ws, _, _ = env
    (ws / "probe2.py").write_text(
        "import sys, time\n"
        "i = sys.argv[sys.argv.index('--shard') + 1].split('/')[0]\n"
        "if '--fail' in sys.argv and i == '1':\n"
        "    sys.exit(3)\n"
        "time.sleep(2 if i == '1' else (120 if '--fail' in sys.argv else 0))\n")
    kio.init("nb", "x", "o/r", "v-test", ws=ws)
    kio.run_sharded("probe2", n=2, gpus=False, poll=1)
    sec = {c["cmd"][-1]: c["seconds"] for c in kio._S["commands"]}
    assert sec["0/2"] < sec["1/2"] and sec["1/2"] >= 2   # mỗi shard ghi thời gian của chính nó
    t = time.time()
    with pytest.raises(kio.C2UError, match=r"shard \[1\]"):
        kio.run_sharded("probe2", "--fail", n=2, gpus=False, poll=1)
    assert time.time() - t < 60   # shard 0 (ngủ 120s) đã bị dừng sớm


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
