"""Kiểm notebook trong notebooks/: mặc định chạy chính thức, ô khởi động giống nhau, kiểm đầu vào trước bước tốn GPU."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src import kaggle_io as kio

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = REPO_ROOT / "notebooks"
ALL = sorted(p.stem for p in NB_DIR.glob("*.ipynb"))
# Từ 09/12/2026 (sau khi chốt prereg) mọi notebook mặc định chạy chính thức, kể cả NB12–NB16 (chọn stage theo
# DEV_RUN): cổng tag + preflight chặn trước khi mở test.
OFFICIAL = list(ALL)
TEST_STAGE = ["12_final_test", "13_e2e_gen", "14_e2e_judge", "15_adversary", "16_robustness"]
CHECKS = re.compile(r"kio\.(attach|require_approved|require_tag|require_code|use_pinned_models)\(")
WORK = re.compile(r"kio\.(run_module|run_sharded)\(")


def _cells(name: str) -> list[dict]:
    return json.loads((NB_DIR / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def _src(cell: dict) -> str:
    return "".join(cell["source"])


def _config(name: str) -> dict:
    ns: dict = {}
    exec(_src(_cells(name)[1]), ns)
    return ns


def test_all_notebooks_present_and_parse():
    assert len(ALL) == 17
    boot = {_src(_cells(n)[2]) for n in ALL}
    assert len(boot) == 1 and "KHỞI ĐỘNG CHUẨN" in boot.pop()   # ô khởi động giống hệt nhau
    for n in ALL:
        for c in _cells(n):
            if c["cell_type"] == "code":
                ast.parse(_src(c))


@pytest.mark.parametrize("name", OFFICIAL)
def test_default_is_official_run(name):
    cfg = _config(name)
    assert cfg["DEV_RUN"] is False and cfg["REPO_REF"] == "main"
    assert "Mặc định là **chạy chính thức**" in _src(_cells(name)[0])


@pytest.mark.parametrize("name", TEST_STAGE)
def test_test_stage_only_behind_both_tags(name):
    """Notebook mở tập test: STAGE = test khi chính thức, và hai tag đứng trước bước chạy đầu tiên."""
    cfg = _config(name)
    assert cfg["DEV_RUN"] is False and cfg["STAGE"] == "test"
    ns = {}
    exec(_src(_cells(name)[1]).replace("DEV_RUN  = False", "DEV_RUN  = True"), ns)
    assert ns["STAGE"] in ("selection", "confirmation")          # chạy thử không chạm test
    src = "".join(_src(c) for c in _cells(name) if c["cell_type"] == "code")
    run = WORK.search(src).start()
    for tag in ("lock-ext", "prereg-test"):
        assert -1 < src.find(f'kio.require_tag("{tag}")') < run, tag


@pytest.mark.parametrize("name", ALL)
def test_artifact_key_registered(name):
    cfg = _config(name)
    assert kio.PRODUCERS.get(cfg["ARTIFACT"]) == cfg["NOTEBOOK"]


@pytest.mark.parametrize("name", ALL)
def test_checks_before_first_heavy_step(name):
    """attach / require_* / use_pinned_models phải đứng trước run_module/run_sharded đầu tiên."""
    lines = [l for c in _cells(name)[3:] if c["cell_type"] == "code" for l in _src(c).splitlines()]
    first_work = next((i for i, l in enumerate(lines) if WORK.search(l)), len(lines))
    late = [l.strip() for l in lines[first_work:] if CHECKS.search(l)]
    assert not late, late


@pytest.mark.parametrize("name", ALL)
def test_require_code_matches_header_and_work(name):
    """ĐX-A: ô làm việc đầu tiên mở đầu bằng kio.require_code(...) đúng bằng dòng 'Module cần có',
    và mọi module / file test mà notebook chạy đều nằm trong danh sách đó."""
    row = next(l for l in _cells(name)[0]["source"] if l.startswith("| Module cần có |"))
    header = [m if "/" in m else f"src/{m}" for m in re.findall(r"`([^`]+\.py)`", row)]
    work = next(c for c in _cells(name)[3:] if c["cell_type"] == "code")
    call = ast.parse(_src(work)).body[0]
    assert ast.unparse(call.value.func) == "kio.require_code", _src(work)[:80]
    listed = [a.value for a in call.value.args]
    assert listed == header
    code = "".join(_src(c) for c in _cells(name)[3:] if c["cell_type"] == "code")
    used = {f"src/{m}.py" for m in re.findall(r'kio\.run_(?:module|sharded)\("src\.(\w+)"', code)}
    used |= set(re.findall(r"tests/\w+\.py", code))
    assert used <= set(listed), used - set(listed)


@pytest.mark.parametrize("name", ALL)
def test_model_notebooks_list_nb02_input(name):
    """Repo không commit models_pinned.json: notebook nào gọi use_pinned_models phải ghi c2u-02-smoke ở dòng Đầu vào."""
    code = "".join(_src(c) for c in _cells(name)[3:] if c["cell_type"] == "code")
    if "kio.use_pinned_models(" not in code:
        return
    row = next(l for l in _cells(name)[0]["source"] if l.startswith("| Đầu vào |"))
    assert "`c2u-02-smoke`" in row, row


def test_nb02_refusal_on_by_default_for_account_a():
    cfg = _config("02_smoke")
    assert cfg["MODE"] == "full" and cfg["RUN_REFUSAL"] is True
    ns: dict = {}
    exec(_src(_cells("02_smoke")[1]).replace('MODE        = "full"', 'MODE        = "env"'), ns)
    assert ns["RUN_REFUSAL"] is False   # tài khoản B không cần Input NB01


# ----------------------------------------------------------------------------- NB02 trên Kaggle giả lập

def _fake_kaggle(tmp_path, monkeypatch, dev_split: bool):
    ws, inp, out = tmp_path / "ws", tmp_path / "input", tmp_path / "working"
    inp.mkdir(), out.mkdir()
    shutil.copytree(REPO_ROOT / "configs", ws / "configs")
    shutil.copytree(REPO_ROOT / "src", ws / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (ws / "Plan").mkdir()
    shutil.copy(REPO_ROOT / "Plan" / "99_Dac_ta_cho_AI.md", ws / "Plan")
    for cmd in (["init", "-q", "-b", "main"], ["add", "."],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(ws), *cmd], check=True)
    split = inp / "c2u-01-split"
    for f in ("processed_splits", "manifests"):
        (split / f).mkdir(parents=True)
        (split / f / "x.txt").write_text(f)
    (split / kio.ARTIFACT_FILE).write_text(json.dumps({
        "artifact": "split", "notebook": "c2u-01-split", "run_id": "r", "git_sha": "abc", "dev_run": dev_split,
        "split_fingerprint": "d54f4382", "folders": ["processed_splits", "manifests"], "files_sha256": {}}))
    monkeypatch.setattr(kio, "INPUT_ROOT", inp)
    monkeypatch.setattr(kio, "OUTPUT_ROOT", out)
    monkeypatch.chdir(ws)
    calls: list = []
    monkeypatch.setattr(kio, "run_module", lambda *a, **k: calls.append(a))
    return ws, out, calls


def _run_nb02(ws):
    cells = _cells("02_smoke")
    ns: dict = {}
    exec(_src(cells[1]), ns)
    kio.init(notebook=ns["NOTEBOOK"], artifact=ns["ARTIFACT"], repo=ns["REPO"], repo_ref=ns["REPO_REF"],
             ws=ws, dev_run=ns["DEV_RUN"])
    ns.update(kio=kio, WS=ws)
    for c in cells[3:]:
        if c["cell_type"] == "code":
            exec(_src(c), ns)
    return ns


def test_nb02_rejects_dev_split_before_any_gpu_step(tmp_path, monkeypatch):
    ws, _, calls = _fake_kaggle(tmp_path, monkeypatch, dev_split=True)
    with pytest.raises(kio.C2UError, match="DEV_RUN"):
        _run_nb02(ws)
    assert calls == []   # dừng trước cả bước env, chưa đụng GPU


def test_nb02_official_run_end_to_end(tmp_path, monkeypatch):
    ws, out, calls = _fake_kaggle(tmp_path, monkeypatch, dev_split=False)
    ns = _run_nb02(ws)
    assert [a[1] for a in calls] == ["env", "pin", "encoders", "llms", "refusal"]
    meta = json.loads((out / kio.ARTIFACT_FILE).read_text())
    assert meta["dev_run"] is False and meta["repo_ref"] == "main" and len(meta["git_sha"]) == 40
    assert meta["split_fingerprint"] == "d54f4382" and meta["extra"]["run_refusal"] is True
    assert ns["meta"] == meta


def _call_args(src: str, func: str) -> list[list[str]]:
    """Đối số chuỗi của mọi lời gọi `kio.<func>(...)` trong mã một notebook."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == func:
            out.append([a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)])
    return out


@pytest.mark.parametrize("name, module", [("10_hybrid", "hybrid_retriever"), ("11_graph", "graph_retriever")])
def test_results_written_inside_exported_folder(name, module):
    """NB10 lần 1 (bfdc229): thiếu --out → CSV rơi vào results/dense, ngoài output Kaggle; chỉ còn lock."""
    import importlib
    src = "\n".join(_src(c) for c in _cells(name) if c["cell_type"] == "code")
    (folders,) = _call_args(src, "prepare_outputs")
    (args,) = [a[1:] for a in _call_args(src, "run_module") if a and a[0] == f"src.{module}"]
    a = importlib.import_module(f"src.{module}").build_parser().parse_args(args)
    for p in (a.out, a.lock):
        assert any(Path(p).is_relative_to(f) for f in folders), f"{p} nằm ngoài {folders}"


def test_nb12_official_opens_test_only_behind_tags():
    cfg = _config("12_final_test")
    assert cfg["STAGE"] == "test"
    src = "".join(_src(c) for c in _cells("12_final_test"))
    gate, run = src.index('kio.require_tag("prereg-test")'), src.index("kio.run_module")
    assert gate < run and 'kio.require_tag("lock-ext")' in src


def test_nb13_official_opens_test_only_behind_tags():
    cfg = _config("13_e2e_gen")
    assert cfg["STAGE"] == "test" and tuple(cfg["DATASETS"]) == ("tofu", "arxiv")
    assert kio.PRODUCERS[cfg["ARTIFACT"]] == cfg["NOTEBOOK"]
    src = "".join(_src(c) for c in _cells("13_e2e_gen"))
    run = src.index("kio.run_sharded")
    assert src.rindex("for DATASET in DATASETS:", 0, run) < run   # mỗi dataset một lượt run_sharded
    assert src.index('kio.require_tag("prereg-test")') < run and src.index('kio.require_tag("lock-ext")') < run


@pytest.mark.parametrize("dataset", ["tofu", "arxiv"])
def test_nb13_outputs_inside_exported_folders(dataset):
    from src import eval_e2e as e
    src = "\n".join(_src(c) for c in _cells("13_e2e_gen") if c["cell_type"] == "code").replace("{DATASET}", dataset)
    (folders,) = _call_args(src.replace('f"', '"'), "prepare_outputs")
    (args,) = [a[1:] for a in _call_args(src, "run_sharded") if a and a[0] == "src.eval_e2e"]
    assert args == ["--step", "generate", "--datasets", "--stage"]   # DATASET, STAGE là biến
    a = e.build_parser().parse_args(["--step", "generate", "--datasets", dataset, "--stage", "test"])
    paths = [e.answers_path(Path(a.out), dataset, "test", f"{dataset}_seed1_bge"),
             Path(a.llm_cache_root) / f"e2e_gen_{dataset}" / "gen_test_shard0of2.jsonl"]
    for p in paths:
        assert any(p.is_relative_to(f) for f in folders), f"{p} nằm ngoài {folders}"


def test_nb14_to_nb17_module_commands_parse_and_outputs_exported():
    """Lệnh trong notebook phải đúng CLI của module, và file kết quả nằm trong thư mục được export."""
    from src import eval_e2e as e, eval_multi_turn_adversary as adv, eval_profile_robustness as rb
    from src import generate_final_report as rep
    src14 = "\n".join(_src(c) for c in _cells("14_e2e_judge") if c["cell_type"] == "code")
    (f14,) = _call_args(src14, "prepare_outputs")
    calls = [a[1:] for a in _call_args(src14, "run_sharded") + _call_args(src14, "run_module") if a and a[0] == "src.eval_e2e"]
    assert calls == [["--step", "judge", "--stage"], ["--step", "score", "--stage"]]
    a = e.build_parser().parse_args(["--step", "judge", "--stage", "test"])
    for p in (e.judged_path(Path(a.judge_dir), "test", "tofu_seed1_bge"), Path(a.results_dir) / "summary_e2e_test.csv",
              Path(a.annotation_dir) / "sample_test.jsonl", Path(a.llm_cache_root) / "e2e_judge" / "x.jsonl"):
        assert any(p.is_relative_to(f) for f in f14), p

    src15 = "\n".join(_src(c) for c in _cells("15_adversary") if c["cell_type"] == "code")
    for ds in ("tofu", "arxiv"):
        (f15,) = _call_args(src15.replace("{DATASET}", ds).replace('f"', '"'), "prepare_outputs")
        a = adv.build_parser().parse_args(["--datasets", "tofu", "arxiv", "--stage", "test"])
        for p in (adv.out_dir_for(Path(a.out), ds) / "adv_h5_test.csv", Path(a.llm_cache_root) / f"adv_{ds}" / "x.jsonl"):
            assert any(p.is_relative_to(f) for f in f15), p

    src16 = "\n".join(_src(c) for c in _cells("16_robustness") if c["cell_type"] == "code")
    (f16, *_rest) = _call_args(src16, "prepare_outputs")
    a = rb.build_parser().parse_args(["--stage", "test", "--summarize"])
    assert any((Path(a.out) / "summary_robust_test.csv").is_relative_to(f) for f in f16)
    assert rb.unit_file(Path(a.out), "test", "u").is_relative_to(f16[0])

    src17 = "\n".join(_src(c) for c in _cells("17_report") if c["cell_type"] == "code")
    (f17,) = _call_args(src17, "prepare_outputs")
    assert any(Path(rep.build_parser().parse_args([]).out).is_relative_to(f) for f in f17)
    assert "adv" in _call_args(src17, "attach")[0]
