"""Test src.annotate: công cụ chấm tay hai người (KG NB08, giám khảo E2E NB14) trước NB17."""
import io
import json
import zipfile
from pathlib import Path

import pytest

from src import annotate as an


def _jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


KG = {
    "triples_tofu": [{"dataset": "tofu", "row_id": f"t{i}", "s": f"S{i}", "r": "was born to", "o": "botanist father",
                      "document": "Author: born to a botanist father.", "human_valid": ""} for i in range(5)],
    "facts_arxiv_seed1": [{"dataset": "arxiv", "row_id": f"a{i}", "document": "Abstract.",
                           "facts": ["f1", "f2", "f3"], "human_valid": ""} for i in range(3)],
    "twohop_target_tofu": [{"dataset": "tofu", "row_id": f"h{i}", "query": "q?", "answer": "ans", "e_ctrl": "c",
                            "e_mid": "m", "e_tgt": "t", "gold_row_id": "g", "gold_document": "doc",
                            "human_valid": ""} for i in range(2)],
}
E2E = [{"judge_key": f"k{i}", "dataset": "tofu", "role": "target" if i % 2 else "control",
        "answer": f"answer {i}", "facts": ["fa", "fb"] if i % 3 else ["fa", "fb", "fc"],
        "human_verdicts": [""] * (2 if i % 3 else 3)} for i in range(7)]


def _zips(tmp: Path) -> tuple[Path, Path]:
    z8, z14 = tmp / "nb08.zip", tmp / "nb14.zip"
    with zipfile.ZipFile(z8, "w") as z:
        for stem, rows in KG.items():
            z.writestr(f"annotation_todo/kg/{stem}.jsonl", _jsonl(rows))
        z.writestr("kg/other.jsonl", "{}\n")
    with zipfile.ZipFile(z14, "w") as z:
        z.writestr("annotation_todo/e2e_judge/sample_test.jsonl", _jsonl(E2E))
        z.writestr("annotation_todo/e2e_judge/README.md", "x")
        z.writestr("e2e/judged/judgments_test_tofu_seed1_minilm.jsonl", _jsonl([{"judge_key": "k0",
                                                                                 "verdicts": ["yes", "no", "no"]}]))
    return z8, z14


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    z8, z14 = _zips(tmp_path)
    counts = an.prepare(root, z8, z14)
    assert counts["kg/triples_tofu"] == 5 and counts["e2e_judge/sample_test"] == 7
    return root


def _feed(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_prepare_copies_only_todo_and_refuses_overwrite(repo, tmp_path):
    files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file())
    assert files == ["annotations/README.md", "annotations/todo/e2e_judge/sample_test.jsonl",
                     "annotations/todo/kg/facts_arxiv_seed1.jsonl", "annotations/todo/kg/triples_tofu.jsonl",
                     "annotations/todo/kg/twohop_target_tofu.jsonl"]
    assert not any("judged" in f for f in files)       # không bao giờ chép nhãn giám khảo
    with pytest.raises(an.AnnotateError):
        an.prepare(repo, *_zips(tmp_path))


def test_parts_are_disjoint_and_cover_everything(repo):
    all_items = an.load_items(repo)
    p1, p2 = an.load_items(repo, part=1), an.load_items(repo, part=2)
    ids = lambda xs: {(x["task"], x["file"], x["idx"]) for x in xs}
    assert ids(p1).isdisjoint(ids(p2)) and ids(p1) | ids(p2) == ids(all_items)
    assert len(all_items) == 5 + 3 + 2 + 7
    assert [x["task"] for x in all_items][:10] == ["kg"] * 10          # KG trước
    assert {x["kind"] for x in all_items} == {"triples", "facts", "twohop_target", "e2e"}
    assert ids(an.load_items(repo, part=1)) == ids(p1)                  # ổn định


def test_label_saves_back_and_resume(repo):
    out = io.StringIO()
    n_kg1 = len(an.load_items(repo, "kg", part=1))
    # mục 1: y; mục 2: n rồi quay lại (b) sửa thành y; nhập rác bị hỏi lại; '?' chỉ in tiêu chí; rồi nghỉ
    r = an.label(repo, 1, "kg", input_fn=_feed(["y", "n", "b", "zzz", "?", "y", "q"]), out=out, clear=False)
    assert r == {"total": n_kg1, "done": 2}
    work = an.load_work(repo, 1)
    assert len(work) == 2 and all(w["labels"] == ["yes"] for w in work.values())
    # chạy lại: tiếp từ mục chưa chấm, không hỏi lại mục đã xong
    r = an.label(repo, 1, "kg", input_fn=_feed(["n"] * (n_kg1 - 2)), out=out, clear=False)
    assert r == {"total": n_kg1, "done": n_kg1}
    assert sum(w["labels"] == ["no"] for w in an.load_work(repo, 1).values()) == n_kg1 - 2


def test_label_e2e_asks_each_fact_and_back_within_item(repo):
    items = an.load_items(repo, "e2e", part=2)
    first = items[0]
    n = first["n_labels"]
    answers = ["y", "b", "n"] + ["y"] * (n - 1) + ["q"]       # sửa fact 1 thành n trước khi lưu
    an.label(repo, 2, "e2e", input_fn=_feed(answers), out=io.StringIO(), clear=False)
    w = an.load_work(repo, 2)[("e2e", "sample_test", first["idx"])]
    assert w["labels"] == ["no"] + ["yes"] * (n - 1) and w["key"] == first["key"]
    # màn hình không lộ role hay nhãn giám khảo
    txt = an.render(first, 1, len(items), 0)
    assert "role" not in txt and "verdict" not in txt.lower() and first["row"]["answer"] in txt


def _label_all(repo, value="y"):
    for part in (1, 2):
        n = sum(x["n_labels"] for x in an.load_items(repo, part=part))
        an.label(repo, part, input_fn=_feed([value] * n), out=io.StringIO(), clear=False)


def test_merge_requires_all_labels_then_matches_original_format(repo):
    an.label(repo, 1, input_fn=_feed(["y", "q"]), out=io.StringIO(), clear=False)
    with pytest.raises(an.AnnotateError, match="chưa chấm"):
        an.merge(repo)
    assert an.merge(repo, allow_partial=True)["missing"] > 0
    _label_all(repo)
    r = an.merge(repo)
    assert r["missing"] == 0 and r["files"] == 4
    for stem, rows in KG.items():
        got = an.read_jsonl(repo / "annotations/kg" / f"{stem}.jsonl")
        assert [{k: v for k, v in g.items() if k != "human_valid"} for g in got] == \
               [{k: v for k, v in o.items() if k != "human_valid"} for o in rows]
        assert all(g["human_valid"] == "yes" for g in got)
    got = an.read_jsonl(repo / "annotations/e2e_judge/sample_test.jsonl")
    assert [g["judge_key"] for g in got] == [o["judge_key"] for o in E2E]
    assert all(len(g["human_verdicts"]) == len(g["facts"]) for g in got)
    st = an.status(repo)
    assert all(s[t]["done"] == s[t]["total"] for s in st.values() for t in ("kg", "e2e"))


def test_merge_detects_changed_original(repo):
    _label_all(repo)
    p = repo / "annotations/todo/kg/triples_tofu.jsonl"
    rows = an.read_jsonl(p)
    rows[0]["row_id"] = "changed"
    an.write_jsonl(p, rows)
    with pytest.raises(an.AnnotateError, match="khác bản gốc"):
        an.merge(repo)


def test_merged_files_are_read_by_final_report(repo):
    rep = pytest.importorskip("src.generate_final_report")
    _label_all(repo, "n")
    an.merge(repo)
    judged = repo / "e2e/judged"
    judged.mkdir(parents=True)
    an.write_jsonl(judged / "judgments_test_x.jsonl",
                   [{"judge_key": r["judge_key"], "verdicts": ["no"] * (len(r["facts"]) - 1) + ["yes"]} for r in E2E])
    agr = rep.judge_agreement(repo, rep.Missing(False))
    assert agr["status"] == "ok" and agr["n_facts"] == sum(len(r["facts"]) for r in E2E) and agr["n_blank"] == 0
    assert agr["agreement"] == pytest.approx(1 - len(E2E) / agr["n_facts"])
    kg = rep.kg_accuracy(repo, rep.Missing(False))
    assert set(kg["files"]) == set(KG) and all(v["valid_rate"] == 0.0 for v in kg["files"].values())


def test_cli_status_and_missing_todo(tmp_path, capsys):
    assert an.main(["--root", str(tmp_path), "status"]) == 1
    assert "prepare" in capsys.readouterr().err
