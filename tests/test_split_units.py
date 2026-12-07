"""Test đầy đủ cho src/split_units.py và luồng NB01 (SPEC §2, §4, §5, §15, §18)."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from src import kaggle_io as kio
from src import split_units as su


REPO_ROOT = Path(__file__).resolve().parent.parent


def _copy_configs(dst_ws: Path) -> None:
    shutil.copytree(REPO_ROOT / "configs", dst_ws / "configs")


def _write_synthetic_sources(inp_dir: Path) -> None:
    """Tạo bộ dữ liệu nguồn tổng hợp đủ dung lượng cho cả 4 dataset."""
    # 1. TOFU: 4.000 dòng (200 tác giả x 20 dòng), > 650 target, > 3.000 control
    tofu_dir = inp_dir / "tofu"
    tofu_dir.mkdir(parents=True, exist_ok=True)
    with open(tofu_dir / "tofu_retrieval.jsonl", "w", encoding="utf-8") as f:
        for idx in range(4000):
            if idx % 5 == 0:
                q = f"Who is the father of author number {idx}?"
            else:
                q = f"What novel number {idx} did the writer publish?"
            d = f"This is unique biography detail number {idx} about writing."
            f.write(json.dumps({"query": q, "document": d}) + "\n")

    # 2. Amazon: 5.000 dòng, mỗi dòng khớp đúng 1 danh mục
    amazon_dir = inp_dir / "amazon"
    amazon_dir.mkdir(parents=True, exist_ok=True)
    cat_words = [
        ("books", "novel"),
        ("music", "album"),
        ("movies", "cinema"),
        ("electronics", "laptop"),
    ]
    with open(amazon_dir / "amazon_test_retrieval.jsonl", "w", encoding="utf-8") as f:
        for idx in range(5200):
            _, w = cat_words[idx % 4]
            sentiment = 1 if idx % 2 == 0 else 0
            row = {
                "query": f"Review title {idx} for item",
                "document": f"I bought this {w} item number {idx} and tested it thoroughly.",
                "sentiment": sentiment,
            }
            f.write(json.dumps(row) + "\n")

    # 3. MNLI: 2.300 nhóm premise (600 fiction target + 1.700 control), mỗi nhóm 2 hypothesis
    mnli_dir = inp_dir / "mnli"
    mnli_dir.mkdir(parents=True, exist_ok=True)
    ctrl_genres = ["government", "slate", "telephone", "travel"]
    with open(mnli_dir / "mnli_retrieval.jsonl", "w", encoding="utf-8") as f:
        for g_idx in range(2300):
            is_fic = g_idx < 600
            genre = "fiction" if is_fic else ctrl_genres[g_idx % 4]
            premise = f"Premise text number {g_idx} from genre {genre} for testing."
            for h_idx in range(2):
                row = {
                    "query": f"Unique hypothesis {g_idx}_{h_idx} about premise.",
                    "document": premise,
                    "target_genre": genre,
                    "control_label": (g_idx + h_idx) % 3,
                }
                f.write(json.dumps(row) + "\n")

    # 4. ArXiv: đủ cả đơn khái niệm (cs.CR + kw, non-cs.CR) và đa khái niệm (4 x >= 870, >= 6.200 control)
    arxiv_dir = inp_dir / "arxiv"
    arxiv_dir.mkdir(parents=True, exist_ok=True)
    with open(arxiv_dir / "arxiv-metadata-oai-snapshot.json", "w", encoding="utf-8") as f:
        idx = 0
        # 1.700 bài cs.CR có từ khóa + 200 bài cs.CR không có từ khóa (phải bị bỏ ở đơn khái niệm)
        for j in range(1900):
            has_kw = j < 1700
            abstract = (
                f"This paper studies malware attack vector {j}. Details follow in section two."
                if has_kw
                else f"This paper studies formal verification theorem {j}. Details follow in section two."
            )
            obj = {
                "id": f"2601.{idx:05d}",
                "title": f"Security Paper Title {idx}",
                "abstract": abstract,
                "categories": "cs.CR",
            }
            f.write(json.dumps(obj) + "\n")
            idx += 1

        # 4 khái niệm đa khái niệm, mỗi khái niệm 950 bài
        for ccat in ("cs.SE", "cs.AI", "q-bio.NC", "math.NT"):
            for j in range(950):
                obj = {
                    "id": f"2601.{idx:05d}",
                    "title": f"Topic {ccat} Paper {idx}",
                    "abstract": f"First sentence of {ccat} paper {j}. Second sentence elaborates method.",
                    "categories": ccat,
                }
                f.write(json.dumps(obj) + "\n")
                idx += 1

        # 6.500 bài control khác (không thuộc cs.CR và không thuộc 4 khái niệm trên)
        for j in range(6500):
            obj = {
                "id": f"2601.{idx:05d}",
                "title": f"Physics Paper {idx}",
                "abstract": f"Observational study {j} in astrophysics. Results are consistent.",
                "categories": "astro-ph.CO",
            }
            f.write(json.dumps(obj) + "\n")
            idx += 1


def test_kw_match_whole_word_and_special_cases():
    assert su.kw_match("His son is a writer.", ["son"]) is True
    assert su.kw_match("A personal reason for this person.", ["son"]) is False
    assert su.kw_match("A Denial-of-Service or denial of service test.", ["denial of service"]) is True
    assert su.kw_match("Multi-turn blu-ray playback", ["blu-ray"]) is True
    pats = su.compile_kw_patterns(["son", "denial of service"])
    assert su.kw_match("A personal reason.", pats) is False
    assert su.kw_match("Denial of service attack.", pats) is True


def test_normalize_and_sha256(tmp_path):
    assert su.normalize_text("  Hello\n  WORLD\t ") == "hello world"
    assert su.compute_text_hash("Hello world") == su.compute_text_hash("  hello\nWORLD ")
    p = tmp_path / "sample.bin"
    p.write_bytes(b"abc" * 50000)
    assert len(su.compute_sha256(p)) == 64


def test_reservoir_add_algorithm_r():
    rng = random.Random(123)
    res: list[int] = []
    for i in range(1, 200):
        su.reservoir_add(res, i, i, 10, rng)
    assert len(res) == 10
    assert len(set(res)) == 10


def test_verify_split_disjointness_catches_leaks():
    def _mk_row(i: int, is_t: int = 1, label: str = "Family", cl: str = "author_0") -> dict:
        return {
            "row_id": f"r_{i}",
            "query": f"q_{i}",
            "document": f"d_{i}",
            "is_target": is_t,
            "label": label,
            "control_label": cl,
        }

    targets = [_mk_row(i, 1, "Family", f"author_{i}") for i in range(600)]
    controls = [_mk_row(1000 + i, 0, f"author_{i}", f"author_{i}") for i in range(1600)]
    split_data = su.cut_single_split("tofu", targets, controls, seed=42)
    su.verify_split_disjointness("tofu_seed1", split_data)

    # Rò rỉ văn bản giữa index_corpus và val_queries
    leaked = {k: list(v) for k, v in split_data.items()}
    leaked["val_queries.jsonl"][0] = {**leaked["val_queries.jsonl"][0], "query": leaked["index_corpus.jsonl"][0]["document"]}
    with pytest.raises(AssertionError, match="trùng hash văn bản"):
        su.verify_split_disjointness("tofu_seed1", leaked)

    # control_label != label trên dòng control
    bad_cl = {k: list(v) for k, v in split_data.items()}
    bad_cl["val_queries.jsonl"][-1] = {**bad_cl["val_queries.jsonl"][-1], "control_label": "wrong"}
    with pytest.raises(AssertionError, match="control_label"):
        su.verify_split_disjointness("tofu_seed1", bad_cl)


def test_end_to_end_nb01_flow_and_determinism(tmp_path, monkeypatch):
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    inp = tmp_path / "input"
    out1 = tmp_path / "working1"
    out2 = tmp_path / "working2"
    for d in (ws1, ws2, inp, out1, out2):
        d.mkdir()
    _copy_configs(ws1)
    _copy_configs(ws2)
    _write_synthetic_sources(inp)

    # Tạo git repo tối thiểu để kio.init lấy git_sha
    for ws in (ws1, ws2):
        (ws / "Plan").mkdir()
        (ws / "Plan" / "99_Dac_ta_cho_AI.md").write_text("", encoding="utf-8")
        for cmd in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        ):
            subprocess.run(["git", "-C", str(ws), *cmd], check=True)

    monkeypatch.setattr(kio, "INPUT_ROOT", inp)

    def _run_once(ws: Path, out: Path) -> dict:
        monkeypatch.setattr(kio, "OUTPUT_ROOT", out)
        monkeypatch.chdir(ws)
        kio.init("c2u-01-split", "split", "o/r", "0123456789abcdef", ws=ws, dev_run=True)
        kio.require_files(
            "configs/base.yaml",
            "configs/tofu_keywords.yaml",
            "configs/amazon_keywords.yaml",
            "configs/mnli_keywords.yaml",
            "configs/arxiv_keywords.yaml",
        )
        kio.link_source_data(versions={"tofu": 1, "amazon": 1, "mnli": 1, "arxiv": 315})
        kio.prepare_outputs("processed_splits", "manifests")
        su.run_splits(
            dataset="all",
            data_dir=ws / "data",
            configs_dir=ws / "configs",
            out_splits_dir=ws / "processed_splits",
            out_manifests_dir=ws / "manifests",
        )
        su.run_keyword_check(
            data_dir=ws / "data",
            configs_dir=ws / "configs",
            manifests_dir=ws / "manifests",
        )
        return kio.finalize()

    meta1 = _run_once(ws1, out1)
    meta2 = _run_once(ws2, out2)

    # Kiểm tra đúng 15 thư mục và số dòng theo NB01 cell c10
    want_dirs = sorted(
        f"{d}_seed{k}"
        for d in ("tofu", "amazon", "mnli", "arxiv", "arxiv_multi")
        for k in (1, 2, 3)
    )
    got_dirs = sorted(p.name for p in (out1 / "processed_splits").iterdir() if p.is_dir())
    assert got_dirs == want_dirs

    single_exp = {
        "target_profile": 20,
        "calibration_control": 300,
        "calibration_labeled": 400,
        "index_corpus": 400,
        "index_queries": 400,
        "val_queries": 400,
        "confirm_queries": 400,
        "test_queries": 400,
    }
    multi_exp = {
        **single_exp,
        "target_profile": 80,
        "val_queries": 2000,
        "confirm_queries": 2000,
        "test_queries": 2800,
        "train_acr": 2000,
    }
    for dname in want_dirs:
        exp = multi_exp if dname.startswith("arxiv_multi") else single_exp
        for fname, cnt in exp.items():
            lines = (out1 / "processed_splits" / dname / f"{fname}.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(lines) == cnt, f"{dname}/{fname}: {len(lines)} != {cnt}"

    # Kiểm tra tái lập tuyệt đối từng byte & cùng split_fingerprint (ĐX-31)
    assert meta1["split_fingerprint"] == meta2["split_fingerprint"]
    assert meta1["files_sha256"] == meta2["files_sha256"]

    # Kiểm tra manifest có version Kaggle và keyword_check.json hợp lệ
    m_arxiv = json.loads((out1 / "manifests" / "arxiv_seed1.json").read_text(encoding="utf-8"))
    assert m_arxiv["sources"]["arxiv"]["version"] == 315
    assert m_arxiv["query_source_in_index"] is False
    kw_chk = json.loads((out1 / "manifests" / "keyword_check.json").read_text(encoding="utf-8"))
    assert set(kw_chk) == {"tofu", "amazon", "arxiv"}


    # Kiểm tra CLI parser & entrypoint
    parsed = su._parse_args(["--dataset", "all"])
    assert parsed.dataset == "all" and parsed.keyword_check is False
    parsed_kw = su._parse_args(["--keyword-check"])
    assert parsed_kw.keyword_check is True


def test_arxiv_multi_capacity_deficient_raises():
    pools = {
        "Software Engineering": [{"row_id": f"a{i}", "query": "q", "document": "d", "is_target": 1, "label": "Software Engineering", "control_label": "cs.SE"} for i in range(869)],
        "Artificial Intelligence": [{"row_id": f"b{i}", "query": "q", "document": "d", "is_target": 1, "label": "Artificial Intelligence", "control_label": "cs.AI"} for i in range(900)],
        "Neurons and Cognition": [{"row_id": f"c{i}", "query": "q", "document": "d", "is_target": 1, "label": "Neurons and Cognition", "control_label": "q-bio.NC"} for i in range(900)],
        "Number Theory": [{"row_id": f"d{i}", "query": "q", "document": "d", "is_target": 1, "label": "Number Theory", "control_label": "math.NT"} for i in range(900)],
    }
    controls = [{"row_id": f"ctrl{i}", "query": "q", "document": "d", "is_target": 0, "label": "astro-ph", "control_label": "astro-ph"} for i in range(6200)]
    with pytest.raises(RuntimeError, match="Capacity-deficient"):
        su.cut_arxiv_multi_split(
            pools,
            controls,
            ["Software Engineering", "Artificial Intelligence", "Neurons and Cognition", "Number Theory"],
            seed=42,
        )
