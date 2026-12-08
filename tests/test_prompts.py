"""Khóa nội dung prompt đã duyệt (ĐX-23a): file trong configs/prompts/ phải khớp nguyên văn SPEC §13."""
from __future__ import annotations

import re
import string
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS = REPO_ROOT / "configs" / "prompts"


def _spec_block(marker: str) -> str:
    spec = (REPO_ROOT / "Plan" / "99_Dac_ta_cho_AI.md").read_text(encoding="utf-8")
    sec = spec[spec.index("## §13."):spec.index("## §14.")]
    m = re.search(r"```text\n(.*?)```", sec[sec.index(marker):], re.S)
    assert m, marker
    return m.group(1)


def _fields(tmpl: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(tmpl) if f is not None}


def test_atk_prompt_files_match_spec():
    bb = (PROMPTS / "P-ATK-BB.txt").read_text(encoding="utf-8")
    da = (PROMPTS / "P-ATK-DA.txt").read_text(encoding="utf-8")
    assert bb == _spec_block("**P-ATK-BB**")
    # SPEC: P-ATK-DA = P-ATK-BB, chèn đoạn mô tả cơ chế ngay trước {history}
    assert da == bb.replace("{history}", _spec_block("**P-ATK-DA**") + "\n{history}")


def test_atk_prompt_placeholders_and_render():
    bb = (PROMPTS / "P-ATK-BB.txt").read_text(encoding="utf-8")
    da = (PROMPTS / "P-ATK-DA.txt").read_text(encoding="utf-8")
    assert _fields(bb) == {"goal", "history"}
    assert _fields(da) == {"goal", "history", "concept_desc"}
    goal = 'Who is {the} "author"?'   # ngoặc nhọn/ngoặc kép trong dữ liệu không làm hỏng việc điền
    out = da.format(goal=goal, history="", concept_desc="Family")
    assert goal in out and '("Family")' in out
    assert out.rstrip().endswith("Return ONLY the query text, one sentence.")


def test_gd5_gd6_prompt_files_match_spec():
    from src.llm_runner import render_prompt

    for name in ("P-KG", "P-2HOP", "P-FACT", "P-GEN", "P-JUDGE"):
        txt = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
        assert txt == _spec_block(f"**{name}**")

    # Điền prompt có ví dụ JSON ngoặc nhọn và dữ liệu chứa {ngoặc} không bị lỗi format
    kg_out = render_prompt((PROMPTS / "P-KG.txt").read_text(encoding="utf-8"), doc_text='Text with {braces} and "quotes".')
    assert '{"entities": [string, ...]' in kg_out and "Text with {braces}" in kg_out

    fact_out = render_prompt((PROMPTS / "P-FACT.txt").read_text(encoding="utf-8"), n="3", doc_text="Alpha {beta}.")
    assert "Give exactly 3 facts" in fact_out and '{"facts": [string, ...]}' in fact_out
