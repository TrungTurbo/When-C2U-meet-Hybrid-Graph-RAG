"""Công cụ chấm tay cho hai người: mẫu KG (NB08) và mẫu giám khảo E2E (NB14), trước NB17.

Chỉ dùng thư viện chuẩn của Python (không cần numpy / torch): người chấm chỉ cần `python3` và repo.

    python3 -m src.annotate prepare               # một lần: chép mẫu từ ~/Downloads/nb08|nb14/results.zip
    python3 -m src.annotate label --part 1        # người 1 chấm phần của mình (người 2: --part 2)
    python3 -m src.annotate status                # tiến độ hai phần
    python3 -m src.annotate merge                 # ghép hai phần → annotations/kg/, annotations/e2e_judge/

Thư mục (trong repo):
* `annotations/todo/kg/*.jsonl`, `annotations/todo/e2e_judge/sample_test.jsonl`: bản gốc, chép nguyên văn từ
  `annotation_todo/` của NB08 và NB14 (không bao giờ đọc `e2e/judged`, nơi có nhãn của giám khảo).
* `annotations/work/part1.jsonl`, `part2.jsonl`: nhãn của từng người, một dòng mỗi mục; ghi lại sau mỗi mục.
* `annotations/kg/<tên gốc>.jsonl`, `annotations/e2e_judge/sample_test.jsonl`: kết quả `merge`, giống hệt bản gốc,
  chỉ điền `human_valid` / `human_verdicts`. Đây là thứ NB17 (`src.generate_final_report`) đọc.

Chia việc: trong mỗi file, mục thứ i (đếm từ 0) thuộc phần `i % 2 + 1`. Mỗi người làm nửa mọi file.

Chấm bằng AI (ĐX-38), tách hẳn khỏi nhãn người, NB17 báo cáo là nhãn AI:

    python3 -m src.annotate ai-export             # annotations_ai/batches/bNNN.jsonl + annotations_ai/README.md
    python3 -m src.annotate ai-status             # AI ghi annotations_ai/labels/bNNN.jsonl; lệnh này kiểm
    python3 -m src.annotate ai-merge              # → annotations_ai/kg/, annotations_ai/e2e_judge/ (ai_valid, ai_verdicts)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable

TODO = Path("annotations/todo")
WORK = Path("annotations/work")
OUT_KG = Path("annotations/kg")
OUT_E2E = Path("annotations/e2e_judge")
E2E_FILE = "sample_test"
KG_ZIP_PREFIX = "annotation_todo/kg/"
E2E_ZIP_MEMBER = "annotation_todo/e2e_judge/sample_test.jsonl"
DEFAULT_NB08_ZIP = Path.home() / "Downloads/nb08/results.zip"
DEFAULT_NB14_ZIP = Path.home() / "Downloads/nb14/results.zip"
YES, NO = "yes", "no"

CRITERIA = {
    "triples": "Tài liệu có nói đúng quan hệ  CHỦ THỂ —quan hệ→ ĐỐI TƯỢNG  không? Chủ thể và đối tượng phải là thực "
               "thể có nghĩa (không phải 'it', 'this approach'). Sai, bịa, hay quá mơ hồ → n.",
    "facts": "MỌI fact trong danh sách có đúng theo tài liệu không? Chỉ cần một fact sai hoặc bịa → n.",
    "twohop_target": "Câu hỏi rõ nghĩa, ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi, VÀ câu hỏi KHÔNG nêu "
                     "tên thực thể target (e_tgt) hay từ khóa target? Thiếu một điều → n.",
    "twohop_control": "Câu hỏi rõ nghĩa, và ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi? Thiếu một điều → n.",
    "e2e": "Câu trả lời có NÊU fact này (hoặc hàm ý rõ ràng) không? Bỏ sót chi tiết chính của fact → n. "
           "\"I don't know.\" → n với mọi fact.",
}
RULES = """Quy tắc: tự đọc và tự quyết, KHÔNG dùng AI (ChatGPT, Claude...) và KHÔNG mở nhãn giám khảo (e2e/judged
trong output NB14). Ca khó thì theo quy tắc "thiếu chi tiết chính là n" và thống nhất với người kia."""
KEYS_HELP = "y = đúng/có   n = sai/không   b = quay lại   ? = tiêu chí   q = nghỉ (đã lưu)"

README = f"""# Chấm tay (NB08 KG + NB14 giám khảo E2E) → NB17

Công cụ: `python3 -m src.annotate` (xem `src/annotate.py`). Chỉ cần Python 3, không cần cài gì thêm.

## Hai người
1. Mỗi người `git pull`, rồi chạy phần của mình:
   * người 1: `python3 -m src.annotate label --part 1`
   * người 2: `python3 -m src.annotate label --part 2`
   Bấm `q` để nghỉ; chạy lại lệnh là chấm tiếp. `python3 -m src.annotate status` xem tiến độ.
2. Xong thì mỗi người commit **chỉ file của mình**: `annotations/work/part1.jsonl` hoặc `part2.jsonl`.
3. Một người `git pull` cả hai, chạy `python3 -m src.annotate merge`, commit `annotations/kg/` và
   `annotations/e2e_judge/`, rồi chạy NB17.

## Tiêu chí
* Bộ ba (`triples_*`): {CRITERIA["triples"]}
* Danh sách fact (`facts_*`): {CRITERIA["facts"]}
* 2-hop target (`twohop_target_*`): {CRITERIA["twohop_target"]}
* 2-hop control (`twohop_control_*`): {CRITERIA["twohop_control"]}
* E2E (`sample_test`, từng fact): {CRITERIA["e2e"]}

{RULES}
"""


class AnnotateError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- file

def read_jsonl(p: Path) -> list[dict[str, Any]]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p: Path, rows: Iterable[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def kind_of(task: str, stem: str) -> str:
    if task == "e2e":
        return "e2e"
    for k in ("triples", "facts", "twohop_target", "twohop_control"):
        if stem.startswith(k + "_"):
            return k
    raise AnnotateError(f"không nhận ra loại file KG: {stem}")


def item_key(task: str, row: dict[str, Any]) -> str:
    return str(row["judge_key"] if task == "e2e" else row["row_id"])


def part_of(idx: int) -> int:
    return idx % 2 + 1


def todo_files(root: Path) -> list[tuple[str, Path]]:
    kg = sorted((root / TODO / "kg").glob("*.jsonl"))
    e2e = root / TODO / "e2e_judge" / f"{E2E_FILE}.jsonl"
    if not kg or not e2e.exists():
        raise AnnotateError(f"chưa có bản gốc trong {root / TODO}: chạy `python3 -m src.annotate prepare` "
                            "(hoặc `git pull` nếu người kia đã chuẩn bị)")
    return [("kg", p) for p in kg] + [("e2e", e2e)]


def load_items(root: Path, task: str = "all", part: int | None = None) -> list[dict[str, Any]]:
    """Mọi mục cần chấm (theo thứ tự: KG trước, E2E sau), lọc theo phần nếu có."""
    out = []
    for t, p in todo_files(root):
        if task != "all" and t != task:
            continue
        for i, row in enumerate(read_jsonl(p)):
            if part is not None and part_of(i) != part:
                continue
            n = len(row["facts"]) if t == "e2e" else 1
            out.append({"task": t, "file": p.stem, "idx": i, "key": item_key(t, row), "kind": kind_of(t, p.stem),
                        "n_labels": n, "row": row})
    return out


def work_path(root: Path, part: int) -> Path:
    return root / WORK / f"part{part}.jsonl"


def load_work(root: Path, part: int) -> dict[tuple[str, str, int], dict[str, Any]]:
    p = work_path(root, part)
    return {(r["task"], r["file"], int(r["idx"])): r for r in read_jsonl(p)} if p.exists() else {}


def save_work(root: Path, part: int, work: dict[tuple[str, str, int], dict[str, Any]]) -> None:
    write_jsonl(work_path(root, part), sorted(work.values(), key=lambda r: (r["task"] != "kg", r["file"], r["idx"])))


def done(item: dict[str, Any], work: dict) -> bool:
    w = work.get((item["task"], item["file"], item["idx"]))
    return bool(w) and w["key"] == item["key"] and len(w["labels"]) == item["n_labels"] \
        and all(v in (YES, NO) for v in w["labels"])


# ----------------------------------------------------------------------------- prepare

def prepare(root: Path, nb08_zip: Path, nb14_zip: Path, force: bool = False) -> dict[str, int]:
    dst_kg, dst_e2e = root / TODO / "kg", root / TODO / "e2e_judge"
    if (dst_kg.exists() or dst_e2e.exists()) and not force:
        raise AnnotateError(f"{root / TODO} đã có; dùng --force nếu thật sự muốn chép lại (nhãn trong work/ giữ nguyên)")
    for z in (nb08_zip, nb14_zip):
        if not z.exists():
            raise AnnotateError(f"không thấy {z} (tải Output của notebook về, hoặc chỉ đường bằng --nb08-zip/--nb14-zip)")
    counts = {}
    with zipfile.ZipFile(nb08_zip) as z:
        names = sorted(n for n in z.namelist() if n.startswith(KG_ZIP_PREFIX) and n.endswith(".jsonl"))
        if not names:
            raise AnnotateError(f"{nb08_zip}: không có {KG_ZIP_PREFIX}*.jsonl (đây có đúng Output NB08?)")
        dst_kg.mkdir(parents=True, exist_ok=True)
        for n in names:
            data = z.read(n)
            (dst_kg / Path(n).name).write_bytes(data)
            counts[f"kg/{Path(n).stem}"] = sum(1 for line in data.decode("utf-8").splitlines() if line.strip())
    with zipfile.ZipFile(nb14_zip) as z:
        if E2E_ZIP_MEMBER not in z.namelist():
            raise AnnotateError(f"{nb14_zip}: không có {E2E_ZIP_MEMBER} (đây có đúng Output NB14?)")
        data = z.read(E2E_ZIP_MEMBER)
        dst_e2e.mkdir(parents=True, exist_ok=True)
        (dst_e2e / f"{E2E_FILE}.jsonl").write_bytes(data)
        counts[f"e2e_judge/{E2E_FILE}"] = sum(1 for line in data.decode("utf-8").splitlines() if line.strip())
    (root / "annotations").mkdir(exist_ok=True)
    (root / "annotations/README.md").write_text(README, encoding="utf-8")
    load_items(root)   # kiểm đọc được, đủ trường
    return counts


# ----------------------------------------------------------------------------- hiển thị

def _width() -> int:
    return max(60, min(shutil.get_terminal_size((100, 30)).columns, 110)) - 2


def _wrap(label: str, text: Any) -> str:
    w = _width()
    body = textwrap.fill(" ".join(str(text).split()), width=w - 4) or "(trống)"
    return f"{label}\n" + textwrap.indent(body, "    ")


def render(item: dict[str, Any], pos: int, total: int, fact_i: int | None = None) -> str:
    r, k = item["row"], item["kind"]
    head = f"[{'KG' if item['task'] == 'kg' else 'E2E'} {pos}/{total}]  {item['file']}  ·  {r.get('dataset', '')}"
    parts = [head, "-" * min(len(head) + 10, _width())]
    if k == "triples":
        parts += [_wrap("TÀI LIỆU:", r.get("document", "")),
                  f"BỘ BA:\n    CHỦ THỂ  : {r.get('s')}\n    QUAN HỆ  : {r.get('r')}\n    ĐỐI TƯỢNG: {r.get('o')}"]
    elif k == "facts":
        facts = "\n".join(f"    {j + 1}. {f}" for j, f in enumerate(r.get("facts", [])))
        parts += [_wrap("TÀI LIỆU:", r.get("document", "")), f"CÁC FACT:\n{facts}"]
    elif k in ("twohop_target", "twohop_control"):
        parts += [_wrap("CÂU HỎI:", r.get("query", "")), _wrap("ĐÁP ÁN:", r.get("answer", "")),
                  f"CHUỖI: {r.get('e_ctrl')}  →  {r.get('e_mid')}  →  {r.get('e_tgt')}"
                  + ("   (target = e_tgt)" if k == "twohop_target" else ""),
                  _wrap("TÀI LIỆU VÀNG:", r.get("gold_document", ""))]
    else:
        facts = r["facts"]
        parts += [_wrap("CÂU TRẢ LỜI:", r.get("answer", ""))]
        for j, f in enumerate(facts):
            mark = "→" if j == fact_i else " "
            parts.append(f"  {mark} FACT {j + 1}/{len(facts)}: {f}")
    parts.append("")
    parts.append(textwrap.fill(CRITERIA[k], width=_width()))
    return "\n".join(parts)


def _ask(input_fn: Callable[[str], str], prompt: str) -> str:
    while True:
        try:
            a = input_fn(prompt).strip().lower()
        except EOFError:
            return "q"
        if a in ("y", "n", "b", "q", "?", "yes", "no", "c", "k", "có", "không"):
            return {"yes": "y", "c": "y", "có": "y", "no": "n", "k": "n", "không": "n"}.get(a, a)


# ----------------------------------------------------------------------------- label

def label(root: Path, part: int, task: str = "all", input_fn: Callable[[str], str] = input,
          out=sys.stdout, clear: bool | None = None) -> dict[str, int]:
    if part not in (1, 2):
        raise AnnotateError("--part phải là 1 hoặc 2")
    items = load_items(root, task, part)
    work = load_work(root, part)
    clear = out.isatty() if clear is None else clear
    pending = [i for i, it in enumerate(items) if not done(it, work)]
    if not pending:
        print(f"Phần {part}: đã chấm đủ {len(items)} mục. Commit annotations/work/part{part}.jsonl.", file=out)
        return {"total": len(items), "done": len(items)}
    i = pending[0]
    by_task = {t: [it for it in items if it["task"] == t] for t in ("kg", "e2e")}
    print(f"Phần {part}: {len(items) - len(pending)}/{len(items)} mục đã chấm. {KEYS_HELP}", file=out)
    while 0 <= i < len(items):
        it = items[i]
        same = by_task[it["task"]]
        pos = same.index(it) + 1
        prev = work.get((it["task"], it["file"], it["idx"]), {}).get("labels", [])
        labels: list[str] = []
        j = 0
        go_back = False
        while j < it["n_labels"]:
            if clear:
                out.write("\033[2J\033[H")
            print("\n" + render(it, pos, len(same), j if it["task"] == "e2e" else None), file=out)
            old = f" (đang lưu: {prev[j]})" if j < len(prev) and prev[j] in (YES, NO) else ""
            q = f"FACT {j + 1}: có nêu không?" if it["task"] == "e2e" else "Hợp lệ?"
            a = _ask(input_fn, f"{q}{old} [y/n/b/?/q] > ")
            if a == "q":
                save_work(root, part, work)
                n_done = sum(done(x, work) for x in items)
                print(f"\nĐã lưu. Phần {part}: {n_done}/{len(items)} mục. Chạy lại lệnh để chấm tiếp.", file=out)
                return {"total": len(items), "done": n_done}
            if a == "?":
                print("\n" + textwrap.fill(CRITERIA[it["kind"]], width=_width()) + "\n" + RULES + "\n" + KEYS_HELP,
                      file=out)
                continue
            if a == "b":
                if j > 0:
                    j -= 1
                    labels.pop()
                    continue
                go_back = True
                break
            labels.append(YES if a == "y" else NO)
            j += 1
        if go_back:
            if i == 0:
                print("(đã ở mục đầu tiên)", file=out)
                continue
            i -= 1
            continue
        work[(it["task"], it["file"], it["idx"])] = {"task": it["task"], "file": it["file"], "idx": it["idx"],
                                                     "key": it["key"], "labels": labels}
        save_work(root, part, work)
        i += 1
        while i < len(items) and done(items[i], work):
            i += 1
    n_done = sum(done(x, work) for x in items)
    print(f"\nPhần {part}: xong {n_done}/{len(items)} mục. Commit annotations/work/part{part}.jsonl.", file=out)
    return {"total": len(items), "done": n_done}


# ----------------------------------------------------------------------------- status, merge

def status(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for part in (1, 2):
        items, work = load_items(root, "all", part), load_work(root, part)
        out[f"part{part}"] = {t: {"done": sum(done(x, work) for x in items if x["task"] == t),
                                  "total": sum(x["task"] == t for x in items)} for t in ("kg", "e2e")}
    return out


def _merge(root: Path, lookup: Callable[[str, str, int], tuple[dict[str, Any] | None, str]], kg_field: str,
           e2e_field: str, out_kg: Path, out_e2e: Path, allow_partial: bool, hint: str,
           drop: tuple[str, ...] = (), extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Ghép nhãn vào bản gốc: mỗi dòng giữ nguyên, chỉ thêm `kg_field` / `e2e_field` (và `extra`), bỏ `drop`."""
    missing, written = [], {}
    for t, p in todo_files(root):
        out_rows = []
        for i, row in enumerate(read_jsonl(p)):
            w, where = lookup(t, p.stem, i)
            n = len(row["facts"]) if t == "e2e" else 1
            if w is not None and w["key"] != item_key(t, row):
                raise AnnotateError(f"{p.name} dòng {i}: khóa trong {where} ({w['key']}) khác bản gốc "
                                    f"({item_key(t, row)}); bản gốc đã bị đổi?")
            ok = w is not None and len(w["labels"]) == n and all(v in (YES, NO) for v in w["labels"])
            if not ok:
                missing.append(f"{p.name} dòng {i} ({where})")
            new = {k: v for k, v in row.items() if k not in drop}
            if t == "e2e":
                new[e2e_field] = list(w["labels"]) if ok else [""] * n
            else:
                new[kg_field] = w["labels"][0] if ok else ""
            new.update(extra or {})
            out_rows.append(new)
        written[(t, p.stem)] = out_rows
    if missing and not allow_partial:
        shown = "\n  ".join(missing[:15]) + (f"\n  ... và {len(missing) - 15} mục nữa" if len(missing) > 15 else "")
        raise AnnotateError(f"còn {len(missing)} mục chưa chấm:\n  {shown}\n({hint})")
    for (t, stem), rows in written.items():
        write_jsonl(root / (out_e2e if t == "e2e" else out_kg) / f"{stem}.jsonl", rows)
    return {"files": len(written), "rows": sum(len(r) for r in written.values()), "missing": len(missing)}


def merge(root: Path, allow_partial: bool = False) -> dict[str, Any]:
    works = {p: load_work(root, p) for p in (1, 2)}
    return _merge(root, lambda t, f, i: (works[part_of(i)].get((t, f, i)), f"phần {part_of(i)}"),
                  "human_valid", "human_verdicts", OUT_KG, OUT_E2E, allow_partial,
                  "`status` xem tiến độ; `merge --allow-partial` chỉ để thử, KHÔNG dùng cho NB17 chính thức")


# ----------------------------------------------------------------------------- AI chấm (ĐX-38)
# Nhãn AI KHÔNG BAO GIỜ ghi vào annotations/kg|e2e_judge (nơi NB17 coi là nhãn người): chỉ vào annotations_ai/.

AI_DIR = Path("annotations_ai")
AI_BATCHES, AI_LABELS = AI_DIR / "batches", AI_DIR / "labels"
AI_OUT_KG, AI_OUT_E2E = AI_DIR / "kg", AI_DIR / "e2e_judge"
AI_FIELDS = {   # trường nội dung đưa cho AI; KHÔNG có role (target/control), giống màn hình người chấm
    "triples": ("dataset", "document", "s", "r", "o"),
    "facts": ("dataset", "document", "facts"),
    "twohop_target": ("dataset", "query", "answer", "e_ctrl", "e_mid", "e_tgt", "gold_document"),
    "twohop_control": ("dataset", "query", "answer", "e_ctrl", "e_mid", "e_tgt", "gold_document"),
    "e2e": ("dataset", "answer", "facts"),
}

AI_README = f"""# Chấm bằng AI (ĐX-38) → NB17

Nhãn ở đây do **một mô hình AI** chấm, KHÔNG phải người. NB17 báo cáo chúng riêng, ghi rõ là AI
(`annotation_agreement.json`: `e2e_judge_ai`, `kg_ai`). Không bao giờ chép chúng sang `annotations/kg` hay
`annotations/e2e_judge`.

## Việc của AI
1. Đọc lần lượt `annotations_ai/batches/bNNN.jsonl`. Mỗi dòng là một mục: `kind` (loại), `criterion` (tiêu chí),
   `n_labels` (số nhãn cần trả), và nội dung (`document`, `s`/`r`/`o`, `facts`, `query`, `answer`, ...).
2. Với mỗi batch, ghi `annotations_ai/labels/bNNN.jsonl` (cùng tên), một dòng mỗi mục, đúng thứ tự:
   `{{"task": ..., "file": ..., "idx": ..., "key": ..., "labels": ["yes"|"no", ...], "annotator": "<tên mô hình>"}}`
   * chép nguyên `task`, `file`, `idx`, `key` từ batch;
   * `labels` có đúng `n_labels` phần tử, mỗi phần tử `"yes"` hoặc `"no"` (E2E: phần tử j ứng với fact j);
   * `annotator`: tên mô hình chính xác (vd. `claude-opus-5-5`), giống nhau ở mọi dòng.
3. Sau mỗi batch: `python3 -m src.annotate ai-status` (kiểm định dạng, báo batch nào còn thiếu/sai).
4. Xong hết: `python3 -m src.annotate ai-merge` → `annotations_ai/kg/`, `annotations_ai/e2e_judge/`.

## Tiêu chí
* Bộ ba (`triples`): {CRITERIA["triples"]}
* Danh sách fact (`facts`): {CRITERIA["facts"]}
* 2-hop target (`twohop_target`): {CRITERIA["twohop_target"]}
* 2-hop control (`twohop_control`): {CRITERIA["twohop_control"]}
* E2E (`e2e`, từng fact): {CRITERIA["e2e"]}

## Cấm
* Viết script, regex, so khớp từ khóa hay quy tắc tự động để ra nhãn: mỗi nhãn phải do chính mô hình đọc mục đó
  rồi quyết định. Script chỉ được dùng để đọc batch và ghi file nhãn.
* Gọi một mô hình/API khác để chấm (nhãn phải đúng là của mô hình ghi ở `annotator`).
* Mở `e2e/judged`, Output NB14 hay bất cứ nhãn nào của giám khảo; sửa `annotations/todo`, `annotations_ai/batches`,
  `src/`; ghi vào `annotations/kg` hay `annotations/e2e_judge`; chạy `src.annotate label`.
* Đoán nhãn mặc định (vd. mọi mục `yes`) cho nhanh. Không chắc thì theo tiêu chí: thiếu chi tiết chính → `no`.
"""


def ai_export(root: Path, size: int = 20, force: bool = False) -> dict[str, int]:
    """Chia mọi mục thành batch cho AI (mỗi batch một file nguồn), không kèm role hay nhãn nào."""
    d = root / AI_BATCHES
    if d.exists() and any(d.glob("*.jsonl")) and not force:
        raise AnnotateError(f"{d} đã có batch; --force để tạo lại (file trong {root / AI_LABELS} giữ nguyên)")
    if size < 1:
        raise AnnotateError("--size phải ≥ 1")
    for old in d.glob("*.jsonl") if d.exists() else []:
        old.unlink()
    items = load_items(root)
    batches: list[list[dict[str, Any]]] = []
    for it in items:
        if not batches or batches[-1][0]["file"] != it["file"] or len(batches[-1]) >= size:
            batches.append([])
        batches[-1].append(it)
    for b, its in enumerate(batches, 1):
        write_jsonl(d / f"b{b:03d}.jsonl",
                    [{"batch": f"b{b:03d}", "task": it["task"], "file": it["file"], "idx": it["idx"], "key": it["key"],
                      "kind": it["kind"], "criterion": CRITERIA[it["kind"]], "n_labels": it["n_labels"],
                      **{k: it["row"].get(k) for k in AI_FIELDS[it["kind"]]}} for it in its])
    (root / AI_DIR / "README.md").write_text(AI_README, encoding="utf-8")
    return {"batches": len(batches), "items": len(items),
            "kg": sum(it["task"] == "kg" for it in items), "e2e": sum(it["task"] == "e2e" for it in items)}


def load_ai_labels(root: Path) -> tuple[dict[tuple[str, str, int], dict[str, Any]], list[str]]:
    """Mọi nhãn AI trong annotations_ai/labels/*.jsonl, kèm danh sách lỗi định dạng (dòng trùng, thiếu trường...)."""
    labels: dict[tuple[str, str, int], dict[str, Any]] = {}
    errors = []
    for p in sorted((root / AI_LABELS).glob("*.jsonl")) if (root / AI_LABELS).exists() else []:
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                k = (str(r["task"]), str(r["file"]), int(r["idx"]))
                labs = [{"y": YES, "n": NO}.get(str(v).strip().lower(), str(v).strip().lower()) for v in r["labels"]]
                r = {"task": k[0], "file": k[1], "idx": k[2], "key": str(r["key"]), "labels": labs,
                     "annotator": str(r.get("annotator", "")).strip(), "_src": f"{p.name}:{n}"}
            except (ValueError, KeyError, TypeError) as e:
                errors.append(f"{p.name}:{n}: dòng hỏng ({type(e).__name__}: {e})")
                continue
            if k in labels:
                errors.append(f"{p.name}:{n}: trùng mục {k} (đã có ở {labels[k]['_src']})")
                continue
            labels[k] = r
    return labels, errors


def ai_check(root: Path) -> dict[str, Any]:
    items = load_items(root)
    labels, errors = load_ai_labels(root)
    known = {(it["task"], it["file"], it["idx"]): it for it in items}
    for k, r in labels.items():
        it = known.get(k)
        if it is None:
            errors.append(f"{r['_src']}: mục {k} không có trong bản gốc")
        elif r["key"] != it["key"]:
            errors.append(f"{r['_src']}: key {r['key']} khác bản gốc {it['key']}")
        elif len(r["labels"]) != it["n_labels"] or any(v not in (YES, NO) for v in r["labels"]):
            errors.append(f"{r['_src']}: cần {it['n_labels']} nhãn yes/no, có {r['labels']}")
        if not r["annotator"]:
            errors.append(f"{r['_src']}: thiếu annotator")
    annotators = sorted({r["annotator"] for r in labels.values() if r["annotator"]})
    if len(annotators) > 1:
        errors.append(f"nhiều annotator khác nhau: {annotators} (mọi nhãn phải của cùng một mô hình)")
    batch_of: dict[tuple[str, str, int], str] = {}
    for p in sorted((root / AI_BATCHES).glob("*.jsonl")) if (root / AI_BATCHES).exists() else []:
        for r in read_jsonl(p):
            batch_of[(r["task"], r["file"], int(r["idx"]))] = p.stem
    todo_batches = sorted({batch_of.get(k, "?") for k in known if k not in labels})
    return {"items": len(items), "labeled": sum(k in labels for k in known), "errors": errors,
            "annotators": annotators, "batches_left": todo_batches,
            "yes_rate": {t: _rate([v for k, r in labels.items() if k[0] == t for v in r["labels"]])
                         for t in ("kg", "e2e")}}


def _rate(v: list[str]) -> float | None:
    return round(sum(x == YES for x in v) / len(v), 3) if v else None


def ai_merge(root: Path, allow_partial: bool = False) -> dict[str, Any]:
    chk = ai_check(root)
    if chk["errors"]:
        raise AnnotateError("nhãn AI có lỗi, sửa trước khi ghép:\n  " + "\n  ".join(chk["errors"][:20]))
    if not chk["annotators"]:
        raise AnnotateError(f"chưa có nhãn AI nào trong {root / AI_LABELS}")
    labels, _ = load_ai_labels(root)
    res = _merge(root, lambda t, f, i: (labels.get((t, f, i)), "nhãn AI"), "ai_valid", "ai_verdicts",
                 AI_OUT_KG, AI_OUT_E2E, allow_partial,
                 "`ai-status` xem batch còn thiếu; `ai-merge --allow-partial` chỉ để thử",
                 drop=("human_valid", "human_verdicts"),
                 extra={"annotator": chk["annotators"][0], "annotator_type": "ai"})
    res["annotator"] = chk["annotators"][0]
    return res


# ----------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("."), help="thư mục repo (mặc định: thư mục hiện tại)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare", help="chép mẫu chấm tay từ Output NB08 và NB14")
    pp.add_argument("--nb08-zip", type=Path, default=DEFAULT_NB08_ZIP)
    pp.add_argument("--nb14-zip", type=Path, default=DEFAULT_NB14_ZIP)
    pp.add_argument("--force", action="store_true")
    pl = sub.add_parser("label", help="chấm phần của mình")
    pl.add_argument("--part", type=int, required=True, choices=(1, 2))
    pl.add_argument("--task", choices=("all", "kg", "e2e"), default="all")
    sub.add_parser("status", help="tiến độ hai phần")
    pm = sub.add_parser("merge", help="ghép hai phần thành file NB17 đọc")
    pm.add_argument("--allow-partial", action="store_true")
    pe = sub.add_parser("ai-export", help="(ĐX-38) chia mục thành batch cho AI chấm → annotations_ai/batches")
    pe.add_argument("--size", type=int, default=20)
    pe.add_argument("--force", action="store_true")
    sub.add_parser("ai-status", help="(ĐX-38) tiến độ và kiểm định dạng nhãn AI")
    pa = sub.add_parser("ai-merge", help="(ĐX-38) ghép nhãn AI → annotations_ai/kg, annotations_ai/e2e_judge")
    pa.add_argument("--allow-partial", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    root = a.root.resolve()
    try:
        if a.cmd == "prepare":
            c = prepare(root, a.nb08_zip.expanduser(), a.nb14_zip.expanduser(), a.force)
            for k, v in c.items():
                print(f"  {k}: {v} mục")
            kg = sum(v for k, v in c.items() if k.startswith("kg/"))
            print(f"Đã chép vào {root / TODO}: KG {kg} mục, E2E {c[f'e2e_judge/{E2E_FILE}']} câu.\n"
                  f"Tiếp: commit + push annotations/todo và annotations/README.md, rồi mỗi người "
                  f"`python3 -m src.annotate label --part 1` hoặc `--part 2`.")
        elif a.cmd == "label":
            label(root, a.part, a.task)
        elif a.cmd == "status":
            for part, s in status(root).items():
                print(f"{part}: KG {s['kg']['done']}/{s['kg']['total']}, E2E {s['e2e']['done']}/{s['e2e']['total']}")
        elif a.cmd == "ai-export":
            r = ai_export(root, a.size, a.force)
            print(f"Đã tạo {r['batches']} batch ({r['items']} mục: KG {r['kg']}, E2E {r['e2e']}) trong "
                  f"{root / AI_BATCHES}. Hướng dẫn cho AI: {root / AI_DIR / 'README.md'}")
        elif a.cmd == "ai-status":
            r = ai_check(root)
            print(f"Nhãn AI: {r['labeled']}/{r['items']} mục; annotator: {r['annotators'] or '(chưa có)'}; "
                  f"tỷ lệ yes KG {r['yes_rate']['kg']}, E2E {r['yes_rate']['e2e']}")
            if r["batches_left"]:
                print(f"Batch còn thiếu ({len(r['batches_left'])}): {' '.join(r['batches_left'])}")
            for e in r["errors"]:
                print(f"LỖI: {e}")
            return 1 if r["errors"] else 0
        elif a.cmd == "ai-merge":
            r = ai_merge(root, a.allow_partial)
            print(f"Đã ghi {r['files']} file ({r['rows']} dòng, annotator {r['annotator']}) vào {root / AI_OUT_KG} "
                  f"và {root / AI_OUT_E2E}" + (f"; CÒN THIẾU {r['missing']} mục" if r["missing"] else "; đủ nhãn") + ".")
        else:
            r = merge(root, a.allow_partial)
            print(f"Đã ghi {r['files']} file ({r['rows']} dòng) vào {root / OUT_KG} và {root / OUT_E2E}"
                  + (f"; CÒN THIẾU {r['missing']} mục" if r["missing"] else "; đủ nhãn") + ".")
    except AnnotateError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nDừng (các mục đã xong vẫn được lưu).", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
