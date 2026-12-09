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


def merge(root: Path, allow_partial: bool = False) -> dict[str, Any]:
    works = {p: load_work(root, p) for p in (1, 2)}
    missing, written = [], {}
    for t, p in todo_files(root):
        rows = read_jsonl(p)
        out_rows = []
        for i, row in enumerate(rows):
            w = works[part_of(i)].get((t, p.stem, i))
            n = len(row["facts"]) if t == "e2e" else 1
            new = dict(row)
            if w is not None and w["key"] != item_key(t, row):
                raise AnnotateError(f"{p.name} dòng {i}: khóa trong part{part_of(i)} ({w['key']}) khác bản gốc "
                                    f"({item_key(t, row)}); bản gốc đã bị đổi?")
            ok = w is not None and len(w["labels"]) == n and all(v in (YES, NO) for v in w["labels"])
            if not ok:
                missing.append(f"{p.name} dòng {i} (phần {part_of(i)})")
            if t == "e2e":
                new["human_verdicts"] = list(w["labels"]) if ok else [""] * n
            else:
                new["human_valid"] = w["labels"][0] if ok else ""
            out_rows.append(new)
        written[(t, p.stem)] = out_rows
    if missing and not allow_partial:
        shown = "\n  ".join(missing[:15]) + (f"\n  ... và {len(missing) - 15} mục nữa" if len(missing) > 15 else "")
        raise AnnotateError(f"còn {len(missing)} mục chưa chấm:\n  {shown}\n(`status` xem tiến độ; "
                            "`merge --allow-partial` chỉ để thử, KHÔNG dùng cho NB17 chính thức)")
    for (t, stem), rows in written.items():
        write_jsonl(root / (OUT_E2E if t == "e2e" else OUT_KG) / f"{stem}.jsonl", rows)
    return {"files": len(written), "rows": sum(len(r) for r in written.values()), "missing": len(missing)}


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
