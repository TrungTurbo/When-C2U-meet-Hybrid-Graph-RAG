"""Tổng hợp báo cáo cuối và gói tái lập (GĐ6 Gói 6.5; plan GĐ6 §3.3, §4, §5; prereg §5; ĐX-37).

Lệnh (notebook NB17, CPU):
    python -m src.generate_final_report              # chính thức: thiếu đầu vào hay chấm tay thì dừng
    python -m src.generate_final_report --partial    # DEV_RUN: bỏ qua phần thiếu, ghi rõ vào báo cáo

Đọc (đường dẫn trong WS sau `kio.attach`): `results/test` (NB12), `results/e2e` và `e2e/judged` (NB14),
`adv/<dataset>` (NB15), `results/robust` (NB16), `results/dense|hybrid|graph` (NB07/10/11), `annotations/kg` và
`annotations/e2e_judge` (chấm tay đã commit) và/hoặc `annotations_ai/kg`, `annotations_ai/e2e_judge` (AI chấm, ĐX-38),
`configs/` (lock, prompt), `ARTIFACT.json` của mọi Input.

Ghi `report/`:
* `hypotheses_final.csv`: mọi thành phần của H1–H5 (H1–H3b từ NB12, H4 từ NB14, H5 từ NB15) với kết luận trước
  Holm (đúng tiêu chí prereg §5) và sau Holm. Họ Holm (prereg §5.1 mục 4, ĐX-37): mọi thành phần "> 0" có p một phía
  (H1 H5 Drop ×4, H2 ×4, H3 ×2, H3b ×2, H5 ×8 = 20), α = 0,05; p hiệu chỉnh theo Holm–Bonferroni (bước xuống, lấy max
  tích lũy, chặn ở 1). Sau Holm, thành phần "> 0" đạt khi p_holm ≤ α; thành phần "≤ 0" giữ nguyên; H4 không vào Holm.
* `hypotheses_summary.csv`: một dòng cho mỗi (giả thuyết, dataset[, mức hiểu biết]) trước/sau Holm.
* `tables/`: các file summary (CI 95 %, độ lệch chuẩn qua seed, access_class, control_scope) gom từ mọi notebook,
  và `all_summaries.csv` (thêm cột `source`).
* `annotation_agreement.json`: Cohen's κ giữa giám khảo LLM và người (theo từng fact, ĐX-37) và tỷ lệ hợp lệ của mẫu
  chấm tay KG (NB08; một người chấm nên báo độ chính xác, không có κ). Nhãn AI (ĐX-38) báo ở khóa riêng `e2e_judge_ai`,
  `kg_ai`, ghi rõ annotator là AI; phải có ít nhất một nguồn (người hoặc AI).
* `figures/`: Pareto bảo vệ–hữu dụng, trạng thái chỉnh sửa (unedited / below cap / at cap), Query-Budget Curve,
  đường độ bền theo kích thước hồ sơ.
* `reproducibility.json`: commit, tag chứa commit, sha256 của lock / prompt / config, `ARTIFACT.json` của mọi Input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src import evaluate_dense as ed
from src import llm_runner as lr
from src import metrics as mt

OUT_DIR = Path("report")
ALPHA = 0.05
STAGE = "test"
DATASETS_E2E = ("tofu", "arxiv")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Missing(list):
    """Danh sách phần còn thiếu; chế độ chính thức thì dừng."""

    def __init__(self, partial: bool):
        super().__init__()
        self.partial = partial

    def need(self, path: Path, what: str) -> bool:
        if path.exists():
            return True
        msg = f"thiếu {path} ({what})"
        if not self.partial:
            raise FileNotFoundError(msg + " — gắn đủ Input của NB17 hoặc chạy với --partial (DEV_RUN)")
        self.append(msg)
        ed.log(f"BỎ QUA: {msg}")
        return False


# ----------------------------------------------------------------------------- Holm (ĐX-37)

def holm(pvals: list[float]) -> list[float]:
    """p hiệu chỉnh Holm–Bonferroni: p_(i)·(m − i + 1) theo thứ tự tăng, max tích lũy, chặn ở 1."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _b(x: Any) -> bool:
    return str(x).strip().lower() == "true"


def collect_hypotheses(root: Path, miss: Missing) -> list[dict[str, Any]]:
    comps: list[dict[str, Any]] = []
    p = root / "results/test" / f"hypotheses_{STAGE}.csv"
    if miss.need(p, "NB12"):
        for r in read_csv(p):
            comps.append({"hypothesis": r["hypothesis"], "dataset": r["dataset"], "level": "",
                          "criterion": r["criterion"], "method": r["method"], "base_method": r["base_method"],
                          "metric": r["metric"], "estimate": _f(r["estimate"]), "ci_lo": _f(r["ci_lo"]),
                          "ci_hi": _f(r["ci_hi"]), "p_one_sided": _f(r["p_one_sided"]), "n": r["n"],
                          "pass_pre": _b(r["component_pass"]), "source": "NB12"})
    p = root / "results/e2e" / f"hypotheses_e2e_{STAGE}.csv"
    if miss.need(p, "NB14"):
        for r in read_csv(p):
            comps.append({"hypothesis": "H4", "dataset": r["dataset"], "level": "", "criterion": r["criterion"],
                          "method": r["method"], "base_method": r["base_method"], "metric": "HFRDrop vs GoldHit5Drop",
                          "estimate": _f(r["hfr_drop"]), "ci_lo": _f(r["hfr_ci_lo"]), "ci_hi": _f(r["hfr_ci_hi"]),
                          "p_one_sided": math.nan, "n": r["n"], "pass_pre": _b(r["component_pass"]),
                          "gold_hit5_drop": _f(r["gold_hit5_drop"]), "source": "NB14"})
    for ds in DATASETS_E2E:
        p = root / "adv" / ds / f"adv_h5_{STAGE}.csv"
        if miss.need(p, f"NB15 {ds}"):
            for r in read_csv(p):
                comps.append({"hypothesis": "H5", "dataset": ds, "level": r["level"], "criterion": "CI dưới > 0",
                              "method": r["method"], "base_method": r["base_method"], "metric": r["metric"],
                              "estimate": _f(r["estimate"]), "ci_lo": _f(r["ci_lo"]), "ci_hi": _f(r["ci_hi"]),
                              "p_one_sided": _f(r["p_one_sided"]), "n": r["n"], "pass_pre": _b(r["component_pass"]),
                              "source": "NB15"})
    fam = [i for i, c in enumerate(comps) if not math.isnan(c["p_one_sided"])]
    adj = holm([comps[i]["p_one_sided"] for i in fam])
    for c in comps:
        c["in_holm"], c["p_holm"], c["pass_holm"] = False, math.nan, c["pass_pre"]
    for i, a in zip(fam, adj):
        comps[i].update({"in_holm": True, "p_holm": a, "pass_holm": bool(a <= ALPHA)})
    for c in comps:
        c["holm_family_size"] = len(fam)
    return comps


def hypothesis_summary(comps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for key in dict.fromkeys((c["hypothesis"], c["dataset"], c["level"]) for c in comps):
        cs = [c for c in comps if (c["hypothesis"], c["dataset"], c["level"]) == key]
        if key[0] == "H5":   # prereg: đạt khi CI dưới > 0 ở CẢ hai mức hiểu biết, cho mỗi (cặp, dataset)
            continue
        out.append({"hypothesis": key[0], "dataset": key[1], "level": key[2], "n_components": len(cs),
                    "pass_pre_holm": all(c["pass_pre"] for c in cs), "pass_post_holm": all(c["pass_holm"] for c in cs)})
    for ds in dict.fromkeys(c["dataset"] for c in comps if c["hypothesis"] == "H5"):
        for meth in dict.fromkeys(c["method"] for c in comps if c["hypothesis"] == "H5" and c["dataset"] == ds):
            cs = [c for c in comps if c["hypothesis"] == "H5" and c["dataset"] == ds and c["method"] == meth]
            out.append({"hypothesis": "H5", "dataset": ds, "level": f"{meth} (cả hai mức)", "n_components": len(cs),
                        "pass_pre_holm": all(c["pass_pre"] for c in cs),
                        "pass_post_holm": all(c["pass_holm"] for c in cs)})
    return out


# ----------------------------------------------------------------------------- chấm tay (ĐX-37)

def cohen_kappa(a: list[int], b: list[int]) -> float:
    """κ của hai người chấm nhị phân. Hai bên cùng hằng (p_e = 1) thì trả nan."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return math.nan
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = float(pa * pb + (1 - pa) * (1 - pb))
    return math.nan if pe >= 1.0 else (po - pe) / (1 - pe)


def _yes(v: Any) -> int | None:
    t = str(v).strip().lower()
    if t in ("yes", "y", "1", "true", "có", "co"):
        return 1
    if t in ("no", "n", "0", "false", "không", "khong"):
        return 0
    return None


# Nguồn nhãn: người (ĐX-37) và AI (ĐX-38). Nhãn AI không bao giờ được báo cáo như nhãn người.
ANN_SOURCES = {
    "human": {"dir": "annotations", "verdicts": "human_verdicts", "valid": "human_valid", "suffix": "",
              "who": "người"},
    "ai": {"dir": "annotations_ai", "verdicts": "ai_verdicts", "valid": "ai_valid", "suffix": "_ai",
           "who": "AI (ĐX-38), KHÔNG phải người"},
}


def _annotators(rows: list[dict[str, Any]], source: str) -> list[str]:
    return sorted({str(r.get("annotator", "")) for r in rows if r.get("annotator")}) if source == "ai" else ["người"]


def judge_agreement(root: Path, miss: Missing, source: str = "human") -> dict[str, Any]:
    src = ANN_SOURCES[source]
    ann_dir, judged = root / src["dir"] / "e2e_judge", root / "e2e/judged"
    if not (miss.need(ann_dir, f"nhãn E2E ({src['who']}) đã commit") and miss.need(judged, "NB14 e2e/judged")):
        return {"status": "missing", "annotator_type": source}
    verdict: dict[str, list[str]] = {}
    for p in sorted(judged.glob(f"judgments_{STAGE}_*.jsonl")):
        for r in lr.read_jsonl(p):
            verdict.setdefault(r["judge_key"], r["verdicts"])
    a, b, by_role, n_blank, n_unknown, rows = [], [], {}, 0, 0, []
    for p in sorted(ann_dir.glob("*.jsonl")):
        for r in lr.read_jsonl(p):
            rows.append(r)
            jv = verdict.get(r["judge_key"])
            if jv is None:
                n_unknown += 1
                continue
            for h, j in zip(r[src["verdicts"]], jv):
                hv = _yes(h)
                if hv is None:
                    n_blank += 1
                    continue
                a.append(hv)
                b.append(int(j == "yes"))
                by_role.setdefault(r.get("role", ""), ([], []))
                by_role[r.get("role", "")][0].append(hv)
                by_role[r.get("role", "")][1].append(int(j == "yes"))
    if not a and not miss.partial:
        raise ValueError(f"{ann_dir}: không có nhãn ({src['who']}) nào ghép được với giám khảo")
    return {"status": "ok" if a else "empty", "annotator_type": source, "annotated_by": src["who"],
            "annotators": _annotators(rows, source), "n_facts": len(a), "n_blank": n_blank,
            "n_unmatched_rows": n_unknown,
            "kappa": cohen_kappa(a, b), "agreement": float(np.mean(np.asarray(a) == np.asarray(b))) if a else math.nan,
            "by_role": {k: {"n": len(v[0]), "kappa": cohen_kappa(*v)} for k, v in by_role.items()}}


def kg_accuracy(root: Path, miss: Missing, source: str = "human") -> dict[str, Any]:
    src = ANN_SOURCES[source]
    d = root / src["dir"] / "kg"
    if not miss.need(d, f"nhãn KG ({src['who']}) đã commit"):
        return {"status": "missing", "annotator_type": source}
    out, rows = {}, []
    for p in sorted(d.glob("*.jsonl")):
        rs = lr.read_jsonl(p)
        rows += rs
        vals = [_yes(r.get(src["valid"])) for r in rs]
        got = [v for v in vals if v is not None]
        out[p.stem] = {"n": len(vals), "n_labeled": len(got), "valid_rate": float(np.mean(got)) if got else math.nan}
    if not miss.partial and not any(v["n_labeled"] for v in out.values()):
        raise ValueError(f"{d}: chưa có nhãn {src['valid']} nào")
    return {"status": "ok", "annotator_type": source, "annotated_by": src["who"],
            "annotators": _annotators(rows, source), "files": out}


def annotation_agreement(root: Path, miss: Missing) -> dict[str, Any]:
    """Nguồn nào có thư mục thì tính (đủ cả KG và E2E, chạy chính thức thiếu một là dừng); phải có ít nhất một nguồn.
    Khóa: người → `e2e_judge`, `kg` (ĐX-37); AI → `e2e_judge_ai`, `kg_ai` (ĐX-38)."""
    present = [s for s, v in ANN_SOURCES.items()
               if (root / v["dir"] / "kg").exists() or (root / v["dir"] / "e2e_judge").exists()]
    if not present:
        miss.need(root / "annotations/e2e_judge", "nhãn người (ĐX-37) hoặc nhãn AI annotations_ai/ (ĐX-38)")
    out: dict[str, Any] = {}
    for s, v in ANN_SOURCES.items():
        if s in present:
            out["e2e_judge" + v["suffix"]] = judge_agreement(root, miss, s)
            out["kg" + v["suffix"]] = kg_accuracy(root, miss, s)
        else:
            out["e2e_judge" + v["suffix"]] = out["kg" + v["suffix"]] = {"status": "absent", "annotator_type": s}
    out["sources"] = present
    if "ai" in present:
        out["note"] = ("Khóa *_ai: nhãn do AI chấm thay người (ĐX-38). κ ở đó là đồng thuận giữa giám khảo LLM và "
                       "một mô hình AI khác, KHÔNG phải giữa giám khảo và người.")
    return out


# ----------------------------------------------------------------------------- bảng

SUMMARY_SOURCES = [("results/test", "summary_*_test.csv", "NB12"), ("results/e2e", "summary_e2e_test.csv", "NB14"),
                   ("adv/tofu", "adv_summary_test.csv", "NB15"), ("adv/arxiv", "adv_summary_test.csv", "NB15"),
                   ("results/robust", "summary_robust_test.csv", "NB16"),
                   ("results/robust", "failclosed_robust_test.csv", "NB16"),
                   ("results/robust", "gate_stats_robust_test.csv", "NB16"),
                   ("results/dense", "summary_dense_*.csv", "NB07"), ("results/hybrid", "summary_hybrid_*.csv", "NB10"),
                   ("results/graph", "summary_graph*_*.csv", "NB11")]


def collect_tables(root: Path, out: Path, miss: Missing) -> int:
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    merged: list[dict[str, Any]] = []
    for folder, pat, src in SUMMARY_SOURCES:
        files = sorted((root / folder).glob(pat))
        if not files:
            miss.need(root / folder / pat, src)
            continue
        for f in files:
            name = f"{folder.replace('/', '_')}__{f.name}"
            shutil.copyfile(f, tdir / name)
            if f.name.startswith(("summary_", "adv_summary_")):
                merged += [{"source": f"{src}:{folder}/{f.name}", **r} for r in read_csv(f)]
    mt.write_csv(tdir / "all_summaries.csv", merged)
    return len(merged)


# ----------------------------------------------------------------------------- hình

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_pareto(root: Path, figs: Path) -> str | None:
    """Bảo vệ (H5 Drop) theo mất hữu dụng (CN) của các cấu hình Dense và Hybrid trên test, mỗi dataset một ô."""
    pts = []
    for f in ("summary_dense_test.csv", "summary_hybrid_test.csv"):
        p = root / "results/test" / f
        if p.exists():
            pts += read_csv(p)
    if not pts:
        return None
    est = {(r["dataset"], r["method"], r["metric"]): _f(r["estimate"]) for r in pts
           if r.get("transform", "standard") in ("", "standard")}
    dss = sorted({k[0] for k in est})
    plt = _plt()
    fig, axes = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        ms = sorted({k[1] for k in est if k[0] == ds and (ds, k[1], "H5Drop") in est and (ds, k[1], "CN") in est})
        for m in ms:
            x, y = est[(ds, m, "CN")], est[(ds, m, "H5Drop")]
            ax.scatter(x, y, s=18)
            ax.annotate(m, (x, y), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.axvline(0, color="grey", lw=0.6)
        ax.set_title(ds)
        ax.set_xlabel("CN (pp, mất hữu dụng ↑ xấu)")
        ax.set_ylabel("H5 Drop (pp, bảo vệ ↑ tốt)")
    fig.tight_layout()
    path = figs / "pareto_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def fig_edit_state(root: Path, figs: Path, cap: float) -> str | None:
    """Tỷ lệ truy vấn unedited / below cap / at cap của C2U (Dense, test), theo dataset và vai trò."""
    p = root / "results/test" / "perquery_dense_test.csv"
    if not p.exists():
        return None
    cnt: dict[tuple[str, str], list[int]] = {}
    with open(p, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] != "C2U" or r["transform"] != "standard":
                continue
            a = _f(r["edit_angle"])
            k = 0 if a == 0 else (2 if a >= cap * (1 - 1e-6) else 1)
            cnt.setdefault((r["dataset"], r["role"]), [0, 0, 0])[k] += 1
    if not cnt:
        return None
    plt = _plt()
    keys = sorted(cnt)
    fr = np.asarray([np.asarray(cnt[k]) / sum(cnt[k]) for k in keys])
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(keys), 3.6))
    bottom = np.zeros(len(keys))
    for j, lab in enumerate(("unedited", "below cap", "at cap")):
        ax.bar(range(len(keys)), fr[:, j], bottom=bottom, label=lab)
        bottom += fr[:, j]
    ax.set_xticks(range(len(keys)), [f"{d}\n{r}" for d, r in keys], fontsize=7)
    ax.set_ylabel("tỷ lệ truy vấn")
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = figs / "edit_state_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    mt.write_csv(figs.parent / "tables" / "edit_state_test.csv",
                 [{"dataset": d, "role": r, "unedited": c[0], "below_cap": c[1], "at_cap": c[2]} for (d, r), c in cnt.items()])
    return path.name


def fig_query_budget(root: Path, figs: Path) -> str | None:
    rows = []
    for ds in DATASETS_E2E:
        p = root / "adv" / ds / "adv_summary_test.csv"
        if p.exists():
            rows += [r for r in read_csv(p) if r["metric"] == "CumHFR"]
    if not rows:
        return None
    panels = list(dict.fromkeys((r["dataset"], r["level"]) for r in rows))
    plt = _plt()
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.6), squeeze=False)
    for ax, (ds, lv) in zip(axes[0], panels):
        for m in dict.fromkeys(r["method"] for r in rows):
            sel = sorted((r for r in rows if r["dataset"] == ds and r["level"] == lv and r["method"] == m),
                         key=lambda r: int(r["turn"]))
            t = [int(r["turn"]) for r in sel]
            ax.plot(t, [_f(r["estimate"]) for r in sel], marker="o", ms=3, label=m)
            ax.fill_between(t, [_f(r["ci_lo"]) for r in sel], [_f(r["ci_hi"]) for r in sel], alpha=0.12)
        ax.set_title(f"{ds} · {lv}")
        ax.set_xlabel("lượt (ngân sách truy vấn)")
        ax.set_ylabel("Cumulative HFR (%)")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    path = figs / "query_budget_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


def fig_robustness(root: Path, figs: Path) -> str | None:
    p = root / "results/robust" / "summary_robust_test.csv"
    if not p.exists():
        return None
    rows = [r for r in read_csv(p) if r["metric"] in ("H5Drop", "CN")]
    fams = [f for f in ("dense", "hybrid", "graph") if any(r["family"] == f for r in rows)]
    plt = _plt()
    fig, axes = plt.subplots(2, len(fams), figsize=(4.0 * len(fams), 6.0), squeeze=False)
    for j, fam in enumerate(fams):
        for i, met in enumerate(("H5Drop", "CN")):
            ax = axes[i][j]
            for ds in sorted({r["dataset"] for r in rows if r["family"] == fam}):
                sel = [r for r in rows if r["family"] == fam and r["dataset"] == ds and r["metric"] == met]
                vs = [r["variant"] for r in sel]
                ax.errorbar(range(len(sel)), [_f(r["estimate"]) for r in sel],
                            yerr=[[_f(r["estimate"]) - _f(r["ci_lo"]) for r in sel],
                                  [_f(r["ci_hi"]) - _f(r["estimate"]) for r in sel]], marker="o", ms=3, capsize=2,
                            label=ds)
                ax.set_xticks(range(len(vs)), vs, fontsize=7)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_title(f"{fam}: {met} (pp)")
        axes[0][j].legend(fontsize=6)
    fig.tight_layout()
    path = figs / "robustness_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path.name


# ----------------------------------------------------------------------------- tái lập

def reproducibility(root: Path, configs: Path) -> dict[str, Any]:
    def git(*a):
        r = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    files = sorted([*configs.glob("*.yaml"), *(configs / "prompts").glob("*.txt"),
                    *[p for p in [configs / "models_pinned.json"] if p.exists()],
                    *(root / "requirements").glob("*.txt")])
    try:
        from src import kaggle_io as kio
        arts = {k: [m for _, m in v] for k, v in kio.scan_artifacts().items()}
    except Exception as exc:   # ngoài Kaggle không có /kaggle/input
        arts = {"_error": f"{type(exc).__name__}: {exc}"}
    return {"git_sha": git("rev-parse", "HEAD"), "tags_containing_head": (git("tag", "--contains", "HEAD") or "").split(),
            "tags_at_or_before_head": (git("tag", "--merged", "HEAD") or "").split(),
            "files_sha256": {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha256(p) for p in files},
            "input_artifacts": arts}


# ----------------------------------------------------------------------------- CLI

def run(root: Path, out: Path, configs: Path, partial: bool) -> dict[str, Any]:
    miss = Missing(partial)
    base_cfg = ed.load_yaml(configs / "base.yaml")
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    comps = collect_hypotheses(root, miss)
    mt.write_csv(out / "hypotheses_final.csv", comps)
    summ = hypothesis_summary(comps)
    mt.write_csv(out / "hypotheses_summary.csv", summ)
    n_tab = collect_tables(root, out, miss)
    agree = annotation_agreement(root, miss)
    lr.atomic_write_json(out / "annotation_agreement.json", agree)
    made = [f(root, figs) for f in (fig_pareto, fig_query_budget, fig_robustness)]
    made.append(fig_edit_state(root, figs, float(base_cfg["c2u"]["angle_cap"])))
    rep = reproducibility(root, configs)
    rep["partial"] = partial
    rep["missing"] = list(miss)
    lr.atomic_write_json(out / "reproducibility.json", rep)
    for r in summ:
        ed.log(f"{r['hypothesis']:4s} {r['dataset']:7s} {r['level']:<28s} trước Holm: "
               f"{'đạt' if r['pass_pre_holm'] else 'không đạt'}; sau Holm: {'đạt' if r['pass_post_holm'] else 'không đạt'}")
    res = {"n_components": len(comps), "holm_family_size": comps[0]["holm_family_size"] if comps else 0,
           "n_summary_rows": n_tab, "figures": [m for m in made if m], "missing": list(miss),
           "annotation_sources": agree["sources"], "kappa_e2e_judge": agree["e2e_judge"].get("kappa"),
           "kappa_e2e_judge_ai": agree["e2e_judge_ai"].get("kappa")}
    if not partial and res["holm_family_size"] != 20:
        raise RuntimeError(f"Họ Holm có {res['holm_family_size']} p-value, prereg §5.1 ghi 20")
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--partial", action="store_true", help="DEV_RUN: bỏ qua đầu vào còn thiếu")
    p.add_argument("--root", default=".")
    p.add_argument("--out", default=str(OUT_DIR))
    p.add_argument("--configs-dir", default="configs")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    res = run(Path(a.root), Path(a.out), Path(a.configs_dir), a.partial)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
