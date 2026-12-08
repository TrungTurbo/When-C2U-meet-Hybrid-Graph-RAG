"""Tiêu chí GĐ5 §6 (1): hiệu số C2U-Hybrid − Naive-C2U-Hybrid trên confirmation, có CI.

Tính SAU khi NB10 chính thức chạy xong, theo đúng tiêu chí đã viết sẵn; không đổi tham số nào.
summary_hybrid_confirmation.csv chỉ so mỗi phương pháp với Hybrid-Raw, nên hiệu số giữa hai phương pháp phải tính
lại từ per-query. Cách tính giống `src.metrics.summarize`: ghép cặp từng truy vấn trong cùng unit,
`bootstrap_mean` B = 4000 (ĐX-13), seed = boot_seed(dataset, "confirmation", "C2U-Hybrid|vs-Naive", metric).
Dấu: H5Drop > 0 nghĩa là C2U-Hybrid làm rơi target nhiều hơn Naive; CN > 0 nghĩa là C2U-Hybrid làm hỏng control
nhiều hơn Naive.

    python records/nb10_hybrid/criterion1.py "<output NB10>.zip"   # hoặc thư mục chứa results/hybrid/
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.metrics import METRICS, bootstrap_mean, boot_seed, seed_std  # noqa: E402

PERQUERY = "results/hybrid/perquery_hybrid_confirmation.csv"
METHOD, BASE = "C2U-Hybrid", "Naive-C2U-Hybrid"
KEY = f"{METHOD}|vs-Naive"
OUT = Path(__file__).with_name("criterion1_confirmation.csv")


def _read(src: Path) -> list[dict[str, str]]:
    if src.suffix == ".zip":
        text = zipfile.ZipFile(src).read(PERQUERY).decode("utf-8")
    else:
        text = (src / PERQUERY).read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def main(src: Path) -> None:
    import yaml
    boot = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))["bootstrap"]
    rows = [r for r in _read(src) if r["transform"] == "standard" and r["method"] in (METHOD, BASE)]
    by = {(r["method"], r["unit_id"], r["row_id"]): r for r in rows}
    units: dict[str, list[str]] = {}                       # dataset → unit theo thứ tự xuất hiện (như summarize)
    for r in rows:
        if r["unit_id"] not in units.setdefault(r["dataset"], []):
            units[r["dataset"]].append(r["unit_id"])
    out = []
    for ds, uids in units.items():
        for mname in ("H5Drop", "CN", "TE"):
            mdef = METRICS[mname]
            x, s = [], []
            for uid in uids:
                for r in rows:
                    if r["unit_id"] != uid or r["method"] != METHOD or r["role"] != mdef.role:
                        continue
                    b = by[(BASE, uid, r["row_id"])]
                    x.append(mdef.sign * mdef.scale * (float(r[mdef.column]) - float(b[mdef.column])))
                    s.append(int(r["seed"]))
            x, s = np.array(x), np.array(s)
            res = bootstrap_mean(x, int(boot["B"]), boot_seed(ds, "confirmation", KEY, mname), boot["ci"])
            out.append({"dataset": ds, "method": METHOD, "base_method": BASE, "metric": mname, **res,
                        "seed_std": seed_std(x, s)})
    cols = ["dataset", "method", "base_method", "metric", "estimate", "ci_lo", "ci_hi", "p_one_sided", "seed_std", "n"]
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows({c: o[c] for c in cols} for o in out)
    for o in out:
        print(f"{o['dataset']:7s} {o['metric']:7s} {o['estimate']:+8.3f} [{o['ci_lo']:+8.3f}; {o['ci_hi']:+8.3f}]  n={o['n']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
