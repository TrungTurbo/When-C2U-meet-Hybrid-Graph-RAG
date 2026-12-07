"""Huấn luyện ACR offline cho 60 unit và đóng băng checkpoint (GĐ2 Gói 2.3; SPEC §7.4–§7.5, §15.2, §18.4).

Lệnh (notebook NB04):
    python -m src.train_acr --units all --max-epochs 10 [--shard i/n]
    python -m src.train_acr --units all --max-epochs 1 --tag ep1 [--shard i/n]
    python -m src.train_acr --summary
    python -m src.train_acr --compare <a.pt> <b.pt>      # kiểm đồng thuận giữa hai tài khoản (§15.2)
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.acr_dataset import load_unit_data, np_rng, parse_split_name, sample_negatives, split_train_val, torch_gen
from src.acr_model import ACR, atom_count, loss_terms

CKPT_DIR = Path("checkpoints")
SUMMARY_FILE = "acr_summary.csv"
METRICS = ("total", "tri", "align", "ent", "cos_align", "triplet_acc")
EVAL_CHUNK = 256   # chỉ để giới hạn bộ nhớ khi đánh giá; không ảnh hưởng gì tới huấn luyện


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# SPEC §7.4 [ĐX-08]: CPU, 1 luồng, thuật toán tất định
def set_deterministic() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


# SPEC §15.2: bit-identical chỉ đòi được khi hai máy cùng loại CPU
def cpu_info() -> dict[str, Any]:
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        capability = torch.backends.cpu.get_cpu_capability()
    except Exception:  # torch cũ
        capability = None
    return {"machine": platform.machine(), "model_name": model or platform.processor() or None,
            "torch_cpu_capability": capability, "torch": torch.__version__, "num_threads": torch.get_num_threads()}


def unit_ckpt_path(unit_id: str, tag: str | None, ckpt_dir: Path = CKPT_DIR) -> Path:
    return ckpt_dir / (f"acr_{unit_id}_{tag}.pt" if tag else f"acr_{unit_id}.pt")


def resolve_units(unit_args: list[str], splits_dir: Path, encoders: list[str]) -> list[tuple[str, str, str]]:
    """Danh sách (unit_id, split, encoder) theo thứ tự cố định để chia shard (SPEC §18.4).

    Xếp theo (encoder, split) như encode_cache: mỗi shard nhận số unit gần bằng nhau của từng encoder,
    nên unit nặng (qwen3, N = 2048) không dồn vào một tiến trình.
    """
    splits = sorted(p.name for p in splits_dir.iterdir() if p.is_dir())
    all_units = sorted(((f"{sp}_{enc}", sp, enc) for sp in splits for enc in encoders), key=lambda u: (u[2], u[1]))
    if unit_args == ["all"]:
        return all_units
    known = {u[0]: u for u in all_units}
    missing = [u for u in unit_args if u not in known]
    if missing:
        raise ValueError(f"Unit không có trong {splits_dir} × {encoders}: {missing}")
    return [u for u in all_units if u[0] in set(unit_args)]


def _parse_shard(shard: str | None) -> tuple[int, int]:
    if not shard:
        return 0, 1
    i, _, n = shard.partition("/")
    i, n = int(i), int(n)
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard không hợp lệ: {shard!r}")
    return i, n


def _atomic_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# SPEC §7.3: trung bình theo dòng trên cả tập
@torch.no_grad()
def evaluate(model: ACR, q: torch.Tensor, d: torch.Tensor, idx: np.ndarray, neg: np.ndarray, acr_cfg: dict) -> dict[str, float]:
    sums = {k: 0.0 for k in METRICS}
    for s in range(0, len(idx), EVAL_CHUNK):
        i = torch.from_numpy(idx[s:s + EVAL_CHUNK])
        j = torch.from_numpy(neg[s:s + EVAL_CHUNK])
        terms = loss_terms(model, q[i], d[i], d[j], acr_cfg)
        for k in METRICS:
            sums[k] += float(terms[k].double().sum())
    return {k: v / len(idx) for k, v in sums.items()}


def _finite(metrics: dict[str, float]) -> bool:
    return all(math.isfinite(v) for v in metrics.values())


# SPEC §7.4
def train_unit(unit_id: str, split: str, encoder: str, max_epochs: int, base_cfg: dict,
               splits_dir: Path, cache_dir: Path, log=print) -> dict[str, Any]:
    """Huấn luyện một unit; trả về payload checkpoint (chưa ghi file)."""
    acr_cfg = base_cfg["acr"]
    dataset, k = parse_split_name(split)
    data = load_unit_data(splits_dir / split, cache_dir / f"{unit_id}.pt")
    n_rows, dim = data.q.shape
    n_atoms = atom_count(acr_cfg, dataset, encoder)

    seeds = {   # ĐX-08
        "acr_split": ["k", "dataset", "acr_split"],
        "acr_init": ["k", "dataset", "encoder", "acr_init"],
        "acr_neg": ["k", "dataset", "acr_neg", "e"],
        "acr_shuffle": ["k", "dataset", "acr_shuffle", "e"],
    }
    train_idx, val_idx = split_train_val(n_rows, float(acr_cfg["val_fraction"]), np_rng(k, dataset, "acr_split"))
    model = ACR(n_atoms, dim, torch_gen(k, dataset, encoder, "acr_init"), acr_cfg["tau"], acr_cfg["norm_eps"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(acr_cfg["lr"]), weight_decay=float(acr_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=float(acr_cfg["scheduler"]["factor"]), patience=int(acr_cfg["scheduler"]["patience"]))
    bs = int(acr_cfg["batch_size"])
    patience = int(acr_cfg["early_stop_patience"])

    # Epoch 0 = đo trước bước cập nhật đầu tiên [PLAN]. d⁻ của val bốc một lần ở đây và giữ cố định
    # cho mọi epoch (quyết định 08/12/2026), để val loss giữa các epoch so được với nhau.
    # Thứ tự gọi rng của acr_neg/0: val trước, rồi train (chỉ dùng cho số liệu epoch 0).
    rng0 = np_rng(k, dataset, "acr_neg", 0)
    val_neg, redraw_val = sample_negatives(val_idx, data.doc_hash, rng0)
    train_neg0, redraw0 = sample_negatives(train_idx, data.doc_hash, rng0)
    model.eval()
    history = [{"epoch": 0, "lr": float(acr_cfg["lr"]), "neg_redraws": redraw0 + redraw_val,
                "train": evaluate(model, data.q, data.d, train_idx, train_neg0, acr_cfg),
                "val": evaluate(model, data.q, data.d, val_idx, val_neg, acr_cfg)}]
    log(f"[train_acr] {unit_id}: n={n_rows} (train {len(train_idx)}, val {len(val_idx)}), N={n_atoms}, d={dim}; "
        f"epoch 0 val={history[0]['val']['total']:.6f}")

    best_epoch, best_val, best_state, since_best = None, math.inf, None, 0
    stopped_early = False
    for e in range(1, max_epochs + 1):
        t0 = time.time()
        neg, redraws = sample_negatives(train_idx, data.doc_hash, np_rng(k, dataset, "acr_neg", e))
        order = torch.randperm(len(train_idx), generator=torch_gen(k, dataset, "acr_shuffle", e)).numpy()
        lr = float(opt.param_groups[0]["lr"])
        model.train()
        sums = {m: 0.0 for m in METRICS}
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            i, j = torch.from_numpy(train_idx[b]), torch.from_numpy(neg[b])
            terms = loss_terms(model, data.q[i], data.d[i], data.d[j], acr_cfg)
            loss = terms["total"].mean()          # trung bình theo batch [PLAN]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for m in METRICS:
                sums[m] += float(terms[m].detach().double().sum())
        model.eval()
        val = evaluate(model, data.q, data.d, val_idx, val_neg, acr_cfg)
        train = {m: v / len(order) for m, v in sums.items()}
        if not (_finite(train) and _finite(val)):
            raise FloatingPointError(f"{unit_id}: loss NaN/Inf ở epoch {e}")
        history.append({"epoch": e, "lr": lr, "neg_redraws": redraws, "train": train, "val": val})
        sched.step(val["total"])
        if val["total"] < best_val:      # bản chính = epoch có val loss thấp nhất trong các epoch đã huấn luyện (ĐX-09)
            best_epoch, best_val, since_best = e, val["total"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            since_best += 1
        log(f"[train_acr] {unit_id}: epoch {e} lr={lr:.2e} train={train['total']:.6f} val={val['total']:.6f} "
            f"acc={val['triplet_acc']:.3f} ({time.time() - t0:.1f}s)")
        if since_best >= patience and e < max_epochs:
            stopped_early = True
            break

    model.load_state_dict(best_state)
    A = model.atoms().detach().clone().contiguous()
    W = model.W.detach().clone().contiguous()
    return {
        "unit_id": unit_id, "dataset": dataset, "seed_k": k, "encoder": encoder,
        "A": A, "W": W, "N": n_atoms, "d": dim,
        "max_epochs": max_epochs, "epochs_run": len(history) - 1, "best_epoch": best_epoch,
        "stopped_early": stopped_early, "history": history,
        "n_train": len(train_idx), "n_val": len(val_idx),
        "config": copy.deepcopy(acr_cfg), "seeds": seeds,
        "train_acr_sha256": data.train_acr_sha256, "cache_sha256": data.cache_sha256,
        "cpu": cpu_info(),
    }


def run_training(unit_args: list[str], max_epochs: int | None, tag: str | None, shard: str | None,
                 configs_dir: Path = Path("configs"), splits_dir: Path = Path("processed_splits"),
                 cache_dir: Path = Path("cache_embeddings"), ckpt_dir: Path = CKPT_DIR) -> list[Path]:
    set_deterministic()
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    if str(base_cfg["acr"]["device"]) != "cpu":
        raise ValueError("ĐX-08: ACR huấn luyện trên CPU (acr.device phải là 'cpu').")
    max_epochs = int(max_epochs if max_epochs is not None else base_cfg["acr"]["max_epochs"])
    units = resolve_units(unit_args, splits_dir, list(base_cfg["encoders"]))
    si, sn = _parse_shard(shard)
    mine = [u for j, u in enumerate(units) if j % sn == si]
    pending = [u for u in mine if not unit_ckpt_path(u[0], tag, ckpt_dir).exists()]
    print(f"[train_acr] tag={tag or 'main'} max_epochs={max_epochs} shard={si}/{sn}: "
          f"tổng={len(mine)}, cần làm={len(pending)}, bỏ qua={len(mine) - len(pending)}", flush=True)
    written = []
    for n_done, (unit_id, split, enc) in enumerate(pending, 1):
        t0 = time.time()
        payload = train_unit(unit_id, split, enc, max_epochs, base_cfg, splits_dir, cache_dir)
        payload["tag"] = tag
        path = unit_ckpt_path(unit_id, tag, ckpt_dir)
        _atomic_save(path, payload)
        written.append(path)
        print(f"[train_acr] ({n_done}/{len(pending)}) Đã ghi {path} sau {time.time() - t0:.1f}s, "
              f"best_epoch={payload['best_epoch']}", flush=True)
    return written


# GĐ2 §3 tiêu chí nghiệm thu
def check_checkpoint(ck: dict, base_cfg: dict) -> dict[str, Any]:
    hist = ck["history"]
    best = next(h for h in hist if h["epoch"] == ck["best_epoch"])
    ep0 = hist[0]
    A, W = ck["A"], ck["W"]
    exp_n = atom_count(base_cfg["acr"], ck["dataset"], ck["encoder"])
    row_err = float((A.double().norm(dim=1) - 1).abs().max())
    finite = bool(torch.isfinite(A).all() and torch.isfinite(W).all()) and all(
        _finite(h["train"]) and _finite(h["val"]) for h in hist)
    row = {
        "unit_id": ck["unit_id"], "tag": ck.get("tag") or "main", "N": A.shape[0], "d": A.shape[1],
        "epochs_run": ck["epochs_run"], "best_epoch": ck["best_epoch"], "stopped_early": ck["stopped_early"],
        "val_total_ep0": ep0["val"]["total"], "val_total_best": best["val"]["total"],
        **{f"val_{m}_best": best["val"][m] for m in ("tri", "align", "ent", "cos_align", "triplet_acc")},
        "val_triplet_acc_ep0": ep0["val"]["triplet_acc"], "A_row_norm_maxerr": row_err,
    }
    checks = {
        "finite": finite,
        "shape": tuple(A.shape) == (exp_n, ck["d"]) and tuple(W.shape) == (ck["d"], ck["d"]),
        "row_norm": row_err <= 1e-5,
        "loss_below_ep0": best["val"]["total"] < ep0["val"]["total"],
    }
    row.update({f"ok_{k}": v for k, v in checks.items()})
    row["ok"] = all(checks.values())
    return row


def run_summary(configs_dir: Path = Path("configs"), ckpt_dir: Path = CKPT_DIR) -> int:
    base_cfg = _load_yaml(configs_dir / "base.yaml")
    paths = sorted(ckpt_dir.glob("acr_*.pt"))
    if not paths:
        print(f"[train_acr] Không có checkpoint nào trong {ckpt_dir}")
        return 1
    rows = [check_checkpoint(torch.load(p, map_location="cpu", weights_only=False), base_cfg) for p in paths]
    out = ckpt_dir / SUMMARY_FILE
    tmp = out.with_name(f".{out.name}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    bad = [r for r in rows if not r["ok"]]
    for tag in sorted({r["tag"] for r in rows}):
        rs = [r for r in rows if r["tag"] == tag]
        print(f"[train_acr] {tag}: {len(rs)} checkpoint; val acc tốt nhất TB={np.mean([r['val_triplet_acc_best'] for r in rs]):.3f} "
              f"(epoch 0: {np.mean([r['val_triplet_acc_ep0'] for r in rs]):.3f}); "
              f"cos align TB={np.mean([r['val_cos_align_best'] for r in rs]):.4f}; "
              f"best_epoch: {sorted({r['best_epoch'] for r in rs})}")
    print(f"[train_acr] Đã ghi {out} ({len(rows)} dòng); {len(bad)} checkpoint KHÔNG đạt.")
    for r in bad:
        print("   KHÔNG ĐẠT:", r["unit_id"], r["tag"], {k: v for k, v in r.items() if k.startswith("ok_") and not v})
    return 1 if bad else 0


# SPEC §15.2: kiểm đồng thuận ACR giữa hai tài khoản
COMPARE_TOL = {"A": 1e-4, "W": 1e-4, "loss": 1e-5}


def compare_checkpoints(a: dict, b: dict) -> dict[str, Any]:
    """Cùng loại CPU (torch_cpu_capability và model_name) → phải giống từng bit.
    Khác loại CPU → chấp nhận lệch nhỏ (COMPARE_TOL), vì thư viện torch chọn đường tính theo CPU."""
    same_cpu = (a["cpu"].get("torch_cpu_capability"), a["cpu"].get("model_name")) == (
        b["cpu"].get("torch_cpu_capability"), b["cpu"].get("model_name"))
    bit = torch.equal(a["A"], b["A"]) and torch.equal(a["W"], b["W"]) and a["history"] == b["history"]
    dA = float((a["A"] - b["A"]).abs().max()) if a["A"].shape == b["A"].shape else math.inf
    dW = float((a["W"] - b["W"]).abs().max()) if a["W"].shape == b["W"].shape else math.inf
    la = [h["val"]["total"] for h in a["history"]]
    lb = [h["val"]["total"] for h in b["history"]]
    dl = max(abs(x - y) for x, y in zip(la, lb)) if len(la) == len(lb) else math.inf
    same_setup = (a["train_acr_sha256"], a["cache_sha256"], a["best_epoch"]) == (
        b["train_acr_sha256"], b["cache_sha256"], b["best_epoch"])
    if same_cpu:
        ok = bit
    else:
        ok = same_setup and dA <= COMPARE_TOL["A"] and dW <= COMPARE_TOL["W"] and dl <= COMPARE_TOL["loss"]
    return {"same_cpu": same_cpu, "bit_identical": bit, "same_inputs": same_setup,
            "max_abs_dA": dA, "max_abs_dW": dW, "max_abs_dval_loss": dl, "ok": ok}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện ACR (SPEC §7, §18.4).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--units", nargs="+", help="all | danh sách unit_id")
    g.add_argument("--summary", action="store_true", help="Bảng tiêu chí nghiệm thu → checkpoints/acr_summary.csv")
    g.add_argument("--compare", nargs=2, metavar=("A_PT", "B_PT"), help="So hai checkpoint (§15.2)")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--tag", default=None, help="Hậu tố tên file, vd ep1 → acr_<unit>_ep1.pt")
    p.add_argument("--shard", default=None, help="i/n")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.summary:
        return run_summary()
    if args.compare:
        a, b = (torch.load(x, map_location="cpu", weights_only=False) for x in args.compare)
        res = compare_checkpoints(a, b)
        print(f"[train_acr] CPU A: {a['cpu']}\n[train_acr] CPU B: {b['cpu']}")
        print("[train_acr] So sánh:", res)
        return 0 if res["ok"] else 1
    run_training(args.units, args.max_epochs, args.tag, args.shard)
    return 0


if __name__ == "__main__":
    sys.exit(main())
