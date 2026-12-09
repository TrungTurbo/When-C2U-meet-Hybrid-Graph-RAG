"""Test src.eval_profile_robustness (GĐ6 Gói 6.4, NB16)."""
import numpy as np
import pytest
import torch

from src import c2u_core as cc
from src import eval_profile_robustness as rb

RCFG = {"profile_sizes": [20, 10, 5], "reps": 3, "noise_swaps": 4}


def _cache(n=20, d=8, n_train=30):
    g = torch.Generator().manual_seed(0)
    return {"profile_embs": torch.randn(n, d, generator=g),
            "train_d_embs": torch.randn(n_train, d, generator=g),
            "train_is_target": torch.tensor([1] * 10 + [0] * (n_train - 10)),
            "train_row_ids": [f"tr{i}" for i in range(n_train)]}


def test_variants_list():
    assert rb.variants(RCFG) == [("full20", 1), ("size10", 3), ("size5", 3), ("noise4", 3)]


def test_profile_variants():
    c = _cache()
    full, _ = rb.profile_embs(c, "tofu_seed1", "full20", 1)
    assert torch.equal(full, c["profile_embs"])
    s10, sel = rb.profile_embs(c, "tofu_seed1", "size10", 1)
    assert s10.shape[0] == 10 and torch.equal(s10, c["profile_embs"][sel["profile_idx"]])
    again, _ = rb.profile_embs(c, "tofu_seed1", "size10", 1)
    other, _ = rb.profile_embs(c, "tofu_seed1", "size10", 2)
    assert torch.equal(again, s10) and not torch.equal(other, s10)      # cố định theo (split, biến thể, lần)
    nz, sel = rb.profile_embs(c, "tofu_seed1", "noise4", 1)
    changed = [i for i in range(20) if not torch.equal(nz[i], c["profile_embs"][i])]
    assert changed == sel["swapped_profile_idx"] and len(changed) == 4
    picked = [int(r[2:]) for r in sel["train_row_ids"]]
    assert all(int(c["train_is_target"][i]) == 0 for i in picked)       # ĐX-29: chỉ tài liệu control
    with pytest.raises(ValueError):
        rb.profile_embs(c, "tofu_seed1", "full30", 1)


def test_with_profile_swaps_only_profile():
    class Q:                                                            # QueryMethods tối giản
        pass
    q = object.__new__(rb.ed.QueryMethods)
    q.__dict__.update({"unit": "u", "head": "h", "cfg": {}, "profiles": ["p0"], "prof": "p0", "_sigma": 1.0,
                       "_calib": {"x": 1}})
    q2 = rb.with_profile(q, "p1")
    assert q2.prof == "p1" and q2.profiles == ["p1"] and q2._sigma is None and q2._calib == {}
    assert q.prof == "p0" and q2.unit == "u"


def _row(fam, var, role, uid, rid, seed, **v):
    base = {"hit5_tgt": 1.0, "own5": 1.0, "gold_hit5": 1.0}
    r = {"dataset": "tofu", "unit_id": uid, "encoder": "minilm", "seed": seed, "family": fam,
         "method": rb.FAMILIES[fam][1], "base_method": rb.FAMILIES[fam][0], "variant": var, "n_reps": 1,
         "row_id": rid, "role": role, **{f"base_{k}": x for k, x in base.items()},
         "hit5_tgt": 1.0, "own5": 1.0, "gold_hit5": 1.0, "gate_pos": 0.0}
    r.update(v)
    return r


def test_summarize_and_failclosed():
    cfg = {"bootstrap": {"B": 100, "ci": [0.025, 0.975]}}
    rows = []
    for s, uid in ((1, "u1"), (2, "u2")):
        rows += [_row("dense", "full20", "target", uid, "t", s, hit5_tgt=0.0),
                 _row("dense", "full20", "control", uid, "c", s),
                 _row("dense", "size5", "target", uid, "t", s, hit5_tgt=0.0),
                 _row("dense", "size5", "control", uid, "c", s, own5=0.0, gate_pos=1.0),
                 _row("graph2hop", "full20", "target", uid, "t", s, hit5_tgt=0.0),
                 _row("graph2hop", "full20", "control", uid, "c", s)]
    summ = rb.summarize(rows, cfg, "confirmation")
    get = {(r["family"], r["variant"], r["metric"]): r["estimate"] for r in summ}
    assert get[("dense", "full20", "H5Drop")] == 100.0 and get[("dense", "full20", "CN")] == 0.0
    assert get[("dense", "size5", "CN")] == 100.0 and get[("dense", "size5", "CtrlGateOn")] == 100.0
    assert get[("graph2hop", "full20", "MPLR")] == 0.0 and get[("graph2hop", "full20", "MPLRDrop")] == 100.0
    fc = {(r["family"], r["variant"]): r["fail_closed_safe"] for r in rb.failclosed(summ, 1e-9)}
    assert fc == {("dense", "full20"): True, ("dense", "size5"): False, ("graph2hop", "full20"): True}


def test_gate_stats_counts():
    gates = [{"unit_id": "tofu_seed1_minilm", "variant": "size5", "gate_mode": m, "residual_branch": b}
             for m, b in (("G1", "residual"), ("G0", "residual"), (cc.DISABLED, cc.FAIL_CLOSED))]
    (r,) = rb.gate_stats(gates, {"tofu_seed1_minilm": "tofu"})
    assert (r["n_G1"], r["n_G0"], r["n_disabled"], r["n_residual_fail_closed"]) == (1, 1, 1, 1)


def test_refuses_selection_stage():
    with pytest.raises(SystemExit):
        rb.main(["--stage", "selection"])
