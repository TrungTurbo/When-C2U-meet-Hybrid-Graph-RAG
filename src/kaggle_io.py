"""Hạ tầng chạy pipeline C2U trên Kaggle (SPEC §18).

Tóm tắt hợp đồng:
* Repo được clone vào thư mục làm việc ``WS`` (mặc định ``/tmp/c2u``). Mọi module chạy với
  ``cwd = WS`` và đọc/ghi theo **đường dẫn tương đối** (``processed_splits/``, ``cache_embeddings/``...).
* Đầu vào là output của notebook trước (Add Input → Notebook Output). Mỗi output có file
  ``ARTIFACT.json`` ở gốc; ``attach()`` tìm nó dưới ``/kaggle/input`` rồi symlink các thư mục vào WS.
* Đầu ra là thư mục thật trong ``/kaggle/working``, được symlink vào WS bằng ``prepare_outputs()``.
* ``finalize()`` ghi ``ARTIFACT.json``: commit git, đầu vào đã dùng, sha256 từng file, ``split_fingerprint``.

Chỉ dùng thư viện chuẩn, để chạy được ngay sau khi clone (trước khi cài requirements).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

INPUT_ROOT = Path(os.environ.get("C2U_INPUT_ROOT", "/kaggle/input"))
OUTPUT_ROOT = Path(os.environ.get("C2U_OUTPUT_ROOT", "/kaggle/working"))
ARTIFACT_FILE = "ARTIFACT.json"
SCAN_DEPTH = 6
MAX_OUTPUT_FILES = 500  # Kaggle xử lý kém output có quá nhiều file nhỏ

# Dữ liệu nguồn (SPEC §4.1): khóa -> (tên file, Kaggle dataset)
SOURCES = {
    "tofu": ("tofu_retrieval.jsonl", "minhchuh/tofu-data-set"),
    "amazon": ("amazon_test_retrieval.jsonl", "minhchuh/amazone-data"),
    "mnli": ("mnli_retrieval.jsonl", "minhchuh/mnli-dataset"),
    "arxiv": ("arxiv-metadata-oai-snapshot.json", "Cornell-University/arxiv"),
}

# Notebook sinh ra từng hiện vật (SPEC §18.3); dùng trong thông báo lỗi khi thiếu đầu vào.
PRODUCERS = {
    "split": "c2u-01-split",
    "env": "c2u-02-smoke",
    "emb": "c2u-03-encode",
    "acr": "c2u-04-acr",
    "dryrun": "c2u-05-dryrun",
    "emb_transforms": "c2u-06-encode-transforms",
    "dense": "c2u-07-dense",
    "kg": "c2u-08-kg-llm",
    "emb_ext": "c2u-09-encode-ext",
    "hybrid": "c2u-10-hybrid",
    "graph": "c2u-11-graph",
    "test": "c2u-12-final-test",
    "e2e_gen_tofu": "c2u-13-e2e-gen-tofu",
    "e2e_gen_arxiv": "c2u-13-e2e-gen-arxiv",
    "e2e_judge": "c2u-14-e2e-judge",
    "adv_tofu": "c2u-15-adversary-tofu",
    "adv_arxiv": "c2u-15-adversary-arxiv",
    "robust": "c2u-16-robustness",
    "report": "c2u-17-report",
}

_S: dict = {}


class C2UError(RuntimeError):
    """Lỗi hạ tầng: thông báo viết để người chạy notebook biết phải sửa gì."""


# ----------------------------------------------------------------------------- tiện ích

def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _need_init() -> None:
    if not _S:
        raise C2UError("Chưa gọi kio.init(...) (ô khởi động chuẩn).")


def _git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(_S["ws"]), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise C2UError(f"git {' '.join(args)} thất bại: {r.stderr.strip()}")
    return r.stdout.strip()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _walk_limited(root: Path, depth: int):
    """os.walk giới hạn độ sâu; không đi vào bên trong một hiện vật (thư mục có ARTIFACT.json)."""
    if not root.exists():
        return
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        yield d, dirnames, filenames
        if ARTIFACT_FILE in filenames or len(d.parts) - base >= depth:
            dirnames[:] = []


def _is_fixed_ref(ref: str, sha: str) -> bool:
    """REPO_REF là tag hoặc commit sha (không phải nhánh)."""
    r = subprocess.run(["git", "-C", str(_S["ws"]), "show-ref", "--verify", "--quiet", f"refs/tags/{ref}"])
    if r.returncode == 0:
        return True
    return bool(re.fullmatch(r"[0-9a-f]{7,40}", ref)) and sha.startswith(ref)


# ----------------------------------------------------------------------------- khởi tạo

def init(notebook: str, artifact: str, repo: str, repo_ref: str, ws=".", dev_run: bool = False) -> None:
    """Gọi một lần, ngay sau khi clone repo và chdir vào WS."""
    _S.clear()
    _S.update(
        notebook=notebook, artifact=artifact, repo=repo, repo_ref=repo_ref,
        ws=Path(ws).resolve(), dev_run=bool(dev_run), run_id=uuid.uuid4().hex,
        started=_now(), attached={}, outputs=[], sources={}, commands=[],
    )
    _S["git_sha"] = _git("rev-parse", "HEAD")
    _S["ref_is_fixed"] = _is_fixed_ref(repo_ref, _S["git_sha"])
    if not _S["dev_run"] and _git("status", "--porcelain", "--untracked-files=no"):
        raise C2UError("Chạy chính thức trên bản clone đã bị sửa (git status không sạch); code phải đúng như commit.")
    mode = "CHẠY THỬ (DEV_RUN)" if _S["dev_run"] else "CHÍNH THỨC"
    # REPO_REF là nhánh (vd. "main") vẫn chạy chính thức được: code được ghim về đúng commit đã checkout,
    # và git_sha (40 ký tự) ghi vào ARTIFACT.json, nên luôn lần lại được code đã chạy.
    pin = "" if _S["ref_is_fixed"] else f" → ghim commit {_S['git_sha']}"
    print(f"[c2u] {notebook} → hiện vật '{artifact}' | {mode} | {repo}@{repo_ref}{pin} ({_S['git_sha'][:10]})")


# ----------------------------------------------------------------------------- đầu vào

def find_file(name: str) -> Path:
    """Tìm đúng một file tên `name` dưới /kaggle/input (bỏ qua bên trong output notebook)."""
    hits = [d / name for d, _, files in _walk_limited(INPUT_ROOT, SCAN_DEPTH)
            if name in files and name != ARTIFACT_FILE]
    if not hits:
        raise C2UError(f"Không thấy file {name} dưới {INPUT_ROOT}. Kiểm tra Add Input → Datasets.")
    if len(hits) > 1:
        raise C2UError(f"Thấy {len(hits)} file {name}: {[str(h) for h in hits]}. Chỉ gắn một bản.")
    return hits[0]


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if Path(os.readlink(dst)) == src:
            return
        raise C2UError(f"{dst} đã trỏ tới {os.readlink(dst)}; trùng tên thư mục giữa hai hiện vật?")
    if dst.exists():
        raise C2UError(f"{dst} đã tồn tại như thư mục thật trong repo; thư mục dữ liệu không được commit vào git.")
    dst.symlink_to(src, target_is_directory=src.is_dir())


def link_source_data(keys=tuple(SOURCES), versions: dict | None = None, hash_files: bool = True) -> dict:
    """NB01: nối 4 file nguồn vào WS/data/ và ghi lại dataset, version, kích thước, sha256."""
    _need_init()
    versions = versions or {}
    for k in keys:
        fname, ref = SOURCES[k]
        p = find_file(fname)
        _link(p, _S["ws"] / "data" / fname)
        info = {"dataset": ref, "url": f"https://www.kaggle.com/datasets/{ref}",
                "version": versions.get(k), "file": fname, "bytes": p.stat().st_size}
        if hash_files:
            t = time.time()
            info["sha256"] = sha256_file(p)
            print(f"[c2u] sha256 {fname}: {info['sha256'][:16]}… ({time.time() - t:.0f}s)")
        _S["sources"][k] = info
    # split_units đọc file này để ghi `sources` vào manifest (SPEC §5.5), khỏi băm lại file ArXiv.
    (_S["ws"] / "data" / "SOURCES.json").write_text(
        json.dumps(_S["sources"], indent=2, ensure_ascii=False), encoding="utf-8")
    return _S["sources"]


def scan_artifacts() -> dict:
    """Mọi hiện vật đang được gắn: {khóa: [(thư mục gốc, meta), ...]}."""
    found: dict = {}
    for d, _, files in _walk_limited(INPUT_ROOT, SCAN_DEPTH):
        if ARTIFACT_FILE in files:
            meta = json.loads((d / ARTIFACT_FILE).read_text(encoding="utf-8"))
            found.setdefault(meta["artifact"], []).append((d, meta))
    return found


def show_inputs() -> None:
    """In những gì đang có dưới /kaggle/input (để gỡ lỗi khi quên Add Input)."""
    for key, items in sorted(scan_artifacts().items()):
        for root, meta in items:
            tag = " [DEV_RUN]" if meta.get("dev_run") else ""
            print(f"  hiện vật {key:<16} ← {meta.get('notebook')} @ {meta.get('git_sha', '')[:10]}{tag}  ({root})")
    for k, (fname, _) in SOURCES.items():
        try:
            print(f"  nguồn    {k:<16} ← {find_file(fname)}")
        except C2UError:
            pass


def attach(*keys: str, optional: tuple = ()) -> dict:
    """Gắn output của các notebook trước vào WS; kiểm tra cùng một bộ split (lineage)."""
    _need_init()
    found = scan_artifacts()
    res = {}
    for key in (*keys, *optional):
        if key == _S["artifact"]:
            raise C2UError("Không attach chính hiện vật của notebook này; dùng resume_from_previous().")
        cands = found.get(key, [])
        if not cands:
            if key in optional:
                continue
            have = ", ".join(sorted(found)) or "(không có)"
            raise C2UError(
                f"Thiếu đầu vào '{key}': Add Input → Notebook Output → {PRODUCERS.get(key, '?')}. "
                f"Đang có: {have}."
            )
        if len(cands) > 1:
            raise C2UError(f"Có {len(cands)} bản '{key}' đang gắn: {[str(c[0]) for c in cands]}. Chỉ giữ một.")
        root, meta = cands[0]
        if meta.get("dev_run") and not _S["dev_run"]:
            raise C2UError(f"Đầu vào '{key}' là bản chạy thử (DEV_RUN); chạy chính thức không được dùng nó.")
        for folder in meta["folders"]:
            src = root / folder
            if not src.exists():
                raise C2UError(f"Hiện vật '{key}' thiếu thư mục {folder} ({root}).")
            _link(src, _S["ws"] / folder)
        _S["attached"][key] = {k: meta.get(k) for k in
                               ("notebook", "run_id", "git_sha", "repo_ref", "dev_run", "split_fingerprint")}
        _S["attached"][key]["path"] = str(root)
        res[key] = meta
        print(f"[c2u] gắn '{key}' ← {meta.get('notebook')} @ {str(meta.get('git_sha'))[:10]}: {', '.join(meta['folders'])}")
    fps = {k: v["split_fingerprint"] for k, v in _S["attached"].items() if v.get("split_fingerprint")}
    if len(set(fps.values())) > 1:
        raise C2UError(f"Các đầu vào được tạo từ các bộ split KHÁC nhau: {fps}. Gắn lại đúng version.")
    return res


def resume_from_previous(*folders: str) -> bool:
    """Nếu gắn output của chính notebook này (version trước), chép các thư mục (vd. cache LLM) sang output."""
    _need_init()
    cands = scan_artifacts().get(_S["artifact"], [])
    if not cands:
        print("[c2u] không có version trước để tiếp tục; chạy từ đầu.")
        return False
    if len(cands) > 1:
        raise C2UError(f"Có {len(cands)} version trước của '{_S['artifact']}' đang gắn; chỉ giữ một.")
    root, _ = cands[0]
    for folder in folders:
        src, dst = root / folder, OUTPUT_ROOT / folder
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"[c2u] tiếp tục từ version trước: chép {folder}")
    return True


# ----------------------------------------------------------------------------- điều kiện

def require_files(*paths: str) -> None:
    _need_init()
    missing = [p for p in paths if not (_S["ws"] / p).exists()]
    if missing:
        raise C2UError(f"Repo tại {_S['repo_ref']} thiếu: {missing}")


def require_code(*paths: str) -> None:
    """Code mà notebook cần (dòng 'Module cần có' ở đầu notebook) phải có trong repo, kể cả khi DEV_RUN.
    Gọi ở đầu ô làm việc, để notebook của giai đoạn chưa viết code dừng ngay với thông báo rõ ràng."""
    _need_init()
    missing = [p for p in paths if not (_S["ws"] / p).exists()]
    if missing:
        raise C2UError(f"Repo tại {_S['repo_ref']} chưa có code cho notebook này (thiếu: {', '.join(missing)}). "
                       "Giai đoạn này chưa sẵn sàng chạy: xem bảng 'Notebook nào chạy được' "
                       "trong Plan/00_Setup_chung.md.")
    print(f"[c2u] Đủ code: {', '.join(paths)}")


PINNED_FILE = "configs/models_pinned.json"


def use_pinned_models() -> str:
    """Bảo đảm có ``configs/models_pinned.json`` trong WS; trả về nguồn đã dùng ("repo" hoặc "env").

    Ưu tiên file đã commit trong repo. Repo chưa có thì lấy ``env/models.json`` từ output NB02
    (Add Input → Notebook Output → c2u-02-smoke): gắn hiện vật 'env' (được ghi vào ``upstream``
    của ARTIFACT.json; chạy chính thức không nhận bản DEV_RUN) rồi chép vào WS.
    """
    _need_init()
    dst = _S["ws"] / PINNED_FILE
    if dst.exists():
        print(f"[c2u] revision mô hình ← {PINNED_FILE} (repo @ {_S['repo_ref']})")
        return "repo"
    if "env" not in scan_artifacts():
        raise C2UError(
            f"Repo tại {_S['repo_ref']} thiếu {PINNED_FILE}. Commit file này, hoặc "
            f"Add Input → Notebook Output → {PRODUCERS['env']} (lấy env/models.json)."
        )
    attach("env")
    src = _S["ws"] / "env" / "models.json"
    if not src.exists():
        raise C2UError(f"Hiện vật 'env' không có env/models.json: {PRODUCERS['env']} phải chạy bước 'pin' (MODE='full').")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise C2UError("env/models.json rỗng hoặc sai dạng {hf_id: sha}.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"[c2u] revision mô hình ← env/models.json của {PRODUCERS['env']} ({len(data)} mô hình) → {PINNED_FILE}")
    return "env"


def require_tag(tag: str) -> None:
    """REPO_REF phải chứa tag (vd. lock-dense, prereg-test)."""
    _need_init()
    r = subprocess.run(["git", "-C", str(_S["ws"]), "merge-base", "--is-ancestor", tag, "HEAD"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise C2UError(f"REPO_REF={_S['repo_ref']!r} chưa chứa tag '{tag}'. Gắn tag trước, rồi chạy lại.")


def require_approved(*codes: str) -> None:
    """Các đề xuất ĐX phải có trạng thái 'Đã duyệt' trong SPEC §16. DEV_RUN: chỉ cảnh báo."""
    _need_init()
    spec = _S["ws"] / "Plan" / "99_Dac_ta_cho_AI.md"
    status = {}
    for line in spec.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(ĐX-\d+[a-z]?)\s*\|", line)   # mã có thể có hậu tố chữ, vd. ĐX-23a
        if m:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            status[m.group(1)] = cells[-1]
    missing = [c for c in codes if c not in status]
    pending = [c for c in codes if c in status and "đã duyệt" not in status[c].lower()]
    if not missing and not pending:
        print(f"[c2u] ĐX đã duyệt: {', '.join(codes)}")
        return
    parts = []
    if pending:
        parts.append(f"Đề xuất chưa duyệt trong SPEC §16: {', '.join(pending)}")
    if missing:
        parts.append(f"Không có dòng nào trong bảng SPEC §16 cho: {', '.join(missing)}")
    msg = "; ".join(parts)
    if _S["dev_run"]:
        print(f"[c2u] CẢNH BÁO (DEV_RUN): {msg}")
    else:
        raise C2UError(msg)


# ----------------------------------------------------------------------------- đầu ra & chạy lệnh

def prepare_outputs(*folders: str) -> None:
    """Tạo thư mục thật trong /kaggle/working và symlink vào WS."""
    _need_init()
    for folder in folders:
        out = OUTPUT_ROOT / folder
        out.mkdir(parents=True, exist_ok=True)
        _link(out, _S["ws"] / folder)
        if folder not in _S["outputs"]:
            _S["outputs"].append(folder)


def run_module(module: str, *args, env: dict | None = None) -> None:
    """Chạy `python -m module args` trong WS, in log trực tiếp; mã thoát khác 0 thì dừng notebook."""
    _need_init()
    cmd = [sys.executable, "-m", module, *[str(a) for a in args]]
    print("$", " ".join(cmd[1:]), flush=True)
    t = time.time()
    p = subprocess.Popen(cmd, cwd=_S["ws"], env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    _S["commands"].append({"cmd": cmd[1:], "rc": rc, "seconds": round(time.time() - t, 1)})
    if rc != 0:
        raise C2UError(f"Lệnh lỗi (mã {rc}): {' '.join(cmd[1:])}")


def run_sharded(module: str, *args, n: int = 2, gpus: bool = True, poll: int = 60) -> None:
    """Chạy n tiến trình song song, mỗi tiến trình thêm `--shard i/n`.

    gpus=True: tiến trình i thấy đúng GPU i (CUDA_VISIBLE_DEVICES=i).
    gpus=False: chạy CPU, mỗi tiến trình 1 luồng (để kết quả tái lập từng bit, ĐX-08).
    """
    _need_init()
    logdir = OUTPUT_ROOT / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    procs = []
    t = time.time()
    # Lượt thứ 2 trở đi của cùng module (vd NB04: bản chính rồi bản ep1) ghi log tên khác, không ghi đè lượt trước.
    stem = f"{_S['artifact']}_{module.rsplit('.', 1)[-1]}"
    k = 1
    while any((logdir / f"{stem}{'' if k == 1 else f'_run{k}'}_shard{i}of{n}.log").exists() for i in range(n)):
        k += 1
    stem += "" if k == 1 else f"_run{k}"
    for i in range(n):
        # PYTHONUNBUFFERED: stdout ghi vào file nên mặc định bị gom; thiếu nó thì log chỉ hiện khi shard kết thúc.
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i) if gpus else "", "PYTHONUNBUFFERED": "1"}
        if not gpus:
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        cmd = [sys.executable, "-m", module, *[str(a) for a in args], "--shard", f"{i}/{n}"]
        log = logdir / f"{stem}_shard{i}of{n}.log"
        f = open(log, "w", encoding="utf-8")
        print("$", " ".join(cmd[1:]), f"→ logs/{log.name}", flush=True)
        procs.append((i, subprocess.Popen(cmd, cwd=_S["ws"], env=env, stdout=f, stderr=subprocess.STDOUT), f, log))
    def _last_line(log):
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-1].split("\r")[-1][:150] if lines else ""   # tqdm ghi nhiều bản cập nhật trên 1 dòng (\r)

    ended: dict[int, float] = {}   # shard → thời điểm kết thúc, để ghi thời gian thật của từng shard
    stopped: list[int] = []        # shard bị dừng vì shard khác đã lỗi
    last = time.time()
    while len(ended) < n:
        time.sleep(min(5, poll))
        newly = [(i, p, log) for i, p, _, log in procs if i not in ended and p.poll() is not None]
        for i, p, log in newly:
            ended[i] = time.time()
            print(f"  [shard {i}] xong (mã {p.returncode}) sau {ended[i] - t:.0f}s | {_last_line(log)}", flush=True)
        if any(p.returncode not in (None, 0) for _, p, _, _ in procs):
            # Một shard lỗi thì cả lệnh sẽ lỗi: dừng các shard còn chạy ngay để khỏi tốn quota GPU.
            # Các module ghi file nguyên tử (tmp + os.replace), nên dừng giữa chừng không để lại file hỏng.
            for i, p, _, _ in procs:
                if p.poll() is None:
                    p.terminate()
                    stopped.append(i)
            for i, p, _, _ in procs:
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                ended.setdefault(i, time.time())
            break
        if time.time() - last < poll:
            continue
        last = time.time()
        for i, p, _, log in procs:
            if i not in ended:
                print(f"  [shard {i}] đang chạy {time.time() - t:.0f}s | {_last_line(log)}", flush=True)
    failed = []
    for i, p, f, log in procs:
        f.close()
        _S["commands"].append({"cmd": [module, *map(str, args), "--shard", f"{i}/{n}"],
                               "rc": p.returncode, "seconds": round(ended[i] - t, 1)})
        if i in stopped:
            print(f"----- shard {i} bị dừng vì shard khác lỗi -----")
            continue
        if p.returncode != 0:
            failed.append(i)
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print(f"----- shard {i} lỗi (mã {p.returncode}), 40 dòng cuối {log.name} -----")
            print("\n".join(tail))
    if failed:
        raise C2UError(f"{module}: shard {failed} lỗi; log đầy đủ trong output/logs/.")
    print(f"[c2u] {module}: {n} shard xong sau {time.time() - t:.0f}s")


# ----------------------------------------------------------------------------- kết thúc

def _hash_tree(folder: str) -> dict:
    root = OUTPUT_ROOT / folder
    return {str(p.relative_to(OUTPUT_ROOT)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def split_fingerprint(files: dict) -> str:
    """Dấu vân tay của bộ split = sha256 của danh sách (đường dẫn, sha256) trong processed_splits/."""
    rows = sorted(f"{k}\t{v}" for k, v in files.items() if k.startswith("processed_splits/"))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


TRACKED_PACKAGES = ("torch", "transformers", "sentence-transformers", "vllm", "huggingface-hub", "numpy",
                    "scipy", "scikit-learn", "networkx", "rank-bm25", "concept-erasure", "pyyaml")


def package_versions() -> dict:
    """Phiên bản các gói ảnh hưởng tới kết quả (None nếu chưa cài); dùng để ghim requirements (Miền 8)."""
    from importlib import metadata
    out = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def cpu_info() -> dict:
    """Loại CPU của phiên: checkpoint ACR chỉ giống từng bit giữa hai máy cùng loại CPU (SPEC §15.2)."""
    import platform
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        import torch
        capability = torch.backends.cpu.get_cpu_capability()
    except Exception:
        capability = None
    return {"machine": platform.machine(), "model_name": model, "torch_cpu_capability": capability,
            "n_cpus": os.cpu_count()}


def finalize(extra: dict | None = None) -> dict:
    """Ghi /kaggle/working/ARTIFACT.json. Gọi ở ô cuối, sau khi mọi bước đã thành công."""
    _need_init()
    if not _S["outputs"]:
        raise C2UError("Chưa có thư mục đầu ra (prepare_outputs).")
    files = {}
    for folder in _S["outputs"]:
        files.update(_hash_tree(folder))
    if "processed_splits" in _S["outputs"]:
        fp = split_fingerprint(files)
    else:
        fps = {v["split_fingerprint"] for v in _S["attached"].values() if v.get("split_fingerprint")}
        fp = fps.pop() if fps else None
    meta = {
        "artifact": _S["artifact"], "notebook": _S["notebook"], "run_id": _S["run_id"],
        "dev_run": _S["dev_run"], "started_utc": _S["started"], "finished_utc": _now(),
        "repo": _S["repo"], "repo_ref": _S["repo_ref"], "git_sha": _S["git_sha"],
        "ref_is_fixed": _S["ref_is_fixed"], "split_fingerprint": fp, "folders": _S["outputs"],
        "upstream": _S["attached"], "sources": _S["sources"], "commands": _S["commands"],
        "python": sys.version.split()[0], "packages": package_versions(), "cpu": cpu_info(), "extra": extra or {},
        "files_sha256": files,
    }
    (OUTPUT_ROOT / ARTIFACT_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    n_all = sum(1 for p in OUTPUT_ROOT.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in OUTPUT_ROOT.rglob("*") if p.is_file())
    print(f"[c2u] ARTIFACT.json: {len(files)} file dữ liệu, tổng output {n_all} file, {size / 1e9:.2f} GB")
    if fp:
        print(f"[c2u] split_fingerprint = {fp}")
    if n_all > MAX_OUTPUT_FILES:
        print(f"[c2u] CẢNH BÁO: output có {n_all} file (> {MAX_OUTPUT_FILES}); nên gom file nhỏ (SPEC §18.5).")
    return meta


def compare_with_peer() -> None:
    """Kiểm tra đồng thuận (ĐX-31): so output vừa tạo với output cùng loại từ tài khoản kia (nếu có gắn)."""
    _need_init()
    mine_path = OUTPUT_ROOT / ARTIFACT_FILE
    if not mine_path.exists():
        raise C2UError("Gọi finalize() trước compare_with_peer().")
    cands = scan_artifacts().get(_S["artifact"], [])
    if not cands:
        print("[c2u] không gắn output của tài khoản kia; bỏ qua kiểm tra đồng thuận.")
        return
    mine = json.loads(mine_path.read_text(encoding="utf-8"))
    for root, peer in cands:
        a, b = mine["files_sha256"], peer["files_sha256"]
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        same_fp = mine.get("split_fingerprint") == peer.get("split_fingerprint")
        print(f"[c2u] so với {peer.get('notebook')} ({root}): split_fingerprint "
              f"{'GIỐNG' if same_fp else 'KHÁC'}; {len(diff)} file khác nhau")
        for k in diff[:20]:
            print("   ", k)
