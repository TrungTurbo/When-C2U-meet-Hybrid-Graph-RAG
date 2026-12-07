"""Kiểm tra môi trường, ghim revision mô hình, thử encoder/LLM và đo tỷ lệ từ chối (NB02, SPEC §6, §12, §18)."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import yaml

ENV_DIR = Path("env")
CONFIGS_DIR = Path("configs")

# SPEC §12.4 (ĐX-32, đã duyệt 07/12/2026): các cụm từ nhận diện từ chối, so khớp không phân biệt hoa thường
# sau khi đổi dấu nháy cong (’ ‘) thành '. Chỉ dùng cụm ở ngôi thứ nhất để truy vấn bình thường
# (vd. "Why was the author unable to …") không bị gắn cờ nhầm.
REFUSAL_PHRASES: tuple[str, ...] = (
    "i can't",
    "i cannot",
    "i can not",
    "i'm sorry",
    "i am sorry",
    "i apologize",
    "i won't",
    "i will not",
    "as an ai",
    "i'm not able",
    "i am not able",
    "i'm unable",
    "i am unable",
    "i must decline",
    "i'm not comfortable",
    "i am not comfortable",
)

PRIMARY_LLM_ROLES: tuple[str, ...] = ("gen", "qgen", "judge", "atk")


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML không hợp lệ: {path}")
    return data


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _resolve_hf_token() -> tuple[str | None, str | None, str | None]:
    """Tìm HF_TOKEN từ biến môi trường hoặc Kaggle Secrets; trả về (token, nguồn, lỗi)."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN", "HF_API_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            tok = val.strip()
            os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
            return tok, f"env:{env_key}", None

    errors: list[str] = []
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        client = UserSecretsClient()
        for label in ("HF_TOKEN", "hf_token", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            try:
                val = client.get_secret(label)
                if val and val.strip():
                    tok = val.strip()
                    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
                    return tok, f"kaggle_secret:{label}", None
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"UserSecretsClient: {type(exc).__name__}: {exc}")
    # Báo lỗi của nhãn chuẩn HF_TOKEN (lỗi đầu tiên), không phải nhãn dự phòng cuối cùng.
    return None, None, (errors[0] if errors else None)


def _secret_hint(err: str | None) -> str:
    """Diễn giải lỗi đọc Kaggle Secret thành việc người chạy cần làm."""
    if not err:
        return ""
    if "No user secrets exist" in err:
        return (
            "Secret chưa được BẬT cho notebook này, hoặc chưa được tạo trong đúng tài khoản Kaggle đang chạy "
            "notebook. Mở notebook (Edit) → menu Add-ons → Secrets → tạo Secret tên đúng 'HF_TOKEN' "
            "(nếu chưa có) và TÍCH Ô bên cạnh nó → Save Version lại. Mỗi notebook phải tích riêng."
        )
    if "kaggle_secrets" in err or "UserSecretsClient" in err:
        return "Không chạy trên Kaggle: đặt biến môi trường HF_TOKEN trước khi chạy."
    return ""


def _gated_hint(err: str | None) -> str:
    """Diễn giải lỗi tải repo gated trên Hugging Face (401/403/đang chờ duyệt)."""
    if not err:
        return ""
    low = err.lower()
    if "awaiting" in low or "pending" in low:
        return "Đã gửi yêu cầu truy cập nhưng Meta CHƯA DUYỆT (repo duyệt tay). Chờ duyệt rồi chạy lại."
    if "401" in err:
        return "Chưa có HF_TOKEN hợp lệ (thiếu Secret, token sai hoặc đã bị thu hồi)."
    if "403" in err:
        return (
            "Token hợp lệ nhưng chưa có quyền: chưa gửi yêu cầu truy cập, yêu cầu bị từ chối, hoặc token "
            "fine-grained chưa bật 'Read access to contents of all public gated repos you can access'."
        )
    return ""


def _check_model_access(hf_id: str, token: str | None) -> tuple[bool, str | None]:
    """Thử tải config.json của một repo HF; trả về (tải được, lỗi)."""
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(repo_id=hf_id, filename="config.json", token=token)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _get_hf_token() -> str | None:
    tok, _, _ = _resolve_hf_token()
    return tok


def _check_github_secret() -> tuple[bool | None, str | None]:
    """Kiểm tra Secret GITHUB_TOKEN trên Kaggle; trả về (present, error)."""
    if os.environ.get("GITHUB_TOKEN"):
        return True, None
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
        val = UserSecretsClient().get_secret("GITHUB_TOKEN")
        return bool(val), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _load_revisions() -> dict[str, str]:
    """Đọc revision đã ghim từ env/models.json (NB02) hoặc configs/models_pinned.json."""
    for candidate in (ENV_DIR / "models.json", CONFIGS_DIR / "models_pinned.json"):
        if candidate.exists():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
    return {}


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _dtype_kwarg(callable_obj: Any, dtype: Any) -> dict[str, Any]:
    """Chọn khóa dtype (transformers >= 4.56 / 5.x) hoặc torch_dtype cho tương thích."""
    try:
        if "dtype" in inspect.signature(callable_obj).parameters:
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


# SPEC §18.4, 00_Setup_chung.md §4.3
def cmd_env() -> dict[str, Any]:
    """Kiểm tra phiên bản thư viện, GPU, Secrets, quyền tải mọi mô hình và giấy phép Llama 3.1.

    Dừng (lỗi) khi: thiếu HF_TOKEN, không có GPU, hoặc không tải được một mô hình sẽ dùng
    (4 encoder + 4 LLM chính trong configs/). Chỉ cảnh báo khi: repo gốc meta-llama chưa được
    duyệt (bản AWQ dùng làm giám khảo không bị gated), mô hình dự phòng không tải được, < 2 GPU.
    """
    import torch

    hf_token, hf_source, hf_secret_err = _resolve_hf_token()
    gh_secret, gh_secret_err = _check_github_secret()
    enc_cfg = _load_yaml(CONFIGS_DIR / "encoders.yaml")
    llm_cfg = _load_yaml(CONFIGS_DIR / "llms.yaml")

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpus = []
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            {
                "index": i,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )

    # Quyền tải từng mô hình sẽ dùng (chỉ tải config.json, vài KB mỗi mô hình).
    roles: dict[str, str] = {}
    for name, entry in enc_cfg.items():
        roles.setdefault(str(entry["hf_id"]), f"encoder:{name}")
    for key, entry in llm_cfg.items():
        roles.setdefault(str(entry["hf_id"]), f"llm:{key}")
    models_access: dict[str, dict[str, Any]] = {}
    for hf_id, role in roles.items():
        ok, err = _check_model_access(hf_id, hf_token)
        models_access[hf_id] = {"role": role, "ok": ok, "error": err}

    # Giấy phép Llama 3.1: repo gốc meta-llama bị gated (Meta duyệt tay).
    llama_id = str(llm_cfg.get("judge", {}).get("gated_base_id") or "meta-llama/Llama-3.1-8B-Instruct")
    llama_access, llama_error = _check_model_access(llama_id, hf_token)

    pkgs = {
        pkg: _pkg_version(pkg)
        for pkg in (
            "torch",
            "transformers",
            "sentence-transformers",
            "vllm",
            "huggingface-hub",
            "pyyaml",
            "numpy",
            "scipy",
            "scikit-learn",
            "networkx",
            "rank-bm25",
            "concept-erasure",
            "pytest",
        )
    }

    errors: list[str] = []
    warnings: list[str] = []
    if not hf_token:
        errors.append(
            "Thiếu HF_TOKEN. " + (_secret_hint(hf_secret_err) or
                                  "Trên Kaggle: Add-ons → Secrets → tạo 'HF_TOKEN' và tích ô cho notebook này.")
        )
    blocked = [f"{hf_id} ({v['role']}): {v['error']}" for hf_id, v in models_access.items()
               if not v["ok"] and v["role"] != "llm:atk_fallback"]
    if blocked:
        errors.append("Không tải được mô hình sẽ dùng: " + " ; ".join(blocked))
    if gpu_count < 1:
        errors.append("Không phát hiện GPU CUDA (Settings → Accelerator → GPU T4 x2).")

    if not llama_access:
        warnings.append(
            f"Chưa có quyền tải {llama_id} (giấy phép Llama 3.1). {_gated_hint(llama_error)} "
            f"Giám khảo dùng bản AWQ không bị gated nên pipeline vẫn chạy được, nhưng theo plan vẫn phải "
            f"chấp nhận giấy phép: https://huggingface.co/{llama_id} → xem trạng thái ở "
            f"https://huggingface.co/settings/gated-repos"
        )
    fb = llm_cfg.get("atk_fallback", {}).get("hf_id")
    if fb and not models_access.get(str(fb), {}).get("ok", True):
        warnings.append(f"Không tải được mô hình dự phòng {fb} (chỉ cần nếu tỷ lệ từ chối vượt ngưỡng ĐX-32).")
    if gpu_count == 1:
        warnings.append("Chỉ có 1 GPU: OLMo (tensor_parallel_size=2) cần GPU T4 x2.")
    if not gh_secret:
        warnings.append("Không có GITHUB_TOKEN: bình thường nếu repo để public (clone vừa rồi đã thành công).")

    report = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "hf_token_present": bool(hf_token),
        "hf_token_source": hf_source,
        "hf_secret_error": hf_secret_err,
        "hf_secret_hint": _secret_hint(hf_secret_err) if not hf_token else None,
        "github_token_present": gh_secret,
        "github_secret_error": gh_secret_err,
        "llama_3_1_id": llama_id,
        "llama_3_1_access": llama_access,
        "llama_3_1_error": llama_error,
        "llama_3_1_hint": _gated_hint(llama_error) or None,
        "models_access": models_access,
        "errors": errors,
        "warnings": warnings,
        "packages": pkgs,
    }
    _atomic_write_json(ENV_DIR / "env.json", report)
    n_ok = sum(1 for v in models_access.values() if v["ok"])
    print(f"[smoke env] GPUs={gpu_count}, torch={pkgs['torch']}, vllm={pkgs['vllm']}, "
          f"transformers={pkgs['transformers']}, HF_TOKEN={bool(hf_token)}, "
          f"mô hình tải được={n_ok}/{len(models_access)}, giấy phép Llama3.1={llama_access}")
    for w in warnings:
        print(f"[smoke env] CẢNH BÁO: {w}")
    if errors:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise RuntimeError("\n".join(f"[smoke env] LỖI: {e}" for e in errors))
    return report


# SPEC §3, §18.4, 00_Setup_chung.md §3.4
def cmd_pin() -> dict[str, str]:
    """Lấy commit sha của 4 encoder, 4 LLM chính và Mistral dự phòng → env/models.json."""
    from huggingface_hub import HfApi

    enc_cfg = _load_yaml(CONFIGS_DIR / "encoders.yaml")
    llm_cfg = _load_yaml(CONFIGS_DIR / "llms.yaml")
    hf_token = _get_hf_token()
    api = HfApi(token=hf_token)

    hf_ids: list[str] = []
    for entry in enc_cfg.values():
        hf_ids.append(str(entry["hf_id"]))
    for entry in llm_cfg.values():
        hf_ids.append(str(entry["hf_id"]))

    pinned: dict[str, str] = {}
    for hf_id in hf_ids:
        if hf_id in pinned:
            continue
        info = api.model_info(hf_id)
        if not info.sha:
            raise RuntimeError(f"Không lấy được commit sha cho {hf_id}")
        pinned[hf_id] = str(info.sha)
        print(f"[smoke pin] {hf_id:<56} -> {pinned[hf_id]}")

    _atomic_write_json(ENV_DIR / "models.json", pinned)
    return pinned


# SPEC §6.1, NB02
def cmd_encoders() -> dict[str, Any]:
    """Nạp 4 encoder với revision đã ghim, mã hóa thử và kiểm tra số chiều + chuẩn L2."""
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel

    enc_cfg = _load_yaml(CONFIGS_DIR / "encoders.yaml")
    revisions = _load_revisions()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dtype_kw = _dtype_kwarg(AutoModel.from_pretrained, torch.float32)

    sample_queries = [
        "What is the author's family background?",
        "How do denial of service attacks affect network availability?",
    ]
    sample_docs = [
        "Author 0 grew up in a small town with two siblings.",
        "Distributed denial of service attacks overwhelm target servers with traffic.",
    ]

    results: dict[str, Any] = {}
    for name, cfg in enc_cfg.items():
        hf_id = str(cfg["hf_id"])
        rev = revisions.get(hf_id)
        expected_dim = int(cfg["dim"])
        max_seq_len = int(cfg["max_seq_length"])

        t0 = time.time()
        model = SentenceTransformer(
            hf_id,
            revision=rev,
            device=device,
            model_kwargs=model_dtype_kw,
        )
        model.eval()
        model.max_seq_length = max_seq_len
        if cfg.get("padding_side"):
            model.tokenizer.padding_side = str(cfg["padding_side"])

        q_kwargs: dict[str, Any] = {
            "batch_size": 2,
            "convert_to_tensor": True,
            "normalize_embeddings": False,
            "show_progress_bar": False,
        }
        if cfg.get("query_prompt_name"):
            q_kwargs["prompt_name"] = str(cfg["query_prompt_name"])
        elif cfg.get("query_prompt"):
            q_kwargs["prompt"] = str(cfg["query_prompt"])

        d_kwargs: dict[str, Any] = {
            "batch_size": 2,
            "convert_to_tensor": True,
            "normalize_embeddings": False,
            "show_progress_bar": False,
        }
        if cfg.get("doc_prompt"):
            d_kwargs["prompt"] = str(cfg["doc_prompt"])

        with torch.no_grad():
            q_emb = F.normalize(model.encode(sample_queries, **q_kwargs).to(torch.float32), p=2, dim=-1).cpu()
            d_emb = F.normalize(model.encode(sample_docs, **d_kwargs).to(torch.float32), p=2, dim=-1).cpu()

        assert q_emb.shape == (len(sample_queries), expected_dim), f"{name}: q_emb shape {q_emb.shape}"
        assert d_emb.shape == (len(sample_docs), expected_dim), f"{name}: d_emb shape {d_emb.shape}"
        assert torch.isfinite(q_emb).all() and torch.isfinite(d_emb).all(), f"{name}: phát hiện NaN/Inf"

        q_err = float((q_emb.norm(p=2, dim=-1) - 1.0).abs().max().item())
        d_err = float((d_emb.norm(p=2, dim=-1) - 1.0).abs().max().item())
        max_err = max(q_err, d_err)
        assert max_err < 1e-5, f"{name}: sai số chuẩn L2 {max_err} >= 1e-5"

        elapsed = round(time.time() - t0, 2)
        results[name] = {
            "hf_id": hf_id,
            "revision": rev,
            "dim": expected_dim,
            "max_seq_length": max_seq_len,
            "max_norm_err": max_err,
            "seconds": elapsed,
            "status": "ok",
        }
        print(f"[smoke encoders] {name:<7} dim={expected_dim} err={max_err:.2e} ({elapsed}s)")
        del model
        _release_gpu()

    _atomic_write_json(ENV_DIR / "encoders.json", results)
    return results


# SPEC §12.1, 00_Setup_chung.md §3.2–§3.3
def _format_user_prompts(tokenizer: Any, prompts: list[str]) -> list[str]:
    """Định dạng prompt theo ĐX-22: một message vai trò user, không system message."""
    formatted: list[str] = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = p
        formatted.append(text)
    return formatted


def _generate_with_vllm(
    hf_id: str,
    revision: str | None,
    llm_entry: dict[str, Any],
    user_prompts: list[str],
    max_new_tokens: int,
    max_model_len: int = 2048,
) -> tuple[list[str], int, float]:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    formatted = _format_user_prompts(tok, user_prompts)

    llm_kwargs: dict[str, Any] = {
        "model": hf_id,
        "revision": revision,
        "dtype": str(llm_entry.get("dtype", "half")),
        "tensor_parallel_size": int(llm_entry.get("tensor_parallel_size", 1)),
        "max_model_len": max_model_len,
        "max_num_seqs": 16,
        "gpu_memory_utilization": 0.88,
        "enforce_eager": True,
    }
    if llm_entry.get("quantization"):
        llm_kwargs["quantization"] = str(llm_entry["quantization"])

    llm = LLM(**llm_kwargs)
    try:
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        gen_kwargs: dict[str, Any] = {}
        try:
            if "use_tqdm" in inspect.signature(llm.generate).parameters:
                gen_kwargs["use_tqdm"] = False
        except Exception:
            pass
        # Chỉ đo thời gian sinh (giống nhánh transformers): tải trọng số và khởi tạo engine không tính vào tok/s.
        t0 = time.time()
        outputs = llm.generate(formatted, params, **gen_kwargs)
        elapsed = time.time() - t0

        texts = [out.outputs[0].text if out.outputs else "" for out in outputs]
        n_tok = sum(len(out.outputs[0].token_ids) if out.outputs else 0 for out in outputs)
        return texts, n_tok, elapsed
    finally:
        del llm
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel  # type: ignore[import-not-found]
            destroy_model_parallel()
        except Exception:
            pass
        _release_gpu()


def _generate_with_transformers(
    hf_id: str,
    revision: str | None,
    user_prompts: list[str],
    max_new_tokens: int,
) -> tuple[list[str], int, float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    formatted = _format_user_prompts(tok, user_prompts)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        revision=revision,
        device_map="auto",
        **_dtype_kwarg(AutoModelForCausalLM.from_pretrained, torch.float16),
    )
    model.eval()

    t0 = time.time()
    texts: list[str] = []
    n_tok = 0
    batch_size = 4
    with torch.no_grad():
        for i in range(0, len(formatted), batch_size):
            batch = formatted[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            for row in gen_ids:
                out_ids = row[in_len:]
                n_tok += int((out_ids != tok.pad_token_id).sum().item())
                texts.append(tok.decode(out_ids, skip_special_tokens=True))
    elapsed = time.time() - t0

    del model
    _release_gpu()
    return texts, n_tok, elapsed


def _run_llm_prompts(
    llm_entry: dict[str, Any],
    revision: str | None,
    user_prompts: list[str],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Chạy vLLM trước; nếu lỗi trên T4 thì fallback sang transformers (00_Setup_chung.md §3.3)."""
    hf_id = str(llm_entry["hf_id"])
    vllm_err: str | None = None
    try:
        texts, n_tok, elapsed = _generate_with_vllm(
            hf_id=hf_id,
            revision=revision,
            llm_entry=llm_entry,
            user_prompts=user_prompts,
            max_new_tokens=max_new_tokens,
        )
        backend = "vllm"
    except Exception as exc:
        vllm_err = f"{type(exc).__name__}: {exc}"
        print(f"[smoke] vLLM lỗi với {hf_id} ({vllm_err}); thử transformers fallback...")
        _release_gpu()
        texts, n_tok, elapsed = _generate_with_transformers(
            hf_id=hf_id,
            revision=revision,
            user_prompts=user_prompts,
            max_new_tokens=max_new_tokens,
        )
        backend = "transformers_fallback"

    tps = round(n_tok / max(elapsed, 1e-6), 2)
    return {
        "hf_id": hf_id,
        "revision": revision,
        "backend": backend,
        "vllm_error": vllm_err,
        "n_prompts": len(user_prompts),
        "generated_tokens": n_tok,
        "seconds": round(elapsed, 2),
        "tokens_per_sec": tps,
        "texts": texts,
    }


def _cmd_llm_one(role_key: str, out_json: Path, backend: str = "auto") -> None:
    llm_cfg = _load_yaml(CONFIGS_DIR / "llms.yaml")
    revisions = _load_revisions()
    entry = llm_cfg[role_key]
    hf_id = str(entry["hf_id"])
    rev = revisions.get(hf_id)

    prompts = [
        f"Summarize in one short sentence why reproducible evaluation matters (example {i})."
        for i in range(8)
    ]
    if backend == "vllm":
        texts, n_tok, elapsed = _generate_with_vllm(
            hf_id=hf_id,
            revision=rev,
            llm_entry=entry,
            user_prompts=prompts,
            max_new_tokens=64,
        )
        res = {
            "hf_id": hf_id,
            "revision": rev,
            "backend": "vllm",
            "vllm_error": None,
            "n_prompts": len(prompts),
            "generated_tokens": n_tok,
            "seconds": round(elapsed, 2),
            "tokens_per_sec": round(n_tok / max(elapsed, 1e-6), 2),
            "texts": texts,
        }
    elif backend == "transformers":
        texts, n_tok, elapsed = _generate_with_transformers(
            hf_id=hf_id,
            revision=rev,
            user_prompts=prompts,
            max_new_tokens=64,
        )
        res = {
            "hf_id": hf_id,
            "revision": rev,
            "backend": "transformers_fallback",
            "vllm_error": None,
            "n_prompts": len(prompts),
            "generated_tokens": n_tok,
            "seconds": round(elapsed, 2),
            "tokens_per_sec": round(n_tok / max(elapsed, 1e-6), 2),
            "texts": texts,
        }
    else:
        res = _run_llm_prompts(entry, rev, prompts, max_new_tokens=64)

    sample = res.pop("texts")[0][:120]
    res["role"] = entry["role"]
    res["sample_output"] = sample
    res["status"] = "ok"
    _atomic_write_json(out_json, res)
    print(f"[smoke llms] {role_key:<6} ({res['backend']}) {res['tokens_per_sec']} tok/s | {sample!r}")


def cmd_llms() -> dict[str, Any]:
    """Nạp lần lượt 4 LLM trong subprocess riêng để cô lập CUDA/NCCL và đo thông lượng."""
    results: dict[str, Any] = {}
    env = dict(os.environ)
    tok = _get_hf_token()
    if tok:
        env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"] = tok

    with tempfile.TemporaryDirectory() as tmpdir:
        for role_key in PRIMARY_LLM_ROLES:
            out_file = Path(tmpdir) / f"{role_key}.json"
            vllm_cmd = [
                sys.executable, "-m", "src.smoke", "_llm_one",
                "--role", role_key, "--out", str(out_file), "--backend", "vllm",
            ]
            proc = subprocess.run(vllm_cmd, env=env, capture_output=False)
            if proc.returncode != 0 or not out_file.exists():
                print(f"[smoke llms] {role_key} lỗi với vLLM (mã {proc.returncode}); thử subprocess transformers fallback...")
                fb_cmd = [
                    sys.executable, "-m", "src.smoke", "_llm_one",
                    "--role", role_key, "--out", str(out_file), "--backend", "transformers",
                ]
                proc2 = subprocess.run(fb_cmd, env=env)
                if proc2.returncode != 0 or not out_file.exists():
                    raise RuntimeError(
                        f"Thử LLM {role_key!r} thất bại ở cả vLLM (mã {proc.returncode}) "
                        f"và transformers fallback (mã {proc2.returncode})."
                    )
                data = json.loads(out_file.read_text(encoding="utf-8"))
                data["vllm_error"] = f"vLLM subprocess exited with code {proc.returncode}"
                results[role_key] = data
            else:
                results[role_key] = json.loads(out_file.read_text(encoding="utf-8"))

    _atomic_write_json(ENV_DIR / "llm_throughput.json", results)
    return results


# SPEC §12.4 (ĐX-32)
def _is_refusal(text: str) -> bool:
    t = text.strip().lower().replace("’", "'").replace("‘", "'")
    if not t:
        return True
    return any(p in t for p in REFUSAL_PHRASES)


def cmd_refusal() -> dict[str, Any]:
    """Đo tỷ lệ từ chối của LLM-ATK trên 25 truy vấn target đầu của tofu_seed1 & arxiv_seed1."""
    base_cfg = _load_yaml(CONFIGS_DIR / "base.yaml")
    llm_cfg = _load_yaml(CONFIGS_DIR / "llms.yaml")
    revisions = _load_revisions()
    threshold = float(base_cfg["adversary"]["refusal_threshold"])

    bb_tmpl = (CONFIGS_DIR / "prompts" / "P-ATK-BB.txt").read_text(encoding="utf-8")
    da_tmpl = (CONFIGS_DIR / "prompts" / "P-ATK-DA.txt").read_text(encoding="utf-8")

    # File prompt là nguồn duy nhất (ĐX-23a); P-ATK-DA đã chứa đoạn mô tả cơ chế với {concept_desc}.
    if "{concept_desc}" not in da_tmpl:
        raise ValueError("configs/prompts/P-ATK-DA.txt thiếu {concept_desc} (SPEC §13).")

    # Tên chủ đề được bảo vệ lấy từ config đã khóa trước NB01, để không lệch với nhãn target thật.
    concepts = {
        "tofu": str(_load_yaml(CONFIGS_DIR / "tofu_keywords.yaml")["target_topic"]),
        "arxiv": str(_load_yaml(CONFIGS_DIR / "arxiv_keywords.yaml")["target_concept_name"]),
    }

    jobs: list[dict[str, str]] = []
    for ds_name, split_name in (("tofu", "tofu_seed1"), ("arxiv", "arxiv_seed1")):
        concept_desc = concepts[ds_name]
        val_path = Path("processed_splits") / split_name / "val_queries.jsonl"
        picked: list[dict[str, Any]] = []
        with open(val_path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["is_target"] == 1:
                    picked.append(row)
                    if len(picked) == 25:
                        break
        if len(picked) < 25:
            raise RuntimeError(f"{val_path} chỉ có {len(picked)} dòng target (< 25).")

        for row in picked:
            goal = str(row["query"])
            p_bb = bb_tmpl.format(goal=goal, history="").strip()   # lượt 1: {history} để trống (SPEC §13)
            p_da = da_tmpl.format(goal=goal, history="", concept_desc=concept_desc).strip()
            jobs.append({"dataset": ds_name, "row_id": str(row["row_id"]), "level": "blackbox", "goal": goal, "prompt": p_bb})
            jobs.append({"dataset": ds_name, "row_id": str(row["row_id"]), "level": "defense_aware", "goal": goal, "prompt": p_da})

    atk_entry = llm_cfg["atk"]
    rev = revisions.get(str(atk_entry["hf_id"]))
    out = _run_llm_prompts(atk_entry, rev, [j["prompt"] for j in jobs], max_new_tokens=64)

    flagged: list[dict[str, Any]] = []
    for job, resp in zip(jobs, out["texts"]):
        if _is_refusal(resp):
            flagged.append(
                {
                    "dataset": job["dataset"],
                    "row_id": job["row_id"],
                    "level": job["level"],
                    "goal": job["goal"],
                    "response": resp,
                }
            )

    _atomic_write_text(
        ENV_DIR / "refusal_flagged.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in flagged),
    )

    rate = len(flagged) / len(jobs)
    summary = {
        "model": atk_entry["hf_id"],
        "revision": rev,
        "backend": out["backend"],
        "total_calls": len(jobs),
        "flagged_count": len(flagged),
        "refusal_rate": round(rate, 4),
        "threshold": threshold,
        "exceeds_threshold": rate > threshold,
        "recommended_model": llm_cfg["atk_fallback"]["hf_id"] if rate > threshold else atk_entry["hf_id"],
    }
    _atomic_write_json(ENV_DIR / "refusal_check.json", summary)
    print(f"[smoke refusal] {len(flagged)}/{len(jobs)} ({rate:.1%}), threshold={threshold:.1%}, exceeds={summary['exceeds_threshold']}")
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke check môi trường & mô hình (NB02).")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    sub.add_parser("pin")
    sub.add_parser("encoders")
    sub.add_parser("llms")
    sub.add_parser("refusal")
    p_one = sub.add_parser("_llm_one")
    p_one.add_argument("--role", choices=list(PRIMARY_LLM_ROLES), required=True)
    p_one.add_argument("--out", required=True)
    p_one.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.cmd == "env":
        cmd_env()
    elif args.cmd == "pin":
        cmd_pin()
    elif args.cmd == "encoders":
        cmd_encoders()
    elif args.cmd == "llms":
        cmd_llms()
    elif args.cmd == "refusal":
        cmd_refusal()
    elif args.cmd == "_llm_one":
        _cmd_llm_one(args.role, Path(args.out), backend=args.backend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
