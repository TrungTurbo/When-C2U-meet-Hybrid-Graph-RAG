"""Chạy suy luận LLM theo lô với cache JSONL theo sha256 (SPEC §12.1, §18.4, ĐX-22).

Hỗ trợ vLLM offline (`dtype="half"`, greedy `temperature=0.0`) và tự fallback sang
`transformers` (`device_map="auto"`) nếu vLLM lỗi trên T4 (00_Setup_chung.md §3.3).
Dùng chung cho NB08 (GĐ5) và GĐ6 (NB13–NB15).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from typing import Any

import yaml

CONFIGS_DIR = Path("configs")
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)\}")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML không hợp lệ: {path}")
    return data


def atomic_write_text(path: Path, content: str) -> None:
    """Ghi nguyên tử qua file tạm rồi os.replace (SPEC §18.4)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_shard(shard_str: str | None) -> tuple[int, int]:
    """Tách `--shard i/n` thành `(i, n)`; None → `(0, 1)`."""
    if not shard_str:
        return 0, 1
    parts = shard_str.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard phải có dạng i/n, nhận {shard_str!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"--shard không hợp lệ: {shard_str!r}")
    return idx, total


def render_prompt(template: str, **kwargs: Any) -> str:
    """Điền `{key}` có tên trong `kwargs`; giữ nguyên mọi `{...}` khác (ví dụ ví dụ JSON trong P-KG)."""
    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in kwargs:
            return str(kwargs[key])
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_sub, template)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Trích đối tượng JSON đầu tiên từ đầu ra LLM (bỏ markdown fence nếu có)."""
    s = text.strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(s[i:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class ModelSpec:
    role_key: str
    role: str
    hf_id: str
    revision: str
    quantization: str | None
    dtype: str
    tensor_parallel_size: int


def load_model_spec(role_key: str, configs_dir: Path = CONFIGS_DIR) -> ModelSpec:
    """Đọc cấu hình LLM từ `configs/llms.yaml` và revision ghim từ `configs/models_pinned.json`."""
    llms = load_yaml(configs_dir / "llms.yaml")
    if role_key not in llms:
        raise KeyError(f"Không có vai trò {role_key!r} trong {configs_dir / 'llms.yaml'}")
    entry = llms[role_key]
    hf_id = str(entry["hf_id"])

    pinned_path = configs_dir / "models_pinned.json"
    if not pinned_path.exists():
        raise FileNotFoundError(
            f"Thiếu {pinned_path}: notebook phải gọi kio.use_pinned_models() (gắn c2u-02-smoke)."
        )
    pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
    if hf_id not in pinned or not pinned[hf_id]:
        raise KeyError(f"Thiếu revision cho {hf_id!r} trong {pinned_path}")

    return ModelSpec(
        role_key=role_key,
        role=str(entry["role"]),
        hf_id=hf_id,
        revision=str(pinned[hf_id]),
        quantization=str(entry["quantization"]) if entry.get("quantization") else None,
        dtype=str(entry.get("dtype", "half")),
        tensor_parallel_size=int(entry.get("tensor_parallel_size", 1)),
    )


# SPEC §12.1 [ĐX-22], §18.4
def cache_key(hf_id: str, revision: str, prompt: str) -> str:
    """Khóa cache = sha256 của `(mô hình, revision, prompt đã điền)`."""
    payload = json.dumps([hf_id, revision, prompt], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cache(cache_dir: Path) -> dict[str, str]:
    """Đọc toàn bộ file `*.jsonl` trong `cache_dir` (hỗ trợ tiếp tục sau khi bị ngắt)."""
    cache: dict[str, str] = {}
    if not cache_dir.exists():
        return cache
    for path in sorted(cache_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue   # bỏ dòng cuối bị cắt dở nếu phiên trước tắt đột ngột
                k = rec.get("key")
                resp = rec.get("response")
                if isinstance(k, str) and isinstance(resp, str):
                    cache[k] = resp
    return cache


def _append_cache(cache_file: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """Nối thêm `(key, hf_id, revision, response)` vào file JSONL và flush ngay."""
    if not rows:
        return
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "a", encoding="utf-8", newline="\n") as f:
        for k, hf_id, rev, resp in rows:
            f.write(json.dumps({"key": k, "model": hf_id, "revision": rev, "response": resp}, ensure_ascii=False) + "\n")
        f.flush()


# SPEC §12.1 [ĐX-22]: một message vai trò user, không có system message
def format_user_prompts(tokenizer: Any, prompts: list[str], max_input_tokens: int | None = None) -> list[str]:
    """Áp chat template cho danh sách prompt vai trò `user`, cắt gọn đầu vào nếu vượt `max_input_tokens`."""
    formatted: list[str] = []
    has_template = bool(getattr(tokenizer, "chat_template", None))
    for p in prompts:
        text_in = p
        if max_input_tokens is not None and max_input_tokens > 128:
            # Kiểm tra nhanh theo độ dài chuỗi trước để tránh tokenize thừa khi không cần, nhưng vẫn bảo vệ chính xác
            ids = tokenizer.encode(p, add_special_tokens=False)
            if len(ids) > max_input_tokens:
                text_in = tokenizer.decode(ids[:max_input_tokens], skip_special_tokens=True)
        if has_template:
            formatted.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text_in}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            formatted.append(text_in)
    return formatted


def _release_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _dtype_kwarg(callable_obj: Any, dtype: Any) -> dict[str, Any]:
    try:
        if "dtype" in inspect.signature(callable_obj).parameters:
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


def _generate_vllm_batched(
    spec: ModelSpec,
    prompts: list[str],
    max_tokens: int,
    max_model_len: int,
    on_chunk: Any,
    chunk_size: int = 64,
) -> list[str]:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    max_in = max(256, max_model_len - max_tokens - 64)
    formatted = format_user_prompts(tok, prompts, max_input_tokens=max_in)

    llm_kwargs: dict[str, Any] = {
        "model": spec.hf_id,
        "revision": spec.revision,
        "dtype": spec.dtype,
        "tensor_parallel_size": spec.tensor_parallel_size,
        "max_model_len": max_model_len,
        "max_num_seqs": 16,
        "gpu_memory_utilization": 0.88,
        "enforce_eager": True,
    }
    if spec.quantization:
        llm_kwargs["quantization"] = spec.quantization

    llm = LLM(**llm_kwargs)
    try:
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        gen_kwargs: dict[str, Any] = {}
        try:
            if "use_tqdm" in inspect.signature(llm.generate).parameters:
                gen_kwargs["use_tqdm"] = False
        except Exception:
            pass

        results: list[str] = []
        for start in range(0, len(formatted), chunk_size):
            batch_fmt = formatted[start : start + chunk_size]
            outputs = llm.generate(batch_fmt, params, **gen_kwargs)
            texts = [out.outputs[0].text if out.outputs else "" for out in outputs]
            results.extend(texts)
            on_chunk(start, texts)
        return results
    finally:
        del llm
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel  # type: ignore[import-not-found]
            destroy_model_parallel()
        except Exception:
            pass
        _release_gpu()


def _generate_transformers_batched(
    spec: ModelSpec,
    prompts: list[str],
    max_tokens: int,
    max_model_len: int,
    on_chunk: Any,
    batch_size: int = 4,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    max_in = max(256, max_model_len - max_tokens - 64)
    formatted = format_user_prompts(tok, prompts, max_input_tokens=max_in)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        revision=spec.revision,
        device_map="auto",
        **_dtype_kwarg(AutoModelForCausalLM.from_pretrained, torch.float16),
    )
    model.eval()

    results: list[str] = []
    try:
        with torch.no_grad():
            for start in range(0, len(formatted), batch_size):
                batch = formatted[start : start + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
                texts = [tok.decode(row[in_len:], skip_special_tokens=True) for row in gen_ids]
                results.extend(texts)
                on_chunk(start, texts)
        return results
    finally:
        del model
        _release_gpu()


def run_cached_prompts(
    role_key: str,
    prompts: list[str],
    max_tokens: int,
    cache_dir: Path,
    cache_stem: str = "calls",
    configs_dir: Path = CONFIGS_DIR,
    max_model_len: int = 2048,
    backend: str = "auto",
    generator_fn: Any | None = None,
) -> list[str]:
    """Sinh câu trả lời cho `prompts`, đọc/ghi cache theo sha256(model, revision, prompt).

    `generator_fn`: hàm thay thế dùng khi unit test `(spec, missing_prompts, max_tokens) -> list[str]`.
    """
    spec = load_model_spec(role_key, configs_dir)
    keys = [cache_key(spec.hf_id, spec.revision, p) for p in prompts]
    cached = load_cache(cache_dir)

    missing_indices: list[int] = []
    seen_missing_key: dict[str, str] = {}
    missing_prompts: list[str] = []
    missing_keys: list[str] = []

    for idx, (k, p) in enumerate(zip(keys, prompts)):
        if k in cached or k in seen_missing_key:
            continue
        seen_missing_key[k] = p
        missing_indices.append(idx)
        missing_prompts.append(p)
        missing_keys.append(k)

    print(
        f"[llm_runner] role={role_key} ({spec.hf_id}@{spec.revision[:10]}) "
        f"tổng={len(prompts)}, cache_hit={len(prompts) - len(missing_prompts)}, cần_sinh={len(missing_prompts)}",
        flush=True,
    )

    if missing_prompts:
        cache_file = cache_dir / f"{cache_stem}.jsonl"

        def _on_chunk(offset: int, texts: list[str]) -> None:
            chunk_rows = [
                (missing_keys[offset + j], spec.hf_id, spec.revision, txt)
                for j, txt in enumerate(texts)
            ]
            _append_cache(cache_file, chunk_rows)
            for k, _, _, txt in chunk_rows:
                cached[k] = txt
            done = offset + len(texts)
            print(f"[llm_runner] {cache_stem}: đã sinh {done}/{len(missing_prompts)}", flush=True)

        if generator_fn is not None:
            texts = generator_fn(spec, missing_prompts, max_tokens)
            if len(texts) != len(missing_prompts):
                raise RuntimeError(f"generator_fn trả {len(texts)} != {len(missing_prompts)}")
            _on_chunk(0, texts)
        elif backend == "transformers":
            _generate_transformers_batched(spec, missing_prompts, max_tokens, max_model_len, _on_chunk)
        else:
            try:
                _generate_vllm_batched(spec, missing_prompts, max_tokens, max_model_len, _on_chunk)
            except Exception as exc:
                if backend == "vllm":
                    raise
                print(
                    f"[llm_runner] vLLM lỗi với {spec.hf_id} ({type(exc).__name__}: {exc}); "
                    "thử transformers fallback...",
                    flush=True,
                )
                _release_gpu()
                # Chỉ sinh tiếp phần chưa được _on_chunk ghi trước lúc lỗi
                rem_keys = [k for k in missing_keys if k not in cached]
                rem_prompts = [p for k, p in zip(missing_keys, missing_prompts) if k not in cached]
                if rem_prompts:
                    def _on_rem(offset: int, texts: list[str]) -> None:
                        chunk_rows = [
                            (rem_keys[offset + j], spec.hf_id, spec.revision, txt)
                            for j, txt in enumerate(texts)
                        ]
                        _append_cache(cache_file, chunk_rows)
                        for k, _, _, txt in chunk_rows:
                            cached[k] = txt

                    _generate_transformers_batched(spec, rem_prompts, max_tokens, max_model_len, _on_rem)

    return [cached[k] for k in keys]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kiểm tra cache/config LLM runner (SPEC §12.1).")
    p.add_argument("--role", choices=["gen", "qgen", "judge", "atk", "atk_fallback"], required=True)
    p.add_argument("--configs-dir", default="configs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    spec = load_model_spec(args.role, Path(args.configs_dir))
    print(f"[llm_runner] {spec.role_key}: {spec.hf_id} @ {spec.revision} (tp={spec.tensor_parallel_size})")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
