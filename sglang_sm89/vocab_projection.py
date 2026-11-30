"""Clean-room Ada Lovelace (sm_89) sparse vocab projection via LogitsProcessor._get_logits."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Optional, Tuple

import numpy as np
import torch

from .coupled_grammar import (
    _STEP_TLS,
    complete_cached_verify_bitmask,
    record_bitmask_h2d_event,
)

logger = logging.getLogger(__name__)

_EXT_LOAD_ATTEMPTED = False
_EXT_LOADED = False


class _VerifyTicketTLS(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.pending: Optional[dict[str, Any]] = None
        self.capturing_dflash_lp: Any = None
        self.active_dflash_lp: Any = None


_VERIFY_TLS = _VerifyTicketTLS()


def ensure_extension_loaded() -> bool:
    """Import compiled sglang_sm89._C extension once and verify torch.ops bindings."""
    global _EXT_LOAD_ATTEMPTED, _EXT_LOADED
    if _EXT_LOADED:
        return True
    if _EXT_LOAD_ATTEMPTED:
        return _EXT_LOADED
    _EXT_LOAD_ATTEMPTED = True
    try:
        import sglang_sm89._C  # noqa: F401

        op_ns = getattr(torch.ops, "sglang_sm89", None)
        _EXT_LOADED = (
            op_ns is not None
            and hasattr(op_ns, "sparse_vocab_proj_bf16")
            and hasattr(op_ns, "sparse_vocab_proj_fp8")
            and hasattr(op_ns, "select_sparse_vocab_proj")
        )
    except Exception:
        _EXT_LOADED = False
    return _EXT_LOADED


def _select_sparse_numpy(
    vocab_mask_cpu: torch.Tensor,
    vocab_size: int,
    k_chunk: int = 8,
    max_eff_row_ratio: float = 0.55,
) -> bool:
    """NumPy fallback matching C++ 64-row uint64 tile roofline cost model."""
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if k_chunk <= 0:
        raise ValueError("k_chunk must be positive")

    mask_c = vocab_mask_cpu.contiguous()
    m_rows = 1 if mask_c.dim() == 1 else int(mask_c.shape[0])
    if m_rows == 0:
        return True
    mask_2d = mask_c.view(1, -1) if mask_c.dim() == 1 else mask_c
    mask_words = int(mask_2d.shape[1])
    n_words = (vocab_size + 31) // 32
    if mask_words < n_words:
        raise ValueError(f"vocab_mask_cpu words ({mask_words}) < ceil(vocab_size/32) ({n_words})")

    n_tiles = (vocab_size + 63) // 64
    even_words = n_tiles * 2
    u32_in = mask_2d.numpy().view(np.uint32)
    if mask_words < even_words:
        padded = np.zeros((m_rows, even_words), dtype=np.uint32)
        padded[:, :mask_words] = u32_in
    else:
        padded = np.ascontiguousarray(u32_in[:, :even_words])
    tiles_u64 = padded.view(np.uint64)

    rem = vocab_size & 63
    if rem != 0:
        if mask_words >= even_words:
            tiles_u64 = tiles_u64.copy()
        tiles_u64[:, -1] &= np.uint64((1 << rem) - 1)

    tile_union = np.bitwise_or.reduce(tiles_u64, axis=0)
    active_m = np.count_nonzero(tiles_u64, axis=0)
    nz_tiles = np.flatnonzero(active_m)
    if nz_tiles.size == 0:
        return True

    budget = float(vocab_size) * float(max_eff_row_ratio)
    eff_rows = 0
    for tile_idx in nz_tiles.tolist():
        pop_u = int(tile_union[tile_idx]).bit_count()
        passes = int(math.ceil(int(active_m[tile_idx]) / k_chunk))
        eff_rows += pop_u * passes
        if float(eff_rows) > budget:
            return False
    return True


def select_sparse_vocab_proj(
    vocab_mask_cpu: torch.Tensor,
    vocab_size: int,
    k_chunk: int = 8,
    max_eff_row_ratio: float = 0.55,
    *,
    force_numpy: bool = False,
) -> bool:
    """Return True when sparse kTileV=64 vocab projection beats dense GEMM under roofline cost."""
    if not force_numpy and ensure_extension_loaded():
        return bool(
            torch.ops.sglang_sm89.select_sparse_vocab_proj(
                vocab_mask_cpu,
                int(vocab_size),
                int(k_chunk),
                float(max_eff_row_ratio),
            )
        )
    return _select_sparse_numpy(
        vocab_mask_cpu,
        int(vocab_size),
        k_chunk=int(k_chunk),
        max_eff_row_ratio=float(max_eff_row_ratio),
    )


def has_dense_fp32_op() -> bool:
    """Return True when the compiled native cublasGemmEx BF16->FP32 op is available."""
    if not ensure_extension_loaded():
        return False
    op_ns = getattr(torch.ops, "sglang_sm89", None)
    return op_ns is not None and hasattr(op_ns, "dense_vocab_proj_bf16_to_fp32")


def _prepare_sparse_out(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not ensure_extension_loaded():
        raise RuntimeError("sglang_sm89._C CUDA extension must be built for sparse_vocab_proj")
    if out is not None:
        return out
    return torch.empty((hidden.shape[0], weight.shape[0]), dtype=dtype, device=hidden.device)


def sparse_vocab_bf16_lm_head(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    vocab_mask: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute BF16 hidden @ weight.T for active bitmask rows only (inactive -> -inf).

    Supports both BF16 and direct BF16-rounded FP32 ``out`` tensors with zero scratch copy.
    """
    target = _prepare_sparse_out(hidden, weight, out, dtype=out_dtype)
    torch.ops.sglang_sm89.sparse_vocab_proj_bf16(
        hidden.contiguous(), weight.contiguous(), vocab_mask.contiguous(), target
    )
    return target


def sparse_vocab_fp8_lm_head(
    hidden: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, vocab_mask: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute row-scaled E4M3 FP8 hidden @ weight.T for active bitmask rows only (inactive -> -inf)."""
    target = _prepare_sparse_out(hidden, weight, out, dtype=out_dtype)
    torch.ops.sglang_sm89.sparse_vocab_proj_fp8(
        hidden.contiguous(), weight.contiguous(), weight_scale.contiguous(), vocab_mask.contiguous(), target
    )
    return target


_CAST_FP32_FN: Any = False


def _get_cast_to_fp32_logits_fn():
    global _CAST_FP32_FN
    if _CAST_FP32_FN is not False:
        return _CAST_FP32_FN
    try:
        from sglang.srt.layers.logits_processor import cast_to_float32_logits

        _CAST_FP32_FN = cast_to_float32_logits
    except Exception:
        _CAST_FP32_FN = None
    return _CAST_FP32_FN


def dense_vocab_bf16_to_fp32_lm_head(
    hidden: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, *, lp: Any = None
) -> torch.Tensor:
    """Write BF16 hidden @ weight.T into FP32 out with zero per-step allocation.

    At M < 48 (c=1..4) direct cublasGemmEx wins; at M >= 48 (c=8, M=64) cuBLASLt BF16 GEMM
    into a pre-allocated arena + SGLang's fused BF16->FP32 cast is 61us faster on sm_89.
    """
    m_rows = int(hidden.shape[0])
    n_vocab = int(weight.shape[0])
    if (
        hidden.is_cuda
        and out.dtype == torch.float32
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        if m_rows >= 48 and lp is not None:
            bf16_slot = _borrow_arena_slice(
                lp, "_sm89_dense_bf16_arena", m_rows, n_vocab, hidden.device, dtype=torch.bfloat16
            )
            torch.mm(hidden, weight.T, out=bf16_slot)
            cast_fn = _get_cast_to_fp32_logits_fn()
            if cast_fn is not None:
                cast_fn(bf16_slot, out)
            else:
                out.copy_(bf16_slot)
            return out
        if has_dense_fp32_op():
            torch.ops.sglang_sm89.dense_vocab_proj_bf16_to_fp32(
                hidden.contiguous(), weight.contiguous(), out
            )
            return out
    if out.dtype == hidden.dtype:
        torch.mm(hidden, weight.T, out=out)
    else:
        out.copy_(torch.mm(hidden, weight.T))
    return out


def _quantize_fp8_lm_head(
    weight: torch.Tensor, *, chunk_rows: int = 8192
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    w_fp8 = torch.empty((n, k), device=device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((n,), device=device, dtype=torch.float32)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        blk = weight[start:end].float()
        sc = (blk.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        q = (blk / sc.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8[start:end].copy_(q)
        scales[start:end].copy_(sc)

    return w_fp8.contiguous(), scales.contiguous(), w_fp8.T, scales.view(n, 1).contiguous()


def _is_cuda_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _borrow_arena_slice(
    lp_self: Any,
    attr: str,
    rows: int,
    cols: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.bfloat16,
    forbid_resize: bool = False,
) -> torch.Tensor:
    arena = getattr(lp_self, attr, None)
    if (
        arena is None
        or arena.shape[0] < rows
        or arena.shape[1] != cols
        or arena.device != device
        or arena.dtype != dtype
    ):
        if forbid_resize or _is_cuda_capturing(device):
            raise RuntimeError(f"Missing pre-allocated scratch arena {attr} during CUDA graph capture")
        arena = torch.empty((max(rows, 64), cols), dtype=dtype, device=device)
        setattr(lp_self, attr, arena)
    return arena[:rows]


def _get_fp8_verify_bundle(lp_self: Any, weight: torch.Tensor):
    cached = getattr(lp_self, "_sm89_fp8_verify_bundle", None)
    if cached is not None:
        return cached
    bundle = _quantize_fp8_lm_head(weight)
    lp_self._sm89_fp8_verify_bundle = bundle
    return bundle


def _find_single_logits_processor(model: Any) -> Any:
    modules_fn = getattr(model, "modules", None)
    if not callable(modules_fn):
        return None
    try:
        from sglang.srt.layers.logits_processor import LogitsProcessor as _SglangLP
    except Exception:
        _SglangLP = None
    found = []
    for mod in modules_fn():
        if (_SglangLP is not None and isinstance(mod, _SglangLP)) or (
            type(mod).__name__ == "LogitsProcessor"
        ):
            found.append(mod)
    return found[0] if len(found) == 1 else None


def _extract_hint_bs(src: Any, seq_keys: tuple[str, ...], scalar_keys: tuple[str, ...]) -> list[int]:
    if src is None:
        return []
    vals: list[int] = []
    for k in seq_keys:
        raw = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
        if raw is not None and not isinstance(raw, (str, bytes)):
            try:
                items = [int(x) for x in raw if int(x) > 0]
            except TypeError:
                items = []
            if items:
                vals.append(max(items))
    for k in scalar_keys:
        raw = src.get(k) if isinstance(src, dict) else getattr(src, k, None)
        if raw is not None:
            try:
                ival = int(raw)
            except (TypeError, ValueError):
                ival = 0
            if ival > 0:
                vals.append(ival)
    return vals


def _resolve_dflash_capture_arena_rows(
    model_runner: Any, kwargs: Optional[dict[str, Any]] = None
) -> int:
    """Resolve verify scratch arena row capacity from SGLang decode graph sizing."""
    kw = kwargs or {}
    decode_nt_fn = getattr(model_runner, "decode_num_tokens_per_req", None)
    if callable(decode_nt_fn):
        raw_nt = decode_nt_fn()
    else:
        raw_nt = (
            kw.get("num_tokens_per_req")
            or getattr(model_runner, "num_tokens_per_req", None)
            or getattr(getattr(model_runner, "server_args", None), "speculative_num_draft_tokens", None)
            or getattr(model_runner, "speculative_num_draft_tokens", None)
            or 16
        )
    num_tokens_per_req = max(1, int(raw_nt))

    max_capture_bs: Optional[int] = None
    try:
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )

        capture_bs, _ = get_batch_sizes_to_capture(
            model_runner, captured_req_width=num_tokens_per_req
        )
        if capture_bs:
            max_capture_bs = max(int(x) for x in capture_bs)
    except Exception:
        max_capture_bs = None

    if max_capture_bs is None:
        seq_keys = ("capture_bs", "cuda_graph_bs")
        scalar_keys = (
            "max_bs",
            "cuda_graph_max_bs_decode",
            "cuda_graph_max_bs",
            "max_running_requests",
        )
        candidates: list[int] = []
        for src in (kw, model_runner, getattr(model_runner, "server_args", None)):
            candidates.extend(_extract_hint_bs(src, seq_keys, scalar_keys))

        exec_bs: Optional[int] = None
        for mod_name in (
            "sglang.srt.runtime_context",
            "sglang.srt.configs.exec_config",
            "sglang.srt.execution.config",
            "sglang.srt.server_args",
        ):
            try:
                mod = __import__(mod_name, fromlist=["get_exec"])
                get_exec_fn = getattr(mod, "get_exec", None)
                if callable(get_exec_fn):
                    ex = get_exec_fn()
                    dec_bs = getattr(
                        getattr(getattr(ex, "graph", None), "cuda_graph_config", None),
                        "decode",
                        None,
                    )
                    bs_val = getattr(dec_bs, "bs", None)
                    if bs_val is not None and not isinstance(bs_val, (str, bytes)):
                        pos = [int(x) for x in bs_val if int(x) > 0]
                        if pos:
                            exec_bs = max(pos)
                            break
                    elif bs_val is not None and int(bs_val) > 0:
                        exec_bs = int(bs_val)
                        break
            except Exception:
                continue

        if exec_bs is not None:
            pool_size = getattr(getattr(model_runner, "req_to_token_pool", None), "size", None)
            if pool_size is not None and int(pool_size) > 0:
                exec_bs = min(exec_bs, int(pool_size))
            candidates.append(exec_bs)

        resolved = max(candidates) if candidates else 16
        max_capture_bs = max(16, resolved)

    return max(64, int(max_capture_bs) * int(num_tokens_per_req))


def around_capture_decode_graph(original_fn, *args, **kwargs):
    """Pre-allocate target verify arenas and scope _VERIFY_TLS during DFlash graph capture."""
    model_runner = kwargs.get("model_runner") or (args[0] if args else None)
    spec_algo = getattr(model_runner, "spec_algorithm", None) if model_runner is not None else None
    is_dflash_fn = getattr(spec_algo, "is_dflash", None)
    is_dflash = (
        model_runner is not None
        and not getattr(model_runner, "is_draft_worker", False)
        and (
            bool(is_dflash_fn())
            if callable(is_dflash_fn)
            else getattr(spec_algo, "name", None) == "DFLASH"
        )
    )
    if not is_dflash:
        return original_fn(*args, **kwargs)

    model = getattr(model_runner, "model", None)
    lp = _find_single_logits_processor(model)
    if lp is None:
        return original_fn(*args, **kwargs)

    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    model_cfg = getattr(model_runner, "model_config", None)
    hidden_dim = (
        int(weight.shape[1])
        if weight is not None
        else int(
            getattr(model_cfg, "hidden_size", None)
            or getattr(getattr(model_cfg, "hf_config", None), "hidden_size", 0)
            or 0
        )
    )
    n_vocab = (
        int(weight.shape[0])
        if weight is not None
        else int(getattr(model_cfg, "vocab_size", 0) or 0)
    )
    device = (
        weight.device
        if weight is not None
        else torch.device(getattr(model_runner, "device", "cpu"))
    )
    arena_rows = _resolve_dflash_capture_arena_rows(model_runner, kwargs)
    if hidden_dim > 0 and n_vocab > 0 and not _is_cuda_capturing(device):
        h_arena = _borrow_arena_slice(lp, "_sm89_graph_hidden_arena", arena_rows, hidden_dim, device)
        l_arena = _borrow_arena_slice(
            lp, "_sm89_graph_logits_arena", arena_rows, n_vocab, device, dtype=torch.float32
        )
        if arena_rows >= 48 and device.type == "cuda":
            _borrow_arena_slice(
                lp, "_sm89_dense_bf16_arena", arena_rows, n_vocab, device, dtype=torch.bfloat16
            )
        if weight is not None and device.type == "cuda" and weight.dtype == torch.bfloat16:
            # Pre-warm both M<48 cublasGemmEx and M>=48 cuBLASLt+cast paths outside capture
            # so the first runtime dense step incurs zero cuBLAS lazy-init TTFT stall.
            with torch.inference_mode():
                dense_vocab_bf16_to_fp32_lm_head(h_arena[:1], weight, l_arena[:1], lp=lp)
                if arena_rows >= 48:
                    dense_vocab_bf16_to_fp32_lm_head(
                        h_arena[:arena_rows], weight, l_arena[:arena_rows], lp=lp
                    )

    lp._sm89_graph_verify_captured = False
    prev_capturing = getattr(_VERIFY_TLS, "capturing_dflash_lp", None)
    _VERIFY_TLS.capturing_dflash_lp = lp
    try:
        return original_fn(*args, **kwargs)
    finally:
        _VERIFY_TLS.capturing_dflash_lp = prev_capturing


def _batch_has_grammar_flag(batch: Any) -> Optional[bool]:
    if batch is None:
        return None
    facts = getattr(getattr(batch, "sampling_info", None), "facts", None)
    if facts is not None and hasattr(facts, "grammar"):
        return bool(facts.grammar)
    if hasattr(batch, "has_grammar"):
        return bool(batch.has_grammar)
    return None


def _sampling_has_custom_logit_processor(sampling_info: Any) -> bool:
    if sampling_info is None:
        return False
    if getattr(sampling_info, "has_custom_logit_processor", False):
        return True
    facts = getattr(sampling_info, "facts", None)
    return bool(getattr(facts, "custom_logit_processor", False))


class _SkipIfSparseAppliedGrammarMask:
    """Drop-in GrammarMask wrapper skipping redundant GPU bitmasking when sparse kernel masked."""

    __slots__ = ("grammar", "vocab_mask", "_ticket")

    def __init__(self, grammar: Any, vocab_mask: torch.Tensor, ticket: dict[str, Any]) -> None:
        self.grammar = grammar
        self.vocab_mask = vocab_mask
        self._ticket = ticket

    def __iter__(self):
        yield self.grammar
        yield self.vocab_mask

    def __getitem__(self, idx: int):
        return (self.grammar, self.vocab_mask)[idx]

    def __len__(self) -> int:
        return 2

    def apply(self, logits: torch.Tensor) -> None:
        if self._ticket.get("sparse_applied", False) and self._ticket.get("out") is logits:
            return
        self.grammar.apply_vocab_mask(logits=logits, vocab_mask=self.vocab_mask)


def around_target_get_logits(
    original_fn,
    lp_self,
    hidden_states: torch.Tensor,
    lm_head,
    logits_metadata,
    embedding_bias: Optional[torch.Tensor] = None,
    use_logits_buffer: bool = True,
) -> torch.Tensor:
    """Defer DFlash TARGET_VERIFY projection inside LogitsProcessor._get_logits until mask builds."""
    in_capture_context = getattr(_VERIFY_TLS, "capturing_dflash_lp", None) is lp_self
    in_dflash_step = getattr(_VERIFY_TLS, "active_dflash_lp", None) is lp_self
    fmode = getattr(logits_metadata, "forward_mode", None)
    if (
        not (in_capture_context or in_dflash_step)
        or fmode is None
        or not fmode.is_target_verify()
    ):
        return original_fn(
            lp_self,
            hidden_states,
            lm_head,
            logits_metadata,
            embedding_bias=embedding_bias,
            use_logits_buffer=use_logits_buffer,
        )

    use_fp8_verify = os.getenv("SGLANG_SM89_FP8_VERIFY_HEAD", "0").strip() == "1"
    # Bypass deferral completely on eager non-grammar steps when FP8 verify head is off.
    if not in_capture_context and not use_fp8_verify:
        active_batch = _STEP_TLS.stack[-1][1] if _STEP_TLS.stack else None
        if _batch_has_grammar_flag(active_batch) is False:
            lp_self._sm89_eager_verify_bypassed = True
            return original_fn(
                lp_self,
                hidden_states,
                lm_head,
                logits_metadata,
                embedding_bias=embedding_bias,
                use_logits_buffer=use_logits_buffer,
            )

    weight = getattr(lm_head, "weight", None)
    can_defer = (
        not getattr(logits_metadata, "extend_return_logprob", False)
        and embedding_bias is None
        and not getattr(lp_self, "use_fp32_lm_head", False)
        and not getattr(lp_self, "use_fp32_lm_head_output", False)
        and getattr(lp_self, "final_logit_softcapping", None) is None
        and getattr(lp_self, "logit_scale", None) is None
        and not getattr(lp_self, "do_tensor_parallel_all_gather", False)
        and int(getattr(lp_self, "tp_size", 1)) == 1
        and weight is not None
        and weight.dtype == torch.bfloat16
    )
    if not can_defer:
        lp_self._sm89_eager_verify_bypassed = True
        return original_fn(
            lp_self,
            hidden_states,
            lm_head,
            logits_metadata,
            embedding_bias=embedding_bias,
            use_logits_buffer=use_logits_buffer,
        )

    rows, hidden_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n_vocab = int(weight.shape[0])
    device = hidden_states.device
    capturing = _is_cuda_capturing(device)

    hidden_attr = "_sm89_graph_hidden_arena" if in_capture_context else "_sm89_eager_hidden_arena"
    logits_attr = "_sm89_graph_logits_arena" if in_capture_context else "_sm89_eager_logits_arena"
    forbid_resize = capturing if in_capture_context else False

    hidden_slot = _borrow_arena_slice(
        lp_self, hidden_attr, rows, hidden_dim, device, forbid_resize=forbid_resize
    )
    ext_buf = (
        getattr(logits_metadata, "next_token_logits_buffer", None)
        if use_logits_buffer
        else None
    )
    if (
        ext_buf is not None
        and ext_buf.shape[0] >= rows
        and ext_buf.shape[1] == n_vocab
        and ext_buf.dtype == torch.float32
        and ext_buf.device == device
    ):
        logits_slot = ext_buf[:rows]
    else:
        logits_slot = _borrow_arena_slice(
            lp_self, logits_attr, rows, n_vocab, device,
            dtype=torch.float32, forbid_resize=forbid_resize,
        )

    if os.getenv("SGLANG_SM89_FP8_VERIFY_HEAD", "0").strip() == "1":
        if not capturing:
            _get_fp8_verify_bundle(lp_self, weight)

    hidden_slot.copy_(hidden_states)
    if in_capture_context:
        lp_self._sm89_graph_verify_captured = bool(capturing) or bool(
            getattr(lp_self, "_sm89_graph_verify_captured", False)
        )
    else:
        lp_self._sm89_step_eager_hidden = hidden_slot
        lp_self._sm89_eager_verify_bypassed = False
    return logits_slot


def around_tp_worker_forward_batch_generation(original_fn, tp_worker, *args, **kwargs):
    """Scope active DFlash LogitsProcessor around target verify forward and store ticket."""
    if not (_STEP_TLS.stack and kwargs.get("is_verify", False)):
        return original_fn(tp_worker, *args, **kwargs)

    active_dflash = _STEP_TLS.stack[-1][0]
    target_worker = getattr(active_dflash, "_target_worker", None) or getattr(
        active_dflash, "target_worker", None
    )
    active_lp = getattr(active_dflash, "_target_logits_processor", None)
    if tp_worker is not target_worker or active_lp is None:
        return original_fn(tp_worker, *args, **kwargs)

    active_lp._sm89_step_eager_hidden = None
    active_lp._sm89_eager_verify_bypassed = False
    prev_active = getattr(_VERIFY_TLS, "active_dflash_lp", None)
    _VERIFY_TLS.active_dflash_lp = active_lp
    try:
        res = original_fn(tp_worker, *args, **kwargs)
    except BaseException:
        active_lp._sm89_step_eager_hidden = None
        active_lp._sm89_eager_verify_bypassed = False
        raise
    finally:
        _VERIFY_TLS.active_dflash_lp = prev_active

    eager_hidden = getattr(active_lp, "_sm89_step_eager_hidden", None)
    bypassed = bool(getattr(active_lp, "_sm89_eager_verify_bypassed", False))
    active_lp._sm89_step_eager_hidden = None
    active_lp._sm89_eager_verify_bypassed = False
    if bypassed:
        return res

    if eager_hidden is not None:
        source_hidden = eager_hidden
    elif (
        getattr(active_lp, "_sm89_graph_verify_captured", False)
        and getattr(res, "can_run_cuda_graph", getattr(res, "can_run_graph", True)) is not False
    ):
        source_hidden = getattr(active_lp, "_sm89_graph_hidden_arena", None)
    else:
        return res

    logits_output = getattr(res, "logits_output", None)
    out_tensor = getattr(logits_output, "next_token_logits", None)
    if source_hidden is None or out_tensor is None:
        return res
    m_rows = int(out_tensor.shape[0])
    if int(source_hidden.shape[0]) < m_rows:
        return res

    lm_head = getattr(tp_worker.model_runner.model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if weight is None:
        return res

    _VERIFY_TLS.pending = {
        "lp": active_lp,
        "hidden": source_hidden[:m_rows],
        "weight": weight,
        "out": out_tensor,
        "vocab_mask_gpu": None,
        "use_sparse": False,
        "sparse_applied": False,
        "done": False,
    }
    return res


def around_build_grammar_vocab_mask(original_fn, *args, **kwargs):
    """Reuse Step-B bitmask cache + run C++ 64-row roofline check before async H2D upload."""
    from sglang.srt.speculative import spec_utils as su

    ticket = _VERIFY_TLS.pending
    if ticket is None:
        return original_fn(*args, **kwargs)

    barrier = kwargs.get("barrier")
    if barrier is not None:
        barrier()

    reqs = kwargs["reqs"]
    tree = kwargs["tree"]
    sampling_info = kwargs["sampling_info"]
    vocab_size = int(sampling_info.vocab_size)

    cached = complete_cached_verify_bitmask(reqs, tree, vocab_size)
    if cached is not None:
        vocab_mask_cpu, grammar, from_pinned_cache = cached
    else:
        vocab_mask_cpu, grammar = su.generate_token_bitmask(
            reqs,
            *tree.resolve(),
            vocab_size,
        )
        from_pinned_cache = False

    if vocab_mask_cpu is None:
        return None

    n_weight = int(ticket["weight"].shape[0])
    ratio_limit = float(os.getenv("SGLANG_SM89_MAX_EFF_ROW_RATIO", "0.55"))
    use_sparse = int(vocab_mask_cpu.shape[1]) * 32 >= n_weight and select_sparse_vocab_proj(
        vocab_mask_cpu,
        n_weight,
        k_chunk=8,
        max_eff_row_ratio=ratio_limit,
    )

    device = kwargs["device"]
    vocab_mask_gpu = vocab_mask_cpu.to(device, non_blocking=True)
    if from_pinned_cache and vocab_mask_gpu.is_cuda:
        record_bitmask_h2d_event(vocab_mask_gpu.device)

    if hasattr(sampling_info, "grammar_mask"):
        sampling_info.grammar_mask = None
    ticket["vocab_mask_gpu"] = vocab_mask_gpu
    ticket["use_sparse"] = use_sparse
    ticket["sparse_applied"] = False

    if (
        use_sparse
        and ensure_extension_loaded()
        and not _sampling_has_custom_logit_processor(sampling_info)
    ):
        return _SkipIfSparseAppliedGrammarMask(grammar, vocab_mask_gpu, ticket)
    return su.GrammarMask(grammar, vocab_mask_gpu)


def materialize_deferred_target_logits() -> None:
    """Execute direct-FP32 sparse kTileV=64 projection or zero-copy dense cublasGemmEx."""
    ticket = _VERIFY_TLS.pending
    if ticket is None or ticket["done"]:
        return
    ticket["done"] = True
    _VERIFY_TLS.pending = None

    lp = ticket["lp"]
    hidden = ticket["hidden"]
    weight = ticket["weight"]
    out = ticket["out"]
    vocab_mask_gpu = ticket["vocab_mask_gpu"]
    use_sparse = bool(ticket["use_sparse"])
    use_fp8 = os.getenv("SGLANG_SM89_FP8_VERIFY_HEAD", "0").strip() == "1"
    use_sparse = vocab_mask_gpu is not None and use_sparse and ensure_extension_loaded()

    if use_fp8:
        w_fp8, w_scale, w_fp8_t, w_scale_col = _get_fp8_verify_bundle(lp, weight)
        if use_sparse:
            sparse_vocab_fp8_lm_head(hidden, w_fp8, w_scale, vocab_mask_gpu, out=out)
            ticket["sparse_applied"] = True
            return
        from sglang.kernels.ops.gemm import fp8_scaled_mm
        from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

        xq, xs = sglang_per_token_quant_fp8(hidden.contiguous())
        logits = fp8_scaled_mm(xq, w_fp8_t, xs, w_scale_col, torch.bfloat16, None)
        out.copy_(logits)
        return

    if use_sparse:
        sparse_vocab_bf16_lm_head(hidden, weight, vocab_mask_gpu, out=out)
        ticket["sparse_applied"] = True
        return

    dense_vocab_bf16_to_fp32_lm_head(hidden, weight, out, lp=lp)


def clear_target_verify_tls() -> None:
    _VERIFY_TLS.pending = None
    _VERIFY_TLS.active_dflash_lp = None
    _VERIFY_TLS.capturing_dflash_lp = None


def around_dflash_step_for_vocab(original_fn, worker, *args, **kwargs):
    """Idempotently wrap DFlashWorkerV2.forward_batch_generation when registered standalone."""
    if _STEP_TLS.stack and _STEP_TLS.stack[-1][0] is worker:
        return original_fn(worker, *args, **kwargs)
    from .coupled_grammar import around_dflash_forward_batch_generation

    try:
        return around_dflash_forward_batch_generation(original_fn, worker, *args, **kwargs)
    finally:
        clear_target_verify_tls()


def before_apply_dflash_verify_logits_adjustments(*_args, **_kwargs) -> None:
    materialize_deferred_target_logits()


def before_dflash_accept_block(*_args, **_kwargs) -> None:
    materialize_deferred_target_logits()


def register_hooks(
    HookRegistry=None, HookType=None, *, install_wrapper_on_step: bool = True
) -> None:
    if HookRegistry is None or HookType is None:
        from sglang.srt.plugins.hook_registry import HookRegistry as _HR
        from sglang.srt.plugins.hook_registry import HookType as _HT

        HookRegistry = _HR
        HookType = _HT

    hook_specs = []
    if install_wrapper_on_step:
        hook_specs.append(
            (
                "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                around_dflash_step_for_vocab,
                HookType.AROUND,
            )
        )
    hook_specs.extend(
        (
            (
                "sglang.srt.model_executor.model_runner_components.cuda_graph_setup.capture_decode_graph",
                around_capture_decode_graph,
                HookType.AROUND,
            ),
            (
                "sglang.srt.layers.logits_processor.LogitsProcessor._get_logits",
                around_target_get_logits,
                HookType.AROUND,
            ),
            (
                "sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
                around_tp_worker_forward_batch_generation,
                HookType.AROUND,
            ),
            (
                "sglang.srt.speculative.spec_utils.build_grammar_vocab_mask",
                around_build_grammar_vocab_mask,
                HookType.AROUND,
            ),
            (
                "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._accept_block",
                before_dflash_accept_block,
                HookType.BEFORE,
            ),
        )
    )

    # SGLang 0.5.23 adjusts via apply_dflash_verify_logits_adjustments; upstream main
    # refactored verify adjustments into target_verify.adjust_verify_logits and
    # sampling_pipeline._adjust_before_watermark.
    has_v0523_adj = True
    has_main_adj = False
    has_tv_adj = False
    try:
        import importlib

        dw_mod = importlib.import_module("sglang.srt.speculative.dflash_worker_v2")
        has_v0523_adj = hasattr(dw_mod, "apply_dflash_verify_logits_adjustments")
    except Exception:
        has_v0523_adj = True

    try:
        import importlib

        sp_mod = importlib.import_module("sglang.srt.sampling.sampling_pipeline")
        has_main_adj = hasattr(sp_mod, "_adjust_before_watermark")
    except Exception:
        has_main_adj = False

    try:
        import importlib

        tv_mod = importlib.import_module("sglang.srt.speculative.target_verify")
        has_tv_adj = hasattr(tv_mod, "adjust_verify_logits")
    except Exception:
        has_tv_adj = False

    if has_v0523_adj:
        hook_specs.append(
            (
                "sglang.srt.speculative.dflash_worker_v2.apply_dflash_verify_logits_adjustments",
                before_apply_dflash_verify_logits_adjustments,
                HookType.BEFORE,
            )
        )
    if has_tv_adj:
        hook_specs.append(
            (
                "sglang.srt.speculative.target_verify.adjust_verify_logits",
                before_apply_dflash_verify_logits_adjustments,
                HookType.BEFORE,
            )
        )
    if has_main_adj:
        hook_specs.append(
            (
                "sglang.srt.sampling.sampling_pipeline._adjust_before_watermark",
                before_apply_dflash_verify_logits_adjustments,
                HookType.BEFORE,
            )
        )

    for target_path, fn, htype in hook_specs:
        HookRegistry.register(target_path, fn, htype)
