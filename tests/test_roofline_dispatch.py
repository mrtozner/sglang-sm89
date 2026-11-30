"""CPU/C++ tests for the kTileV=64 uint64 sparse vocab projection roofline selector."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from sglang_sm89.vocab_projection import (
    ensure_extension_loaded,
    select_sparse_vocab_proj,
)


def test_tail_bitmask_2051_ignores_padding_bits() -> None:
    vocab_size = 2051
    words = (vocab_size + 31) // 32  # 65
    mask = torch.zeros((64, words), dtype=torch.int32)
    mask[:, 0] = 0b111
    # Poison unused padding bits [3..31] in word 64 across all rows.
    mask[:, -1] = -1 << (vocab_size & 31)
    snapshot = mask.clone()

    assert select_sparse_vocab_proj(mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.55, force_numpy=True)
    # Must never mutate caller's CPU bitmask tensor.
    assert torch.equal(mask, snapshot)

    if ensure_extension_loaded():
        assert select_sparse_vocab_proj(mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.55, force_numpy=False)
        assert torch.equal(mask, snapshot)


def test_mixed_64_tile_cost_model() -> None:
    vocab_size = 4096
    words = vocab_size // 32
    mask = torch.zeros((64, words), dtype=torch.int32)
    # 56 sparse tokens -> 10 bits active in tile 0; 8 dense tokens -> 100% active across all tiles.
    mask[:56, 0] = (1 << 10) - 1
    mask[56:, :] = -1

    # Compare against explicit per-64-row tile calculation.
    u64 = mask.numpy().view("uint64")
    eff = 0
    for tile_idx in range(vocab_size // 64):
        col = u64[:, tile_idx]
        active_m = int((col != 0).sum())
        if active_m > 0:
            pop_u = int(__import__("numpy").bitwise_or.reduce(col)).bit_count()
            eff += pop_u * math.ceil(active_m / 8)

    expected_tight = eff <= int(vocab_size * 0.55)
    got_np = select_sparse_vocab_proj(mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.55, force_numpy=True)
    assert got_np is expected_tight

    # Lower budget triggers dense GEMM fallback.
    assert not select_sparse_vocab_proj(mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.50, force_numpy=True)

    if ensure_extension_loaded():
        assert (
            select_sparse_vocab_proj(mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.55, force_numpy=False)
            == got_np
        )
        assert not select_sparse_vocab_proj(
            mask, vocab_size, k_chunk=8, max_eff_row_ratio=0.50, force_numpy=False
        )


def test_boundary_full_vocab_248320() -> None:
    vocab_size = 248320
    words = (vocab_size + 31) // 32

    for m in (1, 8, 64):
        sparse_mask = torch.zeros((m, words), dtype=torch.int32)
        for r in range(m):
            tok = (r * 131) % vocab_size
            sparse_mask[r, tok >> 5] |= 1 << (tok & 31)
        assert select_sparse_vocab_proj(sparse_mask, vocab_size, force_numpy=True)
        if ensure_extension_loaded():
            assert select_sparse_vocab_proj(sparse_mask, vocab_size, force_numpy=False)

    dense_64 = torch.full((64, words), -1, dtype=torch.int32)
    assert not select_sparse_vocab_proj(dense_64, vocab_size, force_numpy=True)
    if ensure_extension_loaded():
        assert not select_sparse_vocab_proj(dense_64, vocab_size, force_numpy=False)

    with pytest.raises(ValueError):
        select_sparse_vocab_proj(torch.zeros((1, 4), dtype=torch.int32), 256, force_numpy=True)


def test_get_logits_deferral_state_machine_graph_prefill_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _get_logits arms on DFlash graph capture and survives interleaved eager prefill."""
    from types import SimpleNamespace
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS
    from sglang_sm89.vocab_projection import (
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        before_apply_dflash_verify_logits_adjustments,
        clear_target_verify_tls,
    )

    class _Mode:
        def __init__(self, verify: bool) -> None:
            self._v = verify

        def is_target_verify(self) -> bool:
            return self._v

    class LogitsProcessor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_fp32_lm_head = False
            self.use_fp32_lm_head_output = False
            self.final_logit_softcapping = None
            self.logit_scale = None
            self.do_tensor_parallel_all_gather = False
            self.tp_size = 1

    torch.manual_seed(17)
    weight = torch.randn((16, 8), dtype=torch.bfloat16)
    lm_head = SimpleNamespace(weight=weight)
    lp = LogitsProcessor()
    model = torch.nn.Module()
    model.lp = lp
    model.lm_head = lm_head
    model_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(
            is_dflash=lambda: True, is_dflash_family=lambda: True, name="DFLASH"
        ),
        model=model,
        model_config=SimpleNamespace(vocab_size=16, hidden_size=8),
        num_tokens_per_req=4,
    )
    ext_buf = torch.zeros((8, 16), dtype=torch.float32)

    def _orig_get_logits(_self, h, lm_h, _meta, embedding_bias=None, use_logits_buffer=True):
        return h @ lm_h.weight.T

    # Step 1: DFlash capture arms deferral cleanly
    h_verify = torch.randn((4, 8), dtype=torch.bfloat16)
    meta_verify = SimpleNamespace(
        forward_mode=_Mode(True),
        extend_return_logprob=False,
        next_token_logits_buffer=ext_buf,
    )

    def _cap_fn(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            out_v = around_target_get_logits(_orig_get_logits, lp, h_verify, lm_head, meta_verify)
            assert out_v.data_ptr() == ext_buf[:4].data_ptr()
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_cap_fn, model_runner)
    assert getattr(lp, "_sm89_graph_verify_captured", False) is True

    # Step 2: Interleaved eager prefill (not verify) runs original_fn and must NOT disarm verify
    h_prefill = torch.randn((2, 8), dtype=torch.bfloat16)
    meta_prefill = SimpleNamespace(
        forward_mode=_Mode(False),
        extend_return_logprob=False,
        next_token_logits_buffer=None,
    )
    out_p = around_target_get_logits(_orig_get_logits, lp, h_prefill, lm_head, meta_prefill)
    assert torch.allclose(out_p, h_prefill @ weight.T)
    assert getattr(lp, "_sm89_graph_verify_captured", False) is True

    # Step 3: Verify CUDA Graph replay executes without re-running _get_logits Python
    tp_w = SimpleNamespace(model_runner=model_runner)
    dflash_w = SimpleNamespace(_target_worker=tp_w, _target_logits_processor=lp)
    _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
    try:
        def _replay_forward(_tp_w, **_kw):
            return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=ext_buf[:4]))

        around_tp_worker_forward_batch_generation(_replay_forward, tp_w, is_verify=True)
        before_apply_dflash_verify_logits_adjustments()
        assert torch.allclose(ext_buf[:4], (h_verify @ weight.T).float())
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()


def _make_23_fixture(n_vocab: int = 64, hidden_dim: int = 8):
    class _Mode:
        def __init__(self, verify: bool) -> None:
            self._v = verify

        def is_target_verify(self) -> bool:
            return self._v

    class LogitsProcessor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_fp32_lm_head = False
            self.use_fp32_lm_head_output = False
            self.final_logit_softcapping = None
            self.logit_scale = None
            self.do_tensor_parallel_all_gather = False
            self.tp_size = 1

    weight = torch.zeros((n_vocab, hidden_dim), dtype=torch.bfloat16)
    weight[0, 0] = 2.0
    weight[1, 1] = 3.0
    hidden = torch.zeros((2, hidden_dim), dtype=torch.bfloat16)
    hidden[:, 0] = 1.0
    hidden[:, 1] = 1.0
    ext_buf = torch.full((4, n_vocab), 123.0, dtype=torch.float32)
    lm_head = SimpleNamespace(weight=weight)
    lp = LogitsProcessor()
    model = torch.nn.Module()
    model.lp = lp
    model.lm_head = lm_head
    meta = SimpleNamespace(
        forward_mode=_Mode(True),
        extend_return_logprob=False,
        next_token_logits_buffer=ext_buf,
    )

    def _orig_get_logits(_self, h, lm_h, _meta, embedding_bias=None, use_logits_buffer=True):
        return h @ lm_h.weight.T

    return lp, model, lm_head, weight, hidden, ext_buf, meta, _orig_get_logits


@pytest.mark.parametrize("sparse", [False, True])
def test_dflash_verify_preserves_small_fp32_logit_bias(
    monkeypatch: pytest.MonkeyPatch, sparse: bool
) -> None:
    from types import SimpleNamespace

    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS

    lp, model, lm_head, weight, hidden, _ext_buf, meta, original = _make_23_fixture()
    hidden[:, :2] = 16
    weight[0, 0] = weight[1, 1] = 1
    meta.next_token_logits_buffer = None
    tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    dflash_worker = SimpleNamespace(target_worker=tp_worker, _target_logits_processor=lp)
    monkeypatch.delenv("SGLANG_SM89_FP8_VERIFY_HEAD", raising=False)
    if sparse:
        monkeypatch.setattr(vp, "ensure_extension_loaded", lambda: True)

        def project_sparse(states, weights, _mask, *, out):
            assert out.dtype == torch.float32
            out.copy_((states @ weights.T).float())
            out[:, 2:] = -torch.inf
            return out

        monkeypatch.setattr(vp, "sparse_vocab_bf16_lm_head", project_sparse)

    def eager_verify(_tp, **_kwargs):
        logits = vp.around_target_get_logits(original, lp, hidden, lm_head, meta)
        return SimpleNamespace(
            can_run_cuda_graph=False,
            logits_output=SimpleNamespace(next_token_logits=logits),
        )

    _STEP_TLS.stack.append((dflash_worker, SimpleNamespace(), None))
    try:
        result = vp.around_tp_worker_forward_batch_generation(eager_verify, tp_worker, is_verify=True)
        if sparse:
            assert vp._VERIFY_TLS.pending is not None
            vp._VERIFY_TLS.pending.update(
                use_sparse=True, vocab_mask_gpu=torch.tensor([[3, 0], [3, 0]], dtype=torch.int32)
            )
        vp.before_apply_dflash_verify_logits_adjustments()
        assert not hasattr(lp, "_sm89_bf16_projection_scratch")
        logits = result.logits_output.next_token_logits
        assert logits.dtype == torch.float32
        bias = torch.zeros(logits.shape[1], dtype=torch.float32)
        bias[1] = 0.01
        baseline = (hidden @ weight.T).float()
        if sparse:
            baseline[:, 2:] = -torch.inf
        logits.add_(bias.to(logits.dtype))
        torch.testing.assert_close(logits, baseline + bias, rtol=0, atol=0)
        assert logits.argmax(dim=-1).tolist() == [1, 1]
    finally:
        _STEP_TLS.stack.pop()
        vp.clear_target_verify_tls()


def test_codex_p1_direct_target_verify_outside_dflash_computes_logits() -> None:
    """Direct LogitsProcessor._get_logits TARGET_VERIFY call outside DFlash must compute [2, 3]."""
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_target_get_logits,
        clear_target_verify_tls,
    )

    clear_target_verify_tls()
    lp, _model, lm_head, _w, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    out = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)

    assert torch.equal(out[:, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16))
    assert not torch.equal(out[:, :2], torch.full((2, 2), 123.0, dtype=torch.bfloat16))
    assert not hasattr(lp, "_sm89_graph_verify_captured")
    assert not hasattr(lp, "_sm89_eager_verify_bypassed")
    assert getattr(lp, "_sm89_step_eager_hidden", None) is None
    assert _VERIFY_TLS.pending is None


def test_codex_p1_eagle_capture_and_runtime_target_verify_computes_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EAGLE (is_dflash_family()==False) capture and runtime TARGET_VERIFY must compute [2, 3]."""
    from types import SimpleNamespace
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        clear_target_verify_tls,
    )

    clear_target_verify_tls()
    lp, model, lm_head, _w, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    eagle_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
        model=model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        num_tokens_per_req=4,
    )
    eagle_tp = SimpleNamespace(model_runner=eagle_runner)

    def _eagle_capture(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            out_cap = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
            assert torch.equal(out_cap[:, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16))
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_eagle_capture, eagle_runner)
    assert not hasattr(lp, "_sm89_graph_hidden_arena")
    assert not hasattr(lp, "_sm89_graph_verify_captured")

    def _eagle_forward(_tp, **_kw):
        out_run = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
        return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=out_run))

    res = around_tp_worker_forward_batch_generation(_eagle_forward, eagle_tp, is_verify=True)
    assert torch.equal(
        res.logits_output.next_token_logits[:, :2],
        torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16),
    )
    assert torch.equal(ext_buf[:, :2], torch.full((4, 2), 123.0, dtype=torch.bfloat16))
    assert _VERIFY_TLS.pending is None
    assert _VERIFY_TLS.active_dflash_lp is None


def test_codex_p1_dflash_draft_worker_is_verify_computes_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DFlash draft_worker (tp_worker is not target_worker) with is_verify=True must compute [2, 3]."""
    from types import SimpleNamespace
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        clear_target_verify_tls,
    )

    clear_target_verify_tls()
    target_lp, target_model, _, _, _, _, _, _ = _make_23_fixture()
    draft_lp, draft_model, draft_lm_head, _w, hidden, ext_buf, meta, orig_fn = _make_23_fixture()

    draft_runner = SimpleNamespace(
        is_draft_worker=True,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: True),
        model=draft_model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        num_tokens_per_req=4,
    )

    def _draft_capture(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            out_cap = around_target_get_logits(orig_fn, draft_lp, hidden, draft_lm_head, meta)
            assert torch.equal(out_cap[:, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16))
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_draft_capture, draft_runner)
    assert not hasattr(draft_lp, "_sm89_graph_hidden_arena")
    assert not hasattr(draft_lp, "_sm89_graph_verify_captured")

    target_tp = SimpleNamespace(
        model_runner=SimpleNamespace(model=target_model)
    )
    draft_tp = SimpleNamespace(model_runner=draft_runner)
    dflash_w = SimpleNamespace(_target_worker=target_tp, _target_logits_processor=target_lp)

    _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
    try:
        def _draft_verify_fwd(_tp, **_kw):
            out_run = around_target_get_logits(orig_fn, draft_lp, hidden, draft_lm_head, meta)
            return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=out_run))

        res = around_tp_worker_forward_batch_generation(_draft_verify_fwd, draft_tp, is_verify=True)
        assert torch.equal(
            res.logits_output.next_token_logits[:, :2],
            torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16),
        )
        assert torch.equal(ext_buf[:, :2], torch.full((4, 2), 123.0, dtype=torch.bfloat16))
        assert not hasattr(draft_lp, "_sm89_graph_verify_captured")
        assert _VERIFY_TLS.pending is None
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()


def test_valid_dflash_capture_and_verify_eager_and_graph_dense_and_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid DFlash capture + eager/graph TARGET_VERIFY defers and materializes [2, 3] (dense & sparse)."""
    import sys
    import types
    from types import SimpleNamespace
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_build_grammar_vocab_mask,
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        before_apply_dflash_verify_logits_adjustments,
        before_dflash_accept_block,
        clear_target_verify_tls,
        register_hooks,
    )

    clear_target_verify_tls()
    lp, model, lm_head, _w, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    model_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(
            is_dflash=lambda: True, is_dflash_family=lambda: True, name="DFLASH"
        ),
        model=model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        num_tokens_per_req=4,
    )
    target_tp = SimpleNamespace(model_runner=model_runner)
    dflash_w = SimpleNamespace(_target_worker=target_tp, _target_logits_processor=lp)

    # 1. Valid DFlash decode graph capture allocates >=64 rows and defers during capture.
    def _valid_capture(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            out_cap = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
            assert out_cap.data_ptr() == ext_buf[:2].data_ptr()
            assert torch.equal(out_cap[:, :2], torch.full((2, 2), 123.0, dtype=torch.bfloat16))
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_valid_capture, model_runner)
    assert lp._sm89_graph_hidden_arena.shape[0] >= 64
    assert lp._sm89_graph_logits_arena.shape[0] >= 64
    assert lp._sm89_graph_verify_captured is True
    assert _VERIFY_TLS.capturing_dflash_lp is None

    # 2. CUDA Graph replay + Dense materialization -> [2, 3].
    _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
    try:
        ext_buf.fill_(123.0)

        def _graph_replay(_tp, **_kw):
            lp._sm89_graph_hidden_arena[:2].copy_(hidden)
            return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=ext_buf[:2]))

        around_tp_worker_forward_batch_generation(_graph_replay, target_tp, is_verify=True)
        assert _VERIFY_TLS.pending is not None
        assert torch.equal(ext_buf[:2, :2], torch.full((2, 2), 123.0, dtype=torch.bfloat16))
        before_apply_dflash_verify_logits_adjustments()
        assert torch.equal(
            ext_buf[:2, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16)
        )
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()

    # 3. Eager TARGET_VERIFY + Sparse materialization (both real GPU kernel if present & CPU mock).
    mask_cpu = torch.zeros((2, 2), dtype=torch.int32)
    mask_cpu[:, 0] = 0b11  # tokens 0 and 1 active
    spec_pkg = types.ModuleType("sglang.srt.speculative")
    spec_utils_mod = types.ModuleType("sglang.srt.speculative.spec_utils")
    spec_utils_mod.generate_token_bitmask = lambda _reqs, _t0, _t1, _v: (mask_cpu, "stub_grammar")
    spec_utils_mod.GrammarMask = lambda g, m: SimpleNamespace(grammar=g, mask=m)
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative", spec_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_utils", spec_utils_mod)

    sparse_calls: list[bool] = []
    monkeypatch.setattr(vp, "ensure_extension_loaded", lambda: True)
    monkeypatch.setattr(vp, "select_sparse_vocab_proj", lambda *_a, **_k: True)

    def _mock_sparse_bf16(h, w, m, out=None):
        sparse_calls.append(True)
        out.copy_(torch.mm(h, w.T))
        active = ((m[:, 0].unsqueeze(1) >> torch.arange(64, device=m.device)) & 1).bool()
        out.masked_fill_(~active, float("-inf"))
        return out

    monkeypatch.setattr(vp, "sparse_vocab_bf16_lm_head", _mock_sparse_bf16)

    _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
    try:
        ext_buf.fill_(123.0)

        def _eager_verify(_tp, **_kw):
            out_e = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
            assert torch.equal(out_e[:, :2], torch.full((2, 2), 123.0, dtype=torch.bfloat16))
            return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=out_e))

        around_tp_worker_forward_batch_generation(_eager_verify, target_tp, is_verify=True)
        gm = around_build_grammar_vocab_mask(
            lambda *_a, **_k: None,
            reqs=[],
            tree=SimpleNamespace(resolve=lambda: (None, None)),
            sampling_info=SimpleNamespace(vocab_size=64, grammar_mask="stale"),
            device=torch.device("cpu"),
        )
        assert gm.grammar == "stub_grammar"
        assert _VERIFY_TLS.pending is not None and _VERIFY_TLS.pending["use_sparse"] is True
        before_dflash_accept_block()
        assert len(sparse_calls) == 1
        assert torch.equal(
            ext_buf[:2, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16)
        )
        assert torch.all(torch.isneginf(ext_buf[:2, 2:]))
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()

    # 4. Verify register_hooks registers capture_decode_graph + TpModelWorker AROUND hooks and
    # DFlashWorkerV2 guard does not double-push _STEP_TLS.stack when wrapped twice.
    registered: list[tuple[str, object, str]] = []

    class _FakeHR:
        @staticmethod
        def register(path, fn, htype):
            registered.append((path, fn, htype))

    class _FakeHT:
        AROUND = "AROUND"
        BEFORE = "BEFORE"
        AFTER = "AFTER"

    register_hooks(_FakeHR, _FakeHT)
    by_path = {p: (fn, ht) for p, fn, ht in registered}
    assert by_path[
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup.capture_decode_graph"
    ][1] == "AROUND"
    assert by_path["sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation"][1] == "AROUND"
    step_fn = by_path[
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation"
    ][0]
    from sglang_sm89.coupled_grammar import around_dflash_forward_batch_generation

    depths: list[int] = []
    around_dflash_forward_batch_generation(
        lambda w, _b: step_fn(lambda _w, _bb: depths.append(len(_STEP_TLS.stack)), w, _b),
        dflash_w,
        SimpleNamespace(),
    )
    assert depths == [1]


def test_max_sampled_grammar_bs_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS skips sampled bs>cap before fill_vocab_mask."""
    from types import SimpleNamespace
    from sglang_sm89.coupled_grammar import (
        _STEP_TLS,
        apply_coupled_conditional_resampling,
        around_grammar_tree_from_linear_chain,
    )

    class _CountingGrammar:
        def __init__(self) -> None:
            self.fill_calls = 0

        def is_terminated(self) -> bool:
            return False

        def fill_vocab_mask(self, bitmask: torch.Tensor, row_idx: int) -> None:
            self.fill_calls += 1
            bitmask[row_idx].zero_()
            bitmask[row_idx, 0] = 0b10  # token 1 only

        def accept_token(self, _tok: int) -> None:
            pass

        def rollback(self, _n: int) -> None:
            pass

    bs = 8
    grammars = [_CountingGrammar() for _ in range(bs)]
    reqs = [SimpleNamespace(grammar=g) for g in grammars]
    draft = torch.full((bs, 4), 2, dtype=torch.int64)
    cand = torch.tensor([[[1, 2]]], dtype=torch.int64).repeat(bs, 3, 1)
    q = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32).repeat(bs, 3, 1)

    # Cap at 4: sampled batch bs=8 skips cleanly before fill_vocab_mask.
    monkeypatch.setenv("SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS", "4")
    d_c, c_c, q_c = apply_coupled_conditional_resampling(
        reqs=reqs,
        draft_cpu=draft.clone(),
        cand_cpu=cand.clone(),
        q_cpu=q.clone(),
        greedy_flags=[False] * bs,
        vocab_size=64,
    )
    assert (d_c, c_c, q_c) == (False, False, False)
    assert sum(g.fill_calls for g in grammars) == 0

    # Also verify hook bails out before D2H copy / fill_vocab_mask when sampled bs > cap.
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=64))),
        _draft_sampler=None,
        _selector_sample=(cand.clone(), q.clone()),
    )
    batch_sampled = SimpleNamespace(
        has_grammar=True,
        reqs=reqs,
        sampling_info=SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.ones(bs),
            top_ks=torch.full((bs,), 2, dtype=torch.int32),
        ),
    )
    verify_ids = draft.clone()
    _STEP_TLS.stack.append((worker, batch_sampled, None))
    try:
        around_grammar_tree_from_linear_chain(lambda _c, v: v, object, verify_ids)
    finally:
        _STEP_TLS.stack.pop()
    assert sum(g.fill_calls for g in grammars) == 0
    assert torch.equal(verify_ids, draft)

    # All-greedy batch at bs=8 still runs even with SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS=4.
    d_g, _c_g, _q_g = apply_coupled_conditional_resampling(
        reqs=reqs,
        draft_cpu=draft.clone(),
        cand_cpu=None,
        q_cpu=None,
        greedy_flags=[True] * bs,
        vocab_size=64,
    )
    assert d_g is True
    assert sum(g.fill_calls for g in grammars) > 0

    # Default "0" (unlimited) runs bs=8 sampled cleanly.
    monkeypatch.delenv("SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS", raising=False)
    for g in grammars:
        g.fill_calls = 0
    d_u, _c_u, q_u = apply_coupled_conditional_resampling(
        reqs=reqs,
        draft_cpu=draft.clone(),
        cand_cpu=cand.clone(),
        q_cpu=q.clone(),
        greedy_flags=[False] * bs,
        vocab_size=64,
    )
    assert d_u is True and q_u is True
    assert sum(g.fill_calls for g in grammars) > 0


def test_codex_p1_dspark_capture_and_replay_computes_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSPARK (is_dflash_family()=True, is_dflash()=False) capture + replay must compute [2, 3]."""
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        clear_target_verify_tls,
    )

    clear_target_verify_tls()
    lp, model, lm_head, _w, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    dspark_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(
            is_dflash_family=lambda: True, is_dflash=lambda: False, name="DSPARK"
        ),
        model=model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        num_tokens_per_req=8,
    )
    dspark_tp = SimpleNamespace(model_runner=dspark_runner)

    def _dspark_capture(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            out_cap = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
            assert torch.equal(
                out_cap[:, :2], torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16)
            )
            assert not torch.equal(out_cap[:, :2], torch.full((2, 2), 123.0, dtype=torch.bfloat16))
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_dspark_capture, dspark_runner)
    assert getattr(lp, "_sm89_graph_verify_captured", False) is False
    assert not hasattr(lp, "_sm89_graph_hidden_arena")

    def _dspark_replay_fwd(_tp, **_kw):
        out_run = around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
        return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=out_run))

    res = around_tp_worker_forward_batch_generation(_dspark_replay_fwd, dspark_tp, is_verify=True)
    assert torch.equal(
        res.logits_output.next_token_logits[:, :2],
        torch.tensor([[2.0, 3.0], [2.0, 3.0]], dtype=torch.bfloat16),
    )
    assert torch.equal(ext_buf[:, :2], torch.full((4, 2), 123.0, dtype=torch.bfloat16))
    assert getattr(lp, "_sm89_graph_verify_captured", False) is False
    assert _VERIFY_TLS.pending is None


def test_codex_p2_large_capture_batch_bs24_draft8_192_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2: bs=24 x draft=8 (192 rows) pre-allocates >=192 rows & materializes [192, V] w/o buffer."""
    import sys
    import types
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS
    from sglang_sm89.vocab_projection import (
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        clear_target_verify_tls,
        materialize_deferred_target_logits,
    )

    # Subcase A: real get_batch_sizes_to_capture path returning [1, 2, 4, 8, 16, 24]
    clear_target_verify_tls()
    lp, model, lm_head, weight, _h2, _ext, meta_base, orig_fn = _make_23_fixture()
    h192 = torch.zeros((192, 8), dtype=torch.bfloat16)
    h192[:, 0] = 1.0
    h192[:, 1] = 1.0
    meta_no_buf = SimpleNamespace(
        forward_mode=meta_base.forward_mode,
        extend_return_logprob=False,
        next_token_logits_buffer=None,
    )

    base_runner_mod = types.ModuleType(
        "sglang.srt.model_executor.runner.base_cuda_graph_runner"
    )
    seen_widths: list[int] = []

    def _fake_get_bs(_mr, captured_req_width=None):
        seen_widths.append(int(captured_req_width))
        return [1, 2, 4, 8, 16, 24], 24

    base_runner_mod.get_batch_sizes_to_capture = _fake_get_bs
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor", types.ModuleType("sglang.srt.model_executor"))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.runner", types.ModuleType("sglang.srt.model_executor.runner"))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.runner.base_cuda_graph_runner",
        base_runner_mod,
    )

    runner_a = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_dflash=lambda: True, name="DFLASH"),
        model=model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        decode_num_tokens_per_req=lambda: 8,
    )
    captured_logits_slots: list[torch.Tensor] = []

    def _capture_192(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            slot = around_target_get_logits(
                orig_fn, lp, h192, lm_head, meta_no_buf, use_logits_buffer=False
            )
            slot.fill_(123.0)
            captured_logits_slots.append(slot)
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_capture_192, runner_a)
    assert seen_widths == [8]
    assert lp._sm89_graph_hidden_arena.shape[0] >= 192
    assert lp._sm89_graph_logits_arena.shape[0] >= 192
    assert lp._sm89_graph_verify_captured is True

    tp_a = SimpleNamespace(model_runner=runner_a)
    dflash_a = SimpleNamespace(_target_worker=tp_a, _target_logits_processor=lp)
    _STEP_TLS.stack.append((dflash_a, SimpleNamespace(), None))
    try:
        def _replay_192(_tp, **_kw):
            lp._sm89_graph_hidden_arena[:192].copy_(h192)
            return SimpleNamespace(
                logits_output=SimpleNamespace(next_token_logits=captured_logits_slots[0])
            )

        around_tp_worker_forward_batch_generation(_replay_192, tp_a, is_verify=True)
        materialize_deferred_target_logits()
        expected_192 = h192 @ weight.T
        assert expected_192.shape == (192, 64)
        assert torch.equal(captured_logits_slots[0], expected_192)
        assert torch.equal(
            captured_logits_slots[0][:, :2],
            torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16).expand(192, 2),
        )
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()

    # Subcase B: lightweight fallback mock without get_batch_sizes_to_capture
    def _raise_bs(*_a, **_k):
        raise RuntimeError("mock unavailable")

    monkeypatch.setattr(base_runner_mod, "get_batch_sizes_to_capture", _raise_bs)
    lp_b, model_b, lm_head_b, weight_b, _, _, _, orig_fn_b = _make_23_fixture()
    runner_b = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_dflash=lambda: True, name="DFLASH"),
        model=model_b,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        server_args=SimpleNamespace(cuda_graph_max_bs_decode=24, speculative_num_draft_tokens=8),
    )
    slots_b: list[torch.Tensor] = []

    def _capture_192_b(_mr):
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            slot = around_target_get_logits(
                orig_fn_b, lp_b, h192, lm_head_b, meta_no_buf, use_logits_buffer=False
            )
            slot.fill_(123.0)
            slots_b.append(slot)
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_capture_192_b, runner_b)
    assert lp_b._sm89_graph_hidden_arena.shape[0] >= 192
    assert lp_b._sm89_graph_logits_arena.shape[0] >= 192

    tp_b = SimpleNamespace(model_runner=runner_b)
    dflash_b = SimpleNamespace(_target_worker=tp_b, _target_logits_processor=lp_b)
    _STEP_TLS.stack.append((dflash_b, SimpleNamespace(), None))
    try:
        def _replay_192_b(_tp, **_kw):
            lp_b._sm89_graph_hidden_arena[:192].copy_(h192)
            return SimpleNamespace(
                logits_output=SimpleNamespace(next_token_logits=slots_b[0])
            )

        around_tp_worker_forward_batch_generation(_replay_192_b, tp_b, is_verify=True)
        materialize_deferred_target_logits()
        assert torch.equal(slots_b[0], h192 @ weight_b.T)
    finally:
        _STEP_TLS.stack.pop()
        clear_target_verify_tls()


def test_codex_p1_graph16_then_eager24_then_graph16_preserves_captured_arena(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graph 16 -> Eager 24 -> Graph 16 (and Eager 4 -> Graph 16) preserves captured arena pointer."""
    import sys
    import types
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS
    from sglang_sm89.vocab_projection import (
        _VERIFY_TLS,
        around_build_grammar_vocab_mask,
        around_capture_decode_graph,
        around_target_get_logits,
        around_tp_worker_forward_batch_generation,
        clear_target_verify_tls,
        materialize_deferred_target_logits,
    )

    clear_target_verify_tls()
    lp, model, lm_head, weight, _h2, _ext, meta_base, orig_fn = _make_23_fixture()
    weight.zero_()
    weight[0, 0] = 1.0
    weight[1, 1] = 1.0

    meta_no_buf = SimpleNamespace(
        forward_mode=meta_base.forward_mode,
        extend_return_logprob=False,
        next_token_logits_buffer=None,
    )
    runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_dflash=lambda: True, name="DFLASH"),
        model=model,
        model_config=SimpleNamespace(vocab_size=64, hidden_size=8),
        server_args=SimpleNamespace(cuda_graph_max_bs_decode=16, speculative_num_draft_tokens=8),
        decode_num_tokens_per_req=lambda: 8,
    )
    tp_w = SimpleNamespace(model_runner=runner)
    dflash_w = SimpleNamespace(_target_worker=tp_w, _target_logits_processor=lp)

    def _make_h(rows: int, a: float, b: float) -> torch.Tensor:
        h = torch.zeros((rows, 8), dtype=torch.bfloat16)
        h[:, 0] = a
        h[:, 1] = b
        return h

    # Warmup (non-capturing) + CUDA Graph capture for bs=16 (128 rows).
    h_warm = _make_h(128, 5.0, 7.0)
    h_cap_init = _make_h(128, 0.0, 0.0)
    captured_logits_slots: list[torch.Tensor] = []

    def _capture_16(_mr):
        around_target_get_logits(orig_fn, lp, h_warm, lm_head, meta_no_buf, use_logits_buffer=False)
        assert getattr(lp, "_sm89_graph_verify_captured", False) is False
        monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: True)
        try:
            slot = around_target_get_logits(
                orig_fn, lp, h_cap_init, lm_head, meta_no_buf, use_logits_buffer=False
            )
            slot.fill_(123.0)
            captured_logits_slots.append(slot)
        finally:
            monkeypatch.setattr(vp, "_is_cuda_capturing", lambda _dev: False)

    around_capture_decode_graph(_capture_16, runner)
    assert lp._sm89_graph_verify_captured is True
    captured_hidden_obj = lp._sm89_graph_hidden_arena
    captured_hidden_ptr = captured_hidden_obj.data_ptr()
    assert captured_hidden_obj.shape[0] == 128

    # Setup sparse mock helper for step-3 verification.
    mask_128 = torch.zeros((128, 2), dtype=torch.int32)
    mask_128[:, 0] = 0b11
    spec_pkg = types.ModuleType("sglang.srt.speculative")
    spec_utils_mod = types.ModuleType("sglang.srt.speculative.spec_utils")
    spec_utils_mod.generate_token_bitmask = lambda _reqs, _t0, _t1, _v: (mask_128, "stub_g")
    spec_utils_mod.GrammarMask = lambda g, m: SimpleNamespace(grammar=g, mask=m)
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative", spec_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_utils", spec_utils_mod)

    sparse_calls: list[int] = []
    monkeypatch.setattr(vp, "ensure_extension_loaded", lambda: True)
    monkeypatch.setattr(vp, "select_sparse_vocab_proj", lambda *_a, **_k: True)

    def _mock_sparse_bf16(h, w, m, out=None):
        sparse_calls.append(int(h.shape[0]))
        out.copy_(torch.mm(h, w.T))
        active = ((m[:, 0].unsqueeze(1) >> torch.arange(64, device=m.device)) & 1).bool()
        out.masked_fill_(~active, float("-inf"))
        return out

    monkeypatch.setattr(vp, "sparse_vocab_bf16_lm_head", _mock_sparse_bf16)

    def _run_graph16_replay(use_sparse: bool) -> None:
        h_graph = _make_h(128, 2.0, 3.0)
        captured_logits_slots[0].fill_(123.0)
        _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
        try:
            def _replay_fn(_tp, **_kw):
                # Graph replay writes straight into the captured tensor pointer!
                captured_hidden_obj[:128].copy_(h_graph)
                return SimpleNamespace(
                    can_run_cuda_graph=True,
                    logits_output=SimpleNamespace(next_token_logits=captured_logits_slots[0]),
                )

            around_tp_worker_forward_batch_generation(_replay_fn, tp_w, is_verify=True)
            if use_sparse:
                around_build_grammar_vocab_mask(
                    lambda *_a, **_k: None,
                    reqs=[],
                    tree=SimpleNamespace(resolve=lambda: (None, None)),
                    sampling_info=SimpleNamespace(vocab_size=64, grammar_mask=None),
                    device=torch.device("cpu"),
                )
            materialize_deferred_target_logits()
            assert captured_logits_slots[0].dtype == torch.float32
            assert torch.equal(
                captured_logits_slots[0][:, :2],
                torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16).expand(128, 2),
            )
            if use_sparse:
                assert torch.all(torch.isneginf(captured_logits_slots[0][:, 2:]))
        finally:
            _STEP_TLS.stack.pop()
            clear_target_verify_tls()

    def _run_eager(rows: int, a: float, b: float) -> None:
        h_e = _make_h(rows, a, b)
        _STEP_TLS.stack.append((dflash_w, SimpleNamespace(), None))
        try:
            out_holder: list[torch.Tensor] = []

            def _eager_fn(_tp, **_kw):
                slot = around_target_get_logits(
                    orig_fn, lp, h_e, lm_head, meta_no_buf, use_logits_buffer=False
                )
                slot.fill_(123.0)
                out_holder.append(slot)
                return SimpleNamespace(
                    can_run_cuda_graph=False,
                    logits_output=SimpleNamespace(next_token_logits=slot),
                )

            around_tp_worker_forward_batch_generation(_eager_fn, tp_w, is_verify=True)
            assert getattr(lp, "_sm89_step_eager_hidden", None) is None
            assert _VERIFY_TLS.pending is not None
            materialize_deferred_target_logits()
            assert torch.equal(
                out_holder[0][:, :2],
                torch.tensor([[a, b]], dtype=torch.bfloat16).expand(rows, 2),
            )
        finally:
            _STEP_TLS.stack.pop()
            clear_target_verify_tls()

    # Sequence: Graph 16 -> Eager 24 (192 rows, [9, 11]) -> Graph 16 (dense & sparse -> [2, 3])
    _run_graph16_replay(use_sparse=False)
    _run_eager(192, 9.0, 11.0)
    assert lp._sm89_eager_hidden_arena.shape[0] >= 192
    assert lp._sm89_graph_hidden_arena is captured_hidden_obj
    assert lp._sm89_graph_hidden_arena.data_ptr() == captured_hidden_ptr
    _run_graph16_replay(use_sparse=False)
    _run_graph16_replay(use_sparse=True)
    assert sparse_calls == [128]
    assert lp._sm89_graph_hidden_arena.data_ptr() == captured_hidden_ptr

    # Sequence: Eager 4 (32 rows, [5, 7]) -> Graph 16 ([2, 3])
    _run_eager(32, 5.0, 7.0)
    _run_graph16_replay(use_sparse=False)
    assert lp._sm89_graph_hidden_arena.data_ptr() == captured_hidden_ptr


def test_redundant_grammar_mask_apply_skip_and_custom_lp_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip GrammarMask.apply when sparse kernel masked, preserve penalties, fallback on custom LP."""
    import sys
    import types
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS

    lp, model, lm_head, weight, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    tp_w = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    dflash_w = SimpleNamespace(_target_worker=tp_w, _target_logits_processor=lp)
    mask_cpu = torch.zeros((2, 2), dtype=torch.int32)
    mask_cpu[:, 0] = 0b11

    class _CountingGrammar:
        def __init__(self) -> None:
            self.apply_calls = 0

        def apply_vocab_mask(self, *, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
            self.apply_calls += 1
            active = ((vocab_mask[:, 0].unsqueeze(1) >> torch.arange(64, device=logits.device)) & 1).bool()
            logits.masked_fill_(~active, float("-inf"))

    def _run_case(*, use_sparse: bool, has_custom_lp: bool, main_facts_custom: bool = False, copy_logits: bool = False):
        g = _CountingGrammar()
        spec_pkg = types.ModuleType("sglang.srt.speculative")
        spec_utils_mod = types.ModuleType("sglang.srt.speculative.spec_utils")
        spec_utils_mod.generate_token_bitmask = lambda _reqs, _t0, _t1, _v: (mask_cpu, g)
        spec_utils_mod.GrammarMask = lambda gr, m: SimpleNamespace(
            grammar=gr, vocab_mask=m, apply=lambda lg: gr.apply_vocab_mask(logits=lg, vocab_mask=m)
        )
        monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
        monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
        monkeypatch.setitem(sys.modules, "sglang.srt.speculative", spec_pkg)
        monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_utils", spec_utils_mod)
        monkeypatch.setattr(vp, "ensure_extension_loaded", lambda: True)
        monkeypatch.setattr(vp, "select_sparse_vocab_proj", lambda *_a, **_k: use_sparse)

        def _mock_sparse(h, w, m, out=None):
            out.copy_((h @ w.T).float())
            active = ((m[:, 0].unsqueeze(1) >> torch.arange(64, device=m.device)) & 1).bool()
            out.masked_fill_(~active, float("-inf"))
            return out

        monkeypatch.setattr(vp, "sparse_vocab_bf16_lm_head", _mock_sparse)
        vp.clear_target_verify_tls()
        ext_buf.fill_(123.0)
        _STEP_TLS.stack.append((dflash_w, SimpleNamespace(has_grammar=True), None))
        try:
            def _eager(_tp, **_kw):
                out = vp.around_target_get_logits(orig_fn, lp, hidden, lm_head, meta)
                return SimpleNamespace(can_run_cuda_graph=False, logits_output=SimpleNamespace(next_token_logits=out))

            res = vp.around_tp_worker_forward_batch_generation(_eager, tp_w, is_verify=True)
            s_info = SimpleNamespace(
                vocab_size=64,
                grammar_mask="stale",
                has_custom_logit_processor=has_custom_lp,
                facts=SimpleNamespace(custom_logit_processor=main_facts_custom),
            )
            gm = vp.around_build_grammar_vocab_mask(
                lambda *_a, **_k: None,
                reqs=[],
                tree=SimpleNamespace(resolve=lambda: (None, None)),
                sampling_info=s_info,
                device=torch.device("cpu"),
            )
            vp.before_apply_dflash_verify_logits_adjustments()
            logits = res.logits_output.next_token_logits
            # Apply finite penalty & small FP32 bias before grammar_mask.apply
            penalty = torch.full((64,), -0.25, dtype=torch.float32)
            penalty[1] = 0.01
            logits.add_(penalty)
            target_logits = logits.clone() if copy_logits else logits
            gm.apply(target_logits)
            return g.apply_calls, target_logits
        finally:
            _STEP_TLS.stack.pop()
            vp.clear_target_verify_tls()

    # 1. Sparse + no custom LP -> apply_vocab_mask skipped, -inf preserved across finite penalty!
    calls, lg = _run_case(use_sparse=True, has_custom_lp=False)
    assert calls == 0
    assert torch.all(torch.isneginf(lg[:, 2:]))
    torch.testing.assert_close(lg[:, :2], torch.tensor([[1.75, 3.01], [1.75, 3.01]]))

    # 2. Custom logit processor (0.5.23 flag) -> must NOT skip apply_vocab_mask.
    calls_c1, _ = _run_case(use_sparse=True, has_custom_lp=True)
    assert calls_c1 == 1

    # 3. Custom logit processor (main facts flag) -> must NOT skip apply_vocab_mask.
    calls_c2, _ = _run_case(use_sparse=True, has_custom_lp=False, main_facts_custom=True)
    assert calls_c2 == 1

    # 4. Dense fallback -> must NOT skip apply_vocab_mask.
    calls_d, lg_d = _run_case(use_sparse=False, has_custom_lp=False)
    assert calls_d == 1
    assert torch.all(torch.isneginf(lg_d[:, 2:]))

    # 5. Different tensor (e.g. watermark copy) -> self-checking wrapper falls back to apply_vocab_mask.
    calls_w, _ = _run_case(use_sparse=True, has_custom_lp=False, copy_logits=True)
    assert calls_w == 1


def test_eager_non_grammar_bypasses_deferral_unless_fp8_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager non-grammar steps bypass deferral when FP8 verify head is disabled."""
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import _STEP_TLS

    lp, model, lm_head, weight, hidden, ext_buf, meta, orig_fn = _make_23_fixture()
    tp_w = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    dflash_w = SimpleNamespace(_target_worker=tp_w, _target_logits_processor=lp)
    orig_calls: list[int] = []

    def _counting_orig(_self, h, lm_h, _meta, embedding_bias=None, use_logits_buffer=True):
        orig_calls.append(1)
        return (h @ lm_h.weight.T).float()

    monkeypatch.delenv("SGLANG_SM89_FP8_VERIFY_HEAD", raising=False)
    for batch_obj in (
        SimpleNamespace(has_grammar=False),
        SimpleNamespace(sampling_info=SimpleNamespace(facts=SimpleNamespace(grammar=False))),
    ):
        vp.clear_target_verify_tls()
        _STEP_TLS.stack.append((dflash_w, batch_obj, None))
        try:
            def _eager(_tp, **_kw):
                out = vp.around_target_get_logits(_counting_orig, lp, hidden, lm_head, meta)
                return SimpleNamespace(can_run_cuda_graph=False, logits_output=SimpleNamespace(next_token_logits=out))

            res = vp.around_tp_worker_forward_batch_generation(_eager, tp_w, is_verify=True)
            assert vp._VERIFY_TLS.pending is None
            assert torch.allclose(res.logits_output.next_token_logits, (hidden @ weight.T).float())
        finally:
            _STEP_TLS.stack.pop()
            vp.clear_target_verify_tls()
    assert len(orig_calls) == 2

    # When SGLANG_SM89_FP8_VERIFY_HEAD=1, eager non-grammar still defers.
    monkeypatch.setenv("SGLANG_SM89_FP8_VERIFY_HEAD", "1")
    monkeypatch.setattr(vp, "_get_fp8_verify_bundle", lambda _lp, _w: None)
    _STEP_TLS.stack.append((dflash_w, SimpleNamespace(has_grammar=False), None))
    try:
        def _eager_fp8(_tp, **_kw):
            out = vp.around_target_get_logits(_counting_orig, lp, hidden, lm_head, meta)
            return SimpleNamespace(can_run_cuda_graph=False, logits_output=SimpleNamespace(next_token_logits=out))

        vp.around_tp_worker_forward_batch_generation(_eager_fp8, tp_w, is_verify=True)
        assert vp._VERIFY_TLS.pending is not None
    finally:
        _STEP_TLS.stack.pop()
        vp.clear_target_verify_tls()


@pytest.mark.parametrize("min_survival", [0.0, 0.25, 0.6])
@pytest.mark.parametrize("sam_graft", [False, True])
def test_bitmask_cache_exact_parity_with_su_generate_token_bitmask_and_rollback(
    monkeypatch: pytest.MonkeyPatch, min_survival: float, sam_graft: bool
) -> None:
    """Bitmask cache + tail completion matches SGLang su.generate_token_bitmask bit-for-bit."""
    import sys
    import types
    import sglang_sm89.vocab_projection as vp
    from sglang_sm89.coupled_grammar import (
        _STEP_TLS,
        after_draft_runner_forward,
        around_dflash_forward_batch_generation,
        around_grammar_tree_from_linear_chain,
        complete_cached_verify_bitmask,
    )

    vocab_size = 2051  # odd tail word (65 int32 words, 3 valid bits in word 64)
    block_size = 8
    words = (vocab_size + 31) // 32

    class _StatefulGrammar:
        def __init__(self, max_len: int, base_tok: int, *, init_hist: list[int] | None = None) -> None:
            self.max_len = max_len
            self.base_tok = base_tok
            self.history = list(init_hist or [])
            self.fill_calls = 0

        def is_terminated(self) -> bool:
            return len(self.history) >= self.max_len

        def allocate_vocab_mask(self, *, vocab_size: int, batch_size: int, device: str) -> torch.Tensor:
            return torch.full((batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32, device=device)

        def fill_vocab_mask(self, bitmask: torch.Tensor, row_idx: int) -> None:
            self.fill_calls += 1
            bitmask[row_idx].zero_()
            step = len(self.history)
            if step == 0:
                allowed = (self.base_tok,)  # forced single |V| == 1
            else:
                prev = self.history[-1]
                allowed = (
                    (self.base_tok + step) % vocab_size,
                    (self.base_tok + step + 3) % vocab_size,
                    (prev + 7) % vocab_size,
                    vocab_size - 1,  # highest valid bit in odd tail word
                )
            for tok in allowed:
                bitmask[row_idx, tok >> 5] |= 1 << (tok & 31)

        def accept_token(self, tok: int) -> None:
            self.history.append(int(tok))

        def rollback(self, n: int) -> None:
            assert n > 0
            del self.history[-n:]

    def _ref_generate_token_bitmask(reqs, next_tok, next_sib, draft_toks, v_size):
        alloc = None
        g_handle = None
        bs_r, chain_len = draft_toks.shape
        for i, req in enumerate(reqs):
            if req.grammar is None:
                continue
            if alloc is None:
                alloc = req.grammar.allocate_vocab_mask(
                    vocab_size=v_size, batch_size=draft_toks.numel(), device="cpu"
                )
            g_handle = req.grammar
            row_slice = alloc[i * chain_len : (i + 1) * chain_len]

            def dfs(curr: int, parent: int) -> None:
                if curr == 0:
                    ok = True
                else:
                    tok = int(draft_toks[i, curr].item())
                    ok = (tok < v_size) and ((int(row_slice[parent, tok // 32].item()) & (1 << (tok % 32))) != 0)
                if ok:
                    if curr != 0:
                        req.grammar.accept_token(int(draft_toks[i, curr].item()))
                    if not req.grammar.is_terminated():
                        req.grammar.fill_vocab_mask(row_slice, curr)
                        nxt = int(next_tok[i, curr].item())
                        if nxt != -1:
                            dfs(nxt, curr)
                    if curr != 0:
                        req.grammar.rollback(1)

            dfs(0, -1)
        return alloc, g_handle

    # Mixed batch of 4 reqs: full live, early-terminating, already-terminated, and no grammar.
    g0 = _StatefulGrammar(max_len=16, base_tok=10)
    g1 = _StatefulGrammar(max_len=4, base_tok=40)
    g2 = _StatefulGrammar(max_len=2, base_tok=80, init_hist=[80, 81])
    reqs = [
        SimpleNamespace(rid="r0", grammar=g0, origin_input_ids=[1, 10, 11, 14, 21, 28, 35, 42], output_ids=[]),
        SimpleNamespace(rid="r1", grammar=g1, origin_input_ids=[2, 40, 41, 44], output_ids=[]),
        SimpleNamespace(rid="r2", grammar=g2, origin_input_ids=[3, 80, 81], output_ids=[]),
        SimpleNamespace(rid="r3", grammar=None, origin_input_ids=[4, 5, 6], output_ids=[]),
    ]
    bs = len(reqs)
    torch.manual_seed(42)
    verify_ids = torch.tensor(
        [
            [1, 10, 11, 999, 13, 14, 15, 16],
            [2, 40, 999, 42, 43, 44, 45, 46],
            [3, 80, 81, 82, 83, 84, 85, 86],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=torch.int64,
    )
    cand = torch.tensor([[[10, 11, 14, 999]]]).repeat(bs, block_size - 1, 1)
    q = torch.tensor([[[0.25, 0.25, 0.25, 0.25]]]).repeat(bs, block_size - 1, 1)
    q[0, 2:, :] = torch.tensor([0.2, 0.2, 0.2, 0.4])  # low max_q for SAM graft path

    class _DummyRunner:
        def forward(self):
            return SimpleNamespace(can_run_graph=False)

    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=vocab_size))),
        draft_model_runner=_DummyRunner(),
        _draft_sampler=None,
        _selector_sample=(cand, q),
    )
    batch = SimpleNamespace(
        has_grammar=True,
        reqs=reqs,
        sampling_info=SimpleNamespace(
            vocab_size=vocab_size,
            is_all_greedy=False,
            temperatures=torch.tensor([0.0, 0.6, 0.6, 0.6]),
            top_ks=torch.tensor([4, 4, 4, 4]),
        ),
    )

    monkeypatch.setenv("SGLANG_SM89_GRAMMAR_MIN_SURVIVAL", str(min_survival))
    monkeypatch.setenv("SGLANG_SM89_SAM_GRAFT", "1" if sam_graft else "0")
    monkeypatch.setenv("SGLANG_SM89_BITMASK_CACHE", "1")

    next_tok = torch.full((bs, block_size), -1, dtype=torch.int64)
    next_tok[:, :-1] = torch.arange(1, block_size, dtype=torch.int64)
    next_sib = torch.full((bs, block_size), -1, dtype=torch.int64)
    tree_holder: list[Any] = []

    def _step(w, _b):
        res = w.draft_model_runner.forward()
        after_draft_runner_forward(res, w.draft_model_runner)
        t = around_grammar_tree_from_linear_chain(
            lambda _cls, v: SimpleNamespace(resolve=lambda: (next_tok, next_sib, v.clone())),
            object,
            verify_ids,
        )
        # Verify Badc rollback invariance immediately after Step B!
        assert g0.history == [] and g1.history == [] and g2.history == [80, 81]
        tree_holder.append(t)
        cached = complete_cached_verify_bitmask(reqs, t, vocab_size)
        assert cached is not None
        mask_cached, g_handle, _is_pin = cached
        # Verify Badc rollback invariance immediately after Step D!
        assert g0.history == [] and g1.history == [] and g2.history == [80, 81]
        return mask_cached, g_handle

    mask_cached, g_handle = around_dflash_forward_batch_generation(_step, worker, batch)
    assert g_handle is g2
    assert mask_cached.shape == (bs * block_size, words)

    # Without early-stop or SAM invalidation, g0 did 7 (Step B) + 1 (Step D) = 8 exact fills (zero redundancy!).
    if min_survival == 0.0 and not sam_graft:
        assert g0.fill_calls == block_size
        assert g1.fill_calls == 4  # terminated after 4 tokens, zero wasted fills
        assert g2.fill_calls == 0

    # Compare BIT-FOR-BIT against exact upstream su.generate_token_bitmask on the post-refinement verify_ids!
    ref_mask, ref_g = _ref_generate_token_bitmask(reqs, next_tok, next_sib, verify_ids, vocab_size)
    assert ref_g is g2
    assert torch.equal(mask_cached, ref_mask), "Bitmask cache diverged from su.generate_token_bitmask!"
    assert g0.history == [] and g1.history == [] and g2.history == [80, 81]
