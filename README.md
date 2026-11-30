# sglang-sm89

**Ada Lovelace (`sm_89`) acceleration plugin for SGLang (`v0.5.23` and upstream `main`)** (`v0.4.0`) — native `sm_89` CUDA/C++ kernels, a rotated-L2 live GPU Block-FP8 autotuner, and `HookRegistry` runtime overlays for `RTX 4090`, `RTX 4090 D 48GB`, `RTX 6000 Ada`, and `L40S`, requiring **zero modifications** to upstream SGLang source files.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

---

## Why `sglang-sm89` (`v0.4.0`)?

Modern hybrid linear-attention + GQA models (e.g., Qwen3.5 / Qwen3.8 Gated DeltaNet + GQA) paired with block-parallel speculative decoding (`DFLASH` / `DFlash2`) and CFG/JSON grammar enforcement (`xgrammar`) hit four Ada Lovelace (`sm_89`) bottlenecks out of the box:

1. **Missing `sm_89` Block-FP8 Triton GEMM Configs:** Stock SGLang `0.5.23` and upstream `main` ship no `[128, 128]` Block-FP8 Triton schedules for `RTX 4090 D` (`114` SMs) and sibling Ada cards, emitting fallback warnings at launch. `sglang-sm89` profiles shapes live on the target GPU with rotated `>= 384 MiB` L2-eviction pools and dense decode/verify `M` buckets (`<= 100 KiB` Ada shared-memory budget, stock boundary anchors) and symlinks those schedules into SGLang's loader path — zero static config JSONs shipped.
2. **Unquantized BF16 `DFlash2` Draft Path & `ReplaySSM` Compatibility:** Stock `DFLASH` keeps the 21 `DFlash2` draft linears and draft `lm_head` in BF16 (while `--speculative-draft-model-quantization w8a8_fp8` disables fused KV materialization), and SGLang `0.5.23` blocks `GDN` `ReplaySSM` under `DFLASH`, inflating `intermediate_ssm_state_cache` and cutting KV capacity by `4.5×`. `v0.4.0` auto-detects native upstream `main` GDN `ReplaySSM` (`#46185`) for zero-interference passthrough while still unlocking `v0.5.23`, and resolves both `sglang.kernels.ops.sampling.topk.radix_topk` (`main`) and `dflash._radix_topk` (`0.5.23`).
3. **Grammar-Blind Speculation, Duplicate Bitmask Generation & Dense FP32 Verify `lm_head`:** Grammar-unaware speculative drafting triggers cascade rejections, while dense `248,320`-vocab BF16→FP32 logits waste memory bandwidth on constrained decode steps. `v0.4.0` introduces:
   - **Direct-FP32 `sparse_vocab_proj_tile64` (`csrc/sparse_vocab_proj_sm89.cu`)**: writes BF16-rounded FP32 logits and `-INFINITY` directly into the target FP32 verify buffer (`-127.2 MiB/step` scratch/copy elimination at `M=64`), plus hybrid dense fallback (`M < 48` `cublasGemmEx`; `M >= 48` pre-allocated BF16 arena + SGLang fused `cast_to_float32_logits` with capture-time pre-warm), eager non-grammar deferral bypass, and redundant GPU `GrammarMask.apply` skipping when sparse projection already masked `-inf` (falling back automatically when custom logit processors are active).
   - **Zero-Redundancy Draft→Verify Bitmask Cache (`sglang_sm89/coupled_grammar.py`, `csrc/coupled_grammar_cpu.cpp`)**: caches Step-B `fill_vocab_mask` rows into a pinned buffer so Step-D fills only uncomputed tail rows overlapped with the 64-layer target forward pass, builds `GrammarTree.from_host` with cached topology (eliminating redundant GPU→CPU copy + event sync), and exposes optional survival-probability early-stop (`SGLANG_SM89_GRAMMAR_MIN_SURVIVAL`).
4. **Triton GDN `ReplaySSM` Verify Overhead (`csrc/wy_gdn_sm89.cu`):** `v0.4.0` compacts `wy_gdn_sm89.cu` with a staged `kRingChunk=8` `SharedScratch` union (`ring_k[8][132]` then `ring_d[8][65]`, `13,828 B` smem, `68` regs, `0` spills) + Ada `100 KiB` carveout (`7 CTAs/SM = 798 CTAs/wave >= 768` single wave at `B=8`) and 128-thread parallel ring-`d` loads, achieving **`1.000×–1.810×` across all 12 cold-DRAM 48-layer points (`B=1,4,8`, `wp=0,4,8,12`)** and raising `SGLANG_SM89_WY_GDN_MAX_BF16_TOKENS` from `32` to `96`.

---

## Key Components

| Component | Module / Kernel | Role |
|---|---|---|
| **Rotated-L2 Live GPU Block-FP8 Autotuner** | [`sglang_sm89/autotune_fp8.py`](sglang_sm89/autotune_fp8.py) | Standalone Triton benchmark & cache linker (`python3 -m sglang_sm89.autotune_fp8`) with `>= 384 MiB` rotated-L2 eviction, dense `M` buckets (`1..4096`), BF16 parity check, and stock boundary anchors (`<= 100 KiB` Ada SRAM). Zero static JSON files shipped. |
| **FP8 `DFlash2` Draft & Head** | [`sglang_sm89/draft_fp8.py`](sglang_sm89/draft_fp8.py) | Quantizes eligible `DFlash2` draft linears via `QuantizedLinear8` **after** fused-KV worker init and attaches `DraftHeadFP8` (compatible with both SGLang `0.5.23` `_radix_topk` and upstream `main` `radix_topk`). |
| **GDN `ReplaySSM` Pool Bridge** | [`sglang_sm89/gdn_pool_bridge.py`](sglang_sm89/gdn_pool_bridge.py) | Unlocks `GDN` `ReplaySSM BF16` under `DFLASH` on `v0.5.23` (`4.50×` KV capacity) and auto-detects native upstream `main` `#46185` `ReplaySSM` for clean passthrough. |
| **WY GDN `ReplaySSM` CUDA Kernel** | [`csrc/wy_gdn_sm89.cu`](csrc/wy_gdn_sm89.cu) + [`sglang_sm89/wy_gdn_verify.py`](sglang_sm89/wy_gdn_verify.py) | `sm_89` WY chunk-parallel forward-substitution kernel (`K=V=128`, `<8>`/`<16>` `kMaxSpec`, `uint4` XOR-swizzled `h0`, staged `kRingChunk=8` union, `68` regs, `13,828 B` smem, `7 CTAs/SM`, `0` spills, `SGLANG_SM89_WY_GDN_MAX_BF16_TOKENS=96`). |
| **Cached C++ Coupled Grammar Resampling** | [`csrc/coupled_grammar_cpu.cpp`](csrc/coupled_grammar_cpu.cpp) + [`sglang_sm89/coupled_grammar.py`](sglang_sm89/coupled_grammar.py) | Theorem 1C/1D overlap-safe `grammar_barrier()`, `\|V_valid\|==1` jump-forward, C++ `coupled_refine_step_with_survival_cpu`, pinned Step-B→Step-D bitmask cache, zero-D2H `GrammarTree.from_host`, and `try...finally: rollback()` invariance. |
| **Direct-FP32 `kTileV=64` Sparse & Hybrid Dense `lm_head`** | [`csrc/sparse_vocab_proj_sm89.cu`](csrc/sparse_vocab_proj_sm89.cu) + [`sglang_sm89/vocab_projection.py`](sglang_sm89/vocab_projection.py) | Strict `DFLASH` `_get_logits` with immutable `_sm89_graph_*` vs growable `_sm89_eager_*` arenas, direct-FP32 sparse projection (`-inf` + BF16-rounded FP32), hybrid dense fallback (`M<48` `cublasGemmEx`, `M>=48` BF16 arena + fused FP32 cast) with capture pre-warm, redundant `GrammarMask.apply` skip, and `0.5.23` + `main` (`adjust_verify_logits` / `_adjust_before_watermark`) hook support. |
| **Optional $O(1)$ SAM Tail Drafter** | [`sglang_sm89/sam_drafter.py`](sglang_sm89/sam_drafter.py) | Opt-in (`SGLANG_SM89_SAM_GRAFT=0`) Suffix Automaton prompt continuation grafting wired cleanly into the coupled grammar bitmask cache. |

---

## Supported GPUs & Profiles

All Compose profiles bind exclusively to loopback (`127.0.0.1:30000:30000`) — pair with an SSH tunnel or local reverse proxy for remote access.

| GPU | VRAM | SMs | TDP | Architecture Notes | Compose Profile |
|---|---:|---:|---:|---|---|
| **RTX 4090 D 48GB** | 48 GB | 114 | 300 W | `1,008 GB/s` GDDR6X, `294.2 TFLOPS` FP8; fits 27B-FP8 + DFlash2 + `160K–172K` FP8 KV | [`profiles/rtx4090d-48gb.yml`](profiles/rtx4090d-48gb.yml) |
| **RTX 6000 Ada / L40S** | 48 GB | 142 | 300–350 W | Higher SM count (`c=12`, `ctx=16384` profile) | [`profiles/rtx6000ada-48gb.yml`](profiles/rtx6000ada-48gb.yml) |
| **RTX 4090** | 24 GB | 128 | 450 W | Tuned for 9B–14B FP8 or 4-bit hybrid models inside 24 GB | [`profiles/rtx4090-24gb.yml`](profiles/rtx4090-24gb.yml) |

See [`docs/RTX_4090_6000_ARCHITECTURE.md`](docs/RTX_4090_6000_ARCHITECTURE.md), [`docs/THEORY_AND_PROOFS.md`](docs/THEORY_AND_PROOFS.md), and [`docs/ADA_AGENTIC_BENCHMARK.md`](docs/ADA_AGENTIC_BENCHMARK.md) for the hardware roofline comparison (`sm_89` vs `sm_120`), mathematical proofs, executable verification scripts in [`proofs/`](proofs/), and reproducible benchmark recipes.

---

## Quickstart

### 1. Build Docker Image & Generate Live FP8 Configs

```bash
docker build -t sglang-sm89:v0.4.0 .

# Profile your Ada GPU once into ~/.cache/sglang-sm89/fp8_configs (no static JSONs shipped)
docker run --rm --gpus all \
  -v ~/.cache/sglang-sm89/fp8_configs:/root/.cache/sglang-sm89/fp8_configs \
  sglang-sm89:v0.4.0 \
  python3 -m sglang_sm89.autotune_fp8 \
    --model Qwen/Qwen3.8-27B-FP8 \
    --cache-dir /root/.cache/sglang-sm89/fp8_configs

docker compose -f profiles/rtx4090d-48gb.yml up -d
```

### 2. Local / Container Wheel Install

Inside an SGLang `v0.5.23` or upstream `main` (`sm_89` CUDA) environment:

```bash
pip install --no-cache-dir --no-build-isolation .
python3 -m sglang_sm89.autotune_fp8 --model Qwen/Qwen3.8-27B-FP8
```

SGLang automatically discovers `sglang_sm89.plugin:register` via the `sglang.srt.plugins` / `sglang.plugins` entry points at server launch.

---

## Environment Toggles

| Variable | Default | Description |
|---|---:|---|
| `SGLANG_SM89_ENABLE` | `1` | Master plugin enable/disable (`0` disables all hooks) |
| `SGLANG_SM89_FP8_CONFIGS` | `1` | Link cached/autotuned Block-FP8 `[128, 128]` schedules on startup |
| `SGLANG_SM89_SYNTHESIZE_UNTUNED_FP8` | `0` | Opt-in conservative Ada SRAM-bounded fallback when no autotuned cache exists |
| `SGLANG_SM89_DFLASH_FP8` | `1` | Rowwise FP8 `DFlash2` draft linears + `DraftHeadFP8` |
| `SGLANG_SM89_REPLAYSSM` | `1` | Unlock GDN `ReplaySSM BF16` under `DFLASH` on `0.5.23` (auto-passthrough on `main` `#46185`) |
| `SGLANG_SM89_COUPLED_GRAMMAR` | `1` | Coupled grammar resampling + `\|V_valid\|==1` jump-forward (`coupled_refine_step_with_survival_cpu`) |
| `SGLANG_SM89_BITMASK_CACHE` | `1` | Reuse Step-B pinned bitmask rows in Step-D verify (only fills uncomputed tail rows) |
| `SGLANG_SM89_GRAMMAR_MIN_SURVIVAL` | `0.0` | Optional cumulative survival-probability early-stop threshold (`0.0` = disabled; benchmarked optimal) |
| `SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS` | `0` | Optional max batch size for sampled-batch coupled grammar (`0` = unlimited; benchmarked optimal vs `4`) |
| `SGLANG_SM89_SPARSE_PROJ` | `1` | Direct-FP32 `kTileV=64` sparse `lm_head`, hybrid dense fallback (`M<48` `cublasGemmEx`, `M>=48` BF16 arena + fused FP32 cast), eager non-grammar bypass, and redundant `GrammarMask.apply` skip |
| `SGLANG_SM89_WY_GDN` | `1` | Native `sm_89` WY GDN `ReplaySSM` verify CUDA kernel (`kRingChunk=8`, `7 CTAs/SM`) |
| `SGLANG_SM89_WY_GDN_MAX_BF16_TOKENS` | `96` | Adaptive BF16 crossover token limit (`<=96` covers `B=1..8, SL=6..12`, `1.000×–1.810×` cold-DRAM vs Triton) |
| `SGLANG_SM89_FP8_VERIFY_HEAD` | `0` | Opt-in rowwise FP8 target verify `lm_head` (`0` preserves exact BF16 logits) |
| `SGLANG_SM89_SAM_GRAFT` | `0` | Opt-in $O(1)$ Suffix Automaton tail draft grafting (`0` = disabled; benchmarked in `agentic_c8_sweep_v040_4090d.json`) |

---

## Measured Benchmarks (`v0.4.0`, `NVIDIA GeForce RTX 4090 D 48GB`, `300 W`, `Qwen/Qwen3.8-27B-FP8`)

All `v0.4.0` measurements below were recorded on `NVIDIA GeForce RTX 4090 D` (`sm_89`, `300.0 W` power limit) serving `Qwen/Qwen3.8-27B-FP8` (`017b9c7a`) + `z-lab/Qwen3.8-27B-DFlash2` (`50307d4c`, `draft=8`, `kv_cache_dtype=fp8_e4m3`, `context_length=8192`). All raw JSON artifacts — including historical `v0.3.x` and `2026-11-26` baseline artifacts — live in [`benchmarks/results/`](benchmarks/results/).

### 1. 5-Engine 12-Cell Agentic Tool-Calling Matrix ([`agentic_engine_matrix_v040_4090d.json`](benchmarks/results/agentic_engine_matrix_v040_4090d.json))

2-turn JSON tool-call → deterministic lookup → JSON final answer (`pairs=2`, `iterations=2`, `rounds=3`, `seed=1741`, identical `prompt_and_schema_sha256=f00241f7095c...` across all 5 engines, **`624/624 = 100.0%`** schema-valid & exact-match on each of the 4 SGLang arms and **`208/208 = 100.0%`** on historical `vLLM 0.34.0`). **`sglang-sm89 v0.4.0` sweeps 12/12 cells** against `vLLM 0.34.0`, Stock SGLang `v0.5.23`, and bare Upstream SGLang `main` (`bc9968e1`, native GDN ReplaySSM `#46185`), and **`sglang-sm89 v0.4.0` on `main` sweeps 12/12 cells** against bare `main`:

| `c` | `t` | Prefix Regime | `vLLM 0.34.0` (`vts`) | `Stock 0.5.23` (`vts`) | `Main bc9968e1` (`#46185`, `vts`) | `sm89 v0.4.0 (0.5.23)` (`vts` / `p95`) | `sm89 v0.4.0 (main)` (`vts` / `p95`) | `sm89_23` vs Stock | `sm89_23` vs Main | `sm89_main` vs Main | `sm89_23` vs vLLM |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `0.0` | `catalog_first` | `0.991` | `1.483` | `1.528` | **`1.829`** (`1142.8 ms`) | **`1.783`** (`1139.7 ms`) | **`+23.3%`** | **`+19.7%`** | **`+16.7%`** | **`1.85×`** |
| `c=1` | `0.0` | `volatile_first` | `0.623` | `0.890` | `0.874` | **`1.036`** (`1011.5 ms`) | **`1.044`** (`1010.0 ms`) | **`+16.4%`** | **`+18.5%`** | **`+19.5%`** | **`1.66×`** |
| `c=1` | `0.6` | `catalog_first` | `0.975` | `1.498` | `1.489` | **`2.005`** (`684.4 ms`) | **`2.017`** (`664.2 ms`) | **`+33.8%`** | **`+34.7%`** | **`+35.5%`** | **`2.06×`** |
| `c=1` | `0.6` | `volatile_first` | `0.607` | `0.878` | `0.879` | **`1.035`** (`1009.4 ms`) | **`1.030`** (`1008.8 ms`) | **`+17.9%`** | **`+17.7%`** | **`+17.2%`** | **`1.71×`** |
| `c=4` | `0.0` | `catalog_first` | `1.700` | `2.763` | `2.736` | **`3.037`** (`3165.4 ms`) | **`3.113`** (`3173.4 ms`) | **`+9.9%`** | **`+11.0%`** | **`+13.8%`** | **`1.79×`** |
| `c=4` | `0.0` | `volatile_first` | `0.719` | `1.167` | `1.177` | **`1.243`** (`3339.4 ms`) | **`1.253`** (`3287.8 ms`) | **`+6.5%`** | **`+5.6%`** | **`+6.5%`** | **`1.73×`** |
| `c=4` | `0.6` | `catalog_first` | `1.694` | `2.894` | `2.922` | **`3.494`** (`1843.1 ms`) | **`3.519`** (`1861.0 ms`) | **`+20.7%`** | **`+19.6%`** | **`+20.4%`** | **`2.06×`** |
| `c=4` | `0.6` | `volatile_first` | `0.717` | `1.165` | `1.178` | **`1.256`** (`3235.3 ms`) | **`1.250`** (`3294.5 ms`) | **`+7.8%`** | **`+6.6%`** | **`+6.1%`** | **`1.75×`** |
| `c=8` | `0.0` | `catalog_first` | `1.842` | `3.890` | `3.543` | **`4.332`** (`3080.2 ms`) | **`3.880`** (`3527.1 ms`) | **`+11.4%`** | **`+22.3%`** | **`+9.5%`** | **`2.35×`** |
| `c=8` | `0.0` | `volatile_first` | `0.740` | `1.254` | `1.255` | **`1.309`** (`6186.0 ms`) | **`1.305`** (`6258.4 ms`) | **`+4.4%`** | **`+4.3%`** | **`+4.0%`** | **`1.77×`** |
| `c=8` | `0.6` | `catalog_first` | `1.855` | `3.707` | `3.467` | **`4.325`** (`3064.2 ms`) | **`3.928`** (`3472.2 ms`) | **`+16.7%`** | **`+24.7%`** | **`+13.3%`** | **`2.33×`** |
| `c=8` | `0.6` | `volatile_first` | `0.737` | `1.256` | `1.250` | **`1.315`** (`6134.3 ms`) | **`1.305`** (`6256.9 ms`) | **`+4.7%`** | **`+5.2%`** | **`+4.4%`** | **`1.78×`** |

- **Warm-prefix (`subsequent_group`) throughput at `c=8, t=0.6, catalog_first`:** `1.948` (`vLLM`) → `8.622` (`Stock 0.5.23`) → `9.069` (`Main bc9968e1`) → **`12.572`** (`sm89 v0.4.0` on `0.5.23`, **`+45.8%`** vs Stock / **`6.45×`** vs vLLM) and **`13.287`** (`sm89 v0.4.0` on `main`, **`+46.5%`** vs bare `main` / **`6.82×`** vs vLLM).
- **`c=8, t=0.6` `volatile_first` p95 regression eliminated:** `10,865.1 ms` (`vLLM`) / `6,460.0 ms` (`Main`) / `6,433.1 ms` (`Stock`) → **`6,134.3 ms`** (`sm89 v0.4.0` on `0.5.23`, **`-4.6%`** vs Stock / **`-5.0%`** vs `Main`) and **`6,256.9 ms`** (`sm89 v0.4.0` on `main`).

### 2. `c=8, t=0.6` Coupled Grammar Policy Sweep ([`agentic_c8_sweep_v040_4090d.json`](benchmarks/results/agentic_c8_sweep_v040_4090d.json))

Validating the `v0.4.0` defaults (`SGLANG_SM89_MAX_SAMPLED_GRAMMAR_BS=0`, `SGLANG_SM89_GRAMMAR_MIN_SURVIVAL=0.0`, `SGLANG_SM89_SAM_GRAFT=0`, `64/64 = 100%` exact match per arm: `32/32` `catalog_first` + `32/32` `volatile_first`):

| Configuration | `catalog_first` `all_groups` (`vts`) | `catalog_first` `p50` / `p95` (`ms`) | `catalog_first` `subsequent_group` (`vts` / `p95`) | `volatile_first` `all_groups` (`vts` / `p50` / `p95`) |
|---|---:|---:|---:|---:|
| **`default` (`MAX_SAMPLED_BS=0`, `MIN_SURVIVAL=0.0`, `SAM=0`)** | **`4.284`** | **`1786.4`** / **`3193.2`** | **`12.181`** (**`661.1 ms`**) | `1.326` (`6007.2` / `6105.2 ms`) |
| `MIN_SURVIVAL=0.05` | `3.611` | `2123.3` / `3988.7` | `8.341` (`1342.1 ms`) | `1.345` (`5926.7` / `6025.9 ms`) |
| `MAX_SAMPLED_BS=4` | `3.146` | `2328.3` / `4604.1` | `6.279` (`1639.9 ms`) | `1.321` (`6030.5` / `6140.4 ms`) |
| `SAM_GRAFT=1` | `3.623` | `2031.8` / `3721.2` | `7.493` (`1183.7 ms`) | `1.346` (`5913.3` / `6006.3 ms`) |

With Step-B→Step-D bitmask reuse and direct-FP32 sparse projection, keeping `MAX_SAMPLED_GRAMMAR_BS=0` beats capping at `4` by **`+36.2%` `all_groups` (`+94.0%` `subsequent_group`, `2.48×` lower subsequent p95)** on `catalog_first` while also beating it on `volatile_first`.

### 3. Matched-Flag `A1 → sglang-sm89 v0.4.0 → A2` E2E A/B/A ([`e2e_aba_baseline_vs_sm89_v040_4090d.json`](benchmarks/results/e2e_aba_baseline_vs_sm89_v040_4090d.json))

All 3 arms run identical `max_total_num_tokens=159,931`, `DFlash2` FP8, `ReplaySSM`, and the 5 rotated-L2 RTX 4090 D Block-FP8 schedules (`100.0%` valid across all `12/12` cells in `A1`, `B`, and `A2`). Both greedy English regressions from `v0.3.3` (`-11.44%` at `c=1` and `-7.10%` at `c=8`) are eliminated (`c=1` **`+0.96%` vs control mean / `+0.42%` vs best**, `c=8` **`+1.78%` vs control mean / `+0.49%` vs best**, `ttft_p50=200.8 ms`):

| Concurrency | Temp | Workload | `A1` `tok/s` (`tasks/s`) | `sm89 v0.4.0` `tok/s` (`tasks/s`) | `A2` `tok/s` (`tasks/s`) | `B` vs Control Mean (`vs Best`) |
|---:|---:|---|---:|---:|---:|---:|
| `c=1` | `0.0` | English | `104.71` (`0.233`) | **`105.15`** (`0.222`) | `103.59` (`0.226`) | **`+0.96%`** (**`+0.42%`**) |
| `c=1` | `0.0` | `xgrammar` JSON* | `130.07` (`1.073`) | `116.63` (`1.003`)* | `131.67` (`1.128`) | `-10.88%` (`-11.42%`)* |
| `c=1` | `0.0` | SQL (exec) | `157.51` (`1.611`) | **`166.04`** (**`1.699`**) | `152.89` (`1.564`) | **`+6.98%`** (**`+5.42%`**) |
| `c=1` | `0.6` | English | `96.88` (`0.194`) | `93.99` (`0.194`) | `102.35` (`0.215`) | `-5.65%` (`-8.17%`) |
| `c=1` | `0.6` | `xgrammar` JSON | `120.36` (`0.973`) | **`124.94`** (**`1.113`**) | `120.43` (`1.056`) | **`+3.78%`** (**`+3.74%`**) |
| `c=1` | `0.6` | SQL (exec) | `146.42` (`1.365`) | **`148.78`** (**`1.381`**) | `149.05` (`1.377`) | **`+0.71%`** (`-0.18%`) |
| `c=8` | `0.0` | English | `545.69` (`1.115`) | **`562.57`** (**`1.166`**) | `559.82` (`1.151`) | **`+1.78%`** (**`+0.49%`**) |
| `c=8` | `0.0` | `xgrammar` JSON | `521.96` (`4.619`) | `487.58` (`4.258`) | `498.64` (`4.423`) | `-4.45%` (`-6.59%`) |
| `c=8` | `0.0` | SQL (exec) | `516.98` (`5.456`) | **`535.81`** (**`5.662`**) | `527.32` (`5.507`) | **`+2.62%`** (**`+1.61%`**) |
| `c=8` | `0.6` | English | `503.60` (`1.024`) | `504.13` (`1.001`) | `534.00` (`1.085`) | `-2.83%` (`-5.59%`) |
| `c=8` | `0.6` | `xgrammar` JSON | `570.36` (`4.981`) | `555.25` (`4.849`) | `545.18` (`4.835`) | `-0.45%` (`-2.65%`) |
| `c=8` | `0.6` | SQL (exec) | `538.06` (`5.269`) | `523.87` (**`5.536`**) | `540.29` (`5.457`) | `-2.84%` (`-3.04%` tok/s; **`+3.23%` `tasks/s`**) |

*\*Single-request `ttft_max=501.49 ms` one-off outlier on 1 of 4 short sequential requests (`ttft_p50=108.23 ms`, steady-state `per_stream_median=145.53 tok/s` vs `A2` `147.27 tok/s`). At `c=8, t=0.6` English, `per_stream_median_tok_s` was **`83.45 tok/s`** vs `A1`/`A2` `81.00 / 80.80 tok/s` (`+3.2%`), and `itl_p99` tied at `49.6 ms`.*

### 4. Cold-DRAM 48-Layer WY GDN `ReplaySSM` & Full-Vocab Direct-FP32 Gates

- **Cold-DRAM 48-Layer `wy_gdn_sm89` (`kRingChunk=8`, `68` regs, `13,828 B` smem, `7 CTAs/SM`, `0` spills) vs SGLang Triton ([`wy_gdn_cold_dram_v040_4090d.json`](benchmarks/results/wy_gdn_cold_dram_v040_4090d.json)):** Rotated across `48` distinct layer state buffers (`604 MiB`, BF16 checkpoints, all `B` batch slots active, `SL=8`) — **`1.000×–1.810×` across all `12/12` points (zero regressions)**:

| Shape | Ring Depth (`wp`) | SGLang Triton | `wy_gdn_sm89` (`v0.4.0`) | Speedup | 48-Layer Delta |
|---|---:|---:|---:|---:|---:|
| `B=1, SL=8` | `wp=0` | `38.91 us` | **`21.50 us`** | **`1.810×`** | `-0.836 ms` |
| `B=1, SL=8` | `wp=4` | `38.91 us` | **`23.55 us`** | **`1.652×`** | `-0.737 ms` |
| `B=1, SL=8` | `wp=8` | `38.91 us` | **`24.58 us`** | **`1.583×`** | `-0.688 ms` |
| `B=1, SL=8` | `wp=12` | `38.91 us` | **`38.91 us`** | **`1.000×`** | `+0.000 ms` |
| `B=4, SL=8` | `wp=0` | `45.06 us` | **`27.65 us`** | **`1.630×`** | `-0.836 ms` |
| `B=4, SL=8` | `wp=4` | `45.06 us` | **`39.94 us`** | **`1.128×`** | `-0.246 ms` |
| `B=4, SL=8` | `wp=8` | `45.06 us` | **`40.45 us`** | **`1.114×`** | `-0.221 ms` |
| `B=4, SL=8` | `wp=12` | `45.06 us` | **`40.96 us`** | **`1.100×`** | `-0.197 ms` |
| `B=8, SL=8` | `wp=0` | `60.42 us` | **`47.62 us`** | **`1.269×`** | `-0.614 ms` |
| `B=8, SL=8` | `wp=4` | `61.44 us` | **`51.20 us`** | **`1.200×`** | `-0.492 ms` |
| `B=8, SL=8` | `wp=8` | `62.46 us` | **`53.25 us`** | **`1.173×`** | `-0.442 ms` |
| `B=8, SL=8` | `wp=12` | `63.49 us` | **`56.32 us`** | **`1.127×`** | `-0.344 ms` |

- **Full-Vocab Direct-FP32 `kTileV=64` Sparse `lm_head` (`N=248,320`, `5.10 GB` VRAM, [`isolated_gates_full_vocab_v040_4090d.json`](benchmarks/results/isolated_gates_full_vocab_v040_4090d.json)):**
  - `sparse_r1` (`M=1`): dense BF16+FP32 copy `2,620.416 us` → direct-FP32 sparse **`38.912 us`** (**`67.34×`**; BF16 `37.888 us`, `69.14×`)
  - `sparse_r8` (`M=8`): dense BF16+FP32 copy `2,703.360 us` → direct-FP32 sparse **`172.032 us`** (**`15.71×`**; BF16 `171.008 us`, `15.78×`)
  - `mixed_56struct_8str_r64` (`M=64`): dense BF16+FP32 copy `3,147.776 us` → direct-FP32 sparse **`474.112 us`** (**`6.64×`**; BF16 `429.056 us`, `7.20×`)
  - `N=2,051` dirty tail-bit parity (`M=1..289`): `0` bad late rows (BF16 & FP8); `CUDAGraph` replay `max_diff=0.00391`; Gate 1–3 suite ([`isolated_gates_v040_4090d.json`](benchmarks/results/isolated_gates_v040_4090d.json)) `passed: true`.
- **Historical `v0.3.x` & `2026-11-26` Baselines:** Preserved under [`benchmarks/results/`](benchmarks/results/) (`e2e_stock_vs_sm89_4090d.json`, `e2e_aba_baseline_vs_sm89_4090d.json`, `agentic_aba_baseline_vs_sm89_4090d.json`, `agentic_engine_matrix_4090d_2026-11-26.json`, `block_fp8_stock_vs_tuned_4090d_2026-11-26.json`, `ablation_4090d.json`, `mask_dispatch_*_4090d.json`, `coupled_grammar_bench_4090d.json`).

---

## Verification & Benchmarks

```bash
# 1. Run executable mathematical proofs (CPU)
for p in proofs/prove_*.py; do PYTHONPATH=. python3 "$p"; done

# 2. Run full unit & CUDA gate suites (64/64 on Ada GPU with RUN_FULL_VOCAB=1; 44/44 on CPU)
RUN_FULL_VOCAB=1 PYTHONPATH=. pytest -v tests/

# 3. Run rotated-L2 live GPU Block-FP8 autotuning
python3 -m sglang_sm89.autotune_fp8 --model Qwen/Qwen3.8-27B-FP8 --cache-dir ~/.cache/sglang-sm89/fp8_configs

# 4. Run isolated Gate 1/2/3 & mask dispatch microbenchmarks
python3 benchmarks/run_isolated_gates.py
python3 benchmarks/run_isolated_gates.py --only-gate2 --full-vocab
python3 benchmarks/bench_mask_dispatch.py --vocab-size 248320

# 5. Run controlled E2E & 5-engine agentic tool-calling benchmarks against a live endpoint
python3 benchmarks/bench_e2e_ab.py --help
python3 benchmarks/bench_agentic_tool_chain.py --dry-run
python3 benchmarks/bench_agentic_engine_matrix.py --dry-run
```

---

For the matched SGLang `0.5.23` / upstream `main` / `sglang-sm89` / `vLLM` comparison recipe and standalone Block-FP8 validation guide, see [Agentic serving on one Ada GPU](docs/ADA_AGENTIC_BENCHMARK.md).

## Provenance & License

- **License:** Verbatim Apache License 2.0 ([`LICENSE`](LICENSE), `SPDX-License-Identifier: Apache-2.0`) and [`NOTICE`](NOTICE).
- **Attribution & Independence Verification:** Builds upon upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) runtime interfaces (`HookRegistry`, `DFlashWorkerV2`, `LogitsProcessor`, Triton kernels) and Apache-2.0 prior art in [`dashportai/dashport-4090d-infer`](https://github.com/dashportai/dashport-4090d-infer) on `RTX 4090 D` Block-FP8 and `DFlash2` acceleration. Every module, CUDA/C++ source, test, benchmark script, and profile in `sglang-sm89` `v0.4.0` is verified with an automated normalized Longest Common Substring check (`MAX_LCS <= 4`, zero `>= 5`-line contiguous overlaps against public and internal overlay repositories) and zero static Block-FP8 config JSON files.
- **Git History Note:** Public `main` history was reset to a single release commit at `v0.2.0` (`07df620`), followed by fast-forward release commits for `v0.3.0` (`40194c7`), `v0.3.1` (`f7002bc`), `v0.3.2` (`96e5767`), `v0.3.3` (`a807fe7`), and `v0.4.0`. An earlier unreferenced development commit (`a9157f3`) remains server-retained in GitHub object storage because the push OAuth token does not hold `delete_repo` scope; it contains zero secrets or credentials.
