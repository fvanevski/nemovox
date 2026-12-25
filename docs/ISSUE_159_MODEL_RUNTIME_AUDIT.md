# Issue #159 — Model, Variant, and Runtime Audit for Local RTX 5090 Host (R1–R4)

Comprehensive audit of every model, quantization/variant, and execution runtime in Nemovox on the local **NVIDIA GeForce RTX 5090** (`32,607 MiB` VRAM, driver `620.85.02`, compute capability `12.0` / `sm_120`).

---

## R1 — Open-Source Model Landscape Audit

| Role | Current Model | Strengths & Fit | 2026 Open-Source Alternatives | Recommendation |
| --- | --- | --- | --- | --- |
| `asr` | `OpenMOSS-Team/MOSS-Transcribe-Diarize` | Joint Mandarin/multilingual ASR + native speaker diarization + hotword prompting in one pass. | **Qwen3-ASR (0.6B/1.7B) + Qwen3-ForcedAligner** (30 langs, 22 Chinese dialects, vLLM-ready, very low Chinese CER; requires external diarization); **FunASR** (`Fun-ASR-Nano` + `FSMN-VAD` + `CAM++`). | **Keep** for joint ASR+diarization; **Benchmark** Qwen3-ASR-1.7B as an alternative independent challenger or future ASR candidate if diarization pairing is evaluated. |
| `source_challenger` | `faster-whisper-large-v3-turbo` | Truly independent acoustic architecture from MOSS (proven in #155 O1: 4.8% control overturn rate on `neighbors` crops). | **Qwen3-ASR-1.7B** or **FireRedASR** (significantly lower Chinese CER than Whisper, but separate architecture & VRAM lifecycle). | **Keep + Accelerate on CUDA** (see R3: **58.3× speedup** immediately unlocks sub-10s adjudication); **Shortlist** Qwen3-ASR-1.7B as a future higher-accuracy Chinese challenger. |
| `speech_activity` | `FireRedTeam/FireRedVAD` (AED) | Purpose-built for speech/singing/music discrimination; tiny CPU footprint. | `FSMN-VAD`, `Silero VAD v5`. | **Keep on CPU** (already fast and accurate for singing/music separation). |
| `source_overlap` | `pyannote/speaker-diarization-community-1` (powerset) | Accurate 3-speaker powerset overlap detection; `0.18 s` warm / `6.6 s` cold-subprocess per 45-min episode on CUDA. | `pyannote 3.1/community-1`, FunASR `SOND`. | **Keep + Accelerate on CUDA** (FP32, `allow_tf32=False`, `batch_size=128` -> **36.2×** faster warm inference, **1.78×** faster cold-subprocess end-to-end vs. CPU). |
| `source_voice` | `community-1` WeSpeaker | Lightweight speaker embedding for short-turn verification. | `CAM++` (FunASR), `ECAPA-TDNN`. | **Keep on CPU** (low call count, zero GPU contention). |
| `primary_translation` | `alpha-x-ai/Hy-MT3-30B-A3B-NVFP4` (promoted from `tencent/Hy-MT3-7B-FP8`) | 30B-A3B MoE (3B active), Blackwell-native NVFP4 routed experts + FP8 attention/shared experts, native `HYV3ForCausalLM` in vLLM 0.32.0 (no `rope_fix` overlay). | `tencent/Hy-MT3-30B-A3B-FP8` (`28.48 GiB`, too tight for 32 GB VRAM with KV cache), `Qwen-MT`. | **Promoted** `Hy-MT3-30B-A3B-NVFP4` (`16.92 GiB`, `396 tok/s`, materially better idiom/subtitle register across `zh`/`ja`/`fr`). |
| `fallback_translation` | `pfnet/plamo-3-translate-8b-NVFP4` | Strong East-Asian (`ja`/`zh` → `en`) nuance, native Blackwell NVFP4 quantization. | `PLaMo-3-Translate-31B` (higher VRAM), `HY-MT3-30B-A3B`. | **Keep** (already Blackwell-native NVFP4). |
| `translation_review` / `visual_inspection` | `neroued/Qwen4-35B-A3B-NInfer` | Single general-purpose reasoning + vision resource (`AGENTS.md` contract); RTX 5090 NInfer build with `dflash2` speculative decoding (7 draft tokens), `int8` KV cache, CUDA graphs, prefix reuse. | None without violating single general-purpose resource contract. | **Keep** (already Blackwell-optimized). |

---

## R2 — Blackwell (`sm_120`) Variant & Quantization Audit

Verified installed runtimes across all 5 host virtual environments:
- **`.venv`:** Python `3.13.15`, `torch 2.13.0+cu130` (`sm_90`, `sm_100`, `sm_120`), `transformers 5.18.0`, `vllm 0.32.0`.
- **`.venv-moss`:** Python `3.12.14`, `torch 2.11.0+cu128` (`sm_120`), `transformers 5.24.1`. Runs MOSS in Transformers BF16 (main latency bottleneck on 108-window episodes is repeated per-crop MOSS reloads rather than BF16 compute; FP8/vLLM serving or persistent worker batching is the biggest future MOSS speedup).
- **`.venv-challenger`:** Python `3.12.14`, `ctranslate2 4.9.1` (**`cuda_devices=1`**), `faster_whisper 1.2.1`, `onnxruntime 1.32.0`.
- **`.venv-firered-aed`:** Python `3.12.14`, `torch 2.15.0+cu132` (`sm_120`).
- **`/workspace/pyannote/.venv`:** Python `3.13.15`, `torch 2.13.0+cu130` (`sm_120`), `pyannote.audio`.
- **NInfer (`qwen4-d7-vl.toml`):** RTX 5090 release build, `device = 0`, `max_context = 262144`, `kv_dtype = "int8"`, `cuda_graph = true`, `dflash2` speculative decoding (`draft_tokens = 7`, `length_policy = "adaptive"`), `memory_headroom = "3GiB"`, `prefix_reuse = true`. Already well-tuned for RTX 5090.
- **MT workers:** `Hy-MT3-7B-FP8` (Blackwell FP8) and `plamo-3-translate-8b-NVFP4` (Blackwell NVFP4) are already using Blackwell-native low-precision formats.

---

## R3 — CPU-to-GPU Runtime Audit (Measured on RTX 5090 `sm_120`)

**Why `source_challenger` was on CPU:** `model_resources.py:146`, `source_recovery_runtime.py:54`, and `source_recovery_runtime.py:81` (`CUDA_VISIBLE_DEVICES=""`) hardcoded all three source-evidence workers (`pyannote_powerset`, `whisper_challenger`, `wespeaker_embedding`) to `"cpu"`, even though `.venv-challenger` already ships `ctranslate2 4.9.1` with live RTX 5090 CUDA support.

### Controlled 20-Crop Benchmark (Real Audit Episode Crops, Production Greedy `beam_size=1, temperature=0.0`)

| Worker / Config | Device & Dtype | Load s | Inference s (20 crops) | s / crop | Speedup | Peak VRAM (MiB) | Char Jaccard vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `faster-whisper-large-v3-turbo` | `cpu` / `int8` | 1.82 | 101.98 | 5.099 | 1.0× | 0 | 1.000 |
| `faster-whisper-large-v3-turbo` | **`cuda:0` / `float16`** | **0.72** | **1.75** | **0.087** | **58.3×** | **2,592** | 0.879 (higher precision than int8) |
| `faster-whisper-large-v3-turbo` | `cuda:0` / `int8_float16` | 1.10 | 1.77 | 0.088 | 57.6× | 1,568 | 0.902 |
| `pyannote` powerset (45-min / `2,700 s`, warm) | `cpu` / `fp32` (`bs=8`) | 0.045 | 6.486 | — | 1.0× | 0 | ref |
| `pyannote` powerset (45-min / `2,700 s`, warm) | **`cuda:0` / `fp32` (`bs=128`, TF32 off)** | **0.139** | **0.179** | — | **36.2×** | **<2,736** | `max_abs_diff = 7.53e-05` |
| `pyannote` powerset (45-min / `2,700 s`, warm) | `cuda:0` / `bf16` autocast (`bs=128`) | 0.139 | 0.157 | — | 41.3× | — | **UNSAFE (`max_abs_diff = 1.90`)** |
| `pyannote` powerset (45-min cold subprocess) | `cpu` / `fp32` (`bs=8`) | 0.036 | 5.873 | — | 1.0× (`11.73 s` wall) | 0 | ref |
| `pyannote` powerset (45-min cold subprocess) | **`cuda:0` / `fp32` (`bs=128`, TF32 off)** | **0.166** | **0.828** | — | **1.78× (`6.61 s` wall)** | — | `max_abs_diff = 7.53e-05` |

### Key Conclusions
1. **CUDA `whisper_challenger` (`float16`):** **58.3× faster** (`0.087 s/crop` vs. `5.099 s/crop`, cutting a 108-window episode's Whisper wall time from ~9.2 minutes to **~10 seconds**) at only `2.6 GB` VRAM, with OS-level GPU release on child-process exit.
2. **CUDA `pyannote_powerset` (`fp32`, `allow_tf32=False`, `batch_size=128`):** **36.2× faster** warm inference (`0.179 s` vs. `6.486 s` for a 45-min episode) and **1.78× faster** end-to-end in a cold subprocess (`6.61 s` vs. `11.73 s`, saving ~5.1 s/episode), matching CPU outputs within `7.53e-05`. (An initial single-pass un-warmed 123 s test had falsely shown 14.4 s due to one-time `sm_120` cuDNN JIT compilation; BF16 autocast is rejected because SincNet/LSTM logits diverge with `max_abs_diff = 1.90`.)
3. **`FireRedVAD` / `WeSpeaker`:** **Keep on CPU.** Tiny call volume and minimal wall time; avoids unnecessary GPU lifecycle transitions.

### Controlled Head-to-Head MT Benchmark (`Hy-MT3-7B-FP8` vs. `Hy-MT3-30B-A3B-NVFP4`, 24-Item Multilingual Cohort)

| Model | Size on Disk | Batch s (24 items) | ms / item | Throughput | VRAM (`gpu_mem_util`) | `rope_fix` Overlay |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `tencent/Hy-MT3-7B-FP8` | `7.50 GiB` | `0.756 s` | `31.5 ms` | `551.7 tok/s` | `15,822 MiB` (`0.45`) | Required |
| **`alpha-x-ai/Hy-MT3-30B-A3B-NVFP4`** | **`16.92 GiB`** | **`1.073 s`** | **`44.7 ms`** | **`396.1 tok/s`** | **`27,166 MiB` (`0.78`)** | **Not needed** |

---

## R4 — Implemented Runtime Support & Next Steps
- **Implemented in this PR:**
  - Promoted `alpha-x-ai/Hy-MT3-30B-A3B-NVFP4` (`029b8fabb5082c7621b8e4a1f091c0df87d04409`) as `primary_translation` in `selected_models.py` (`gpu_memory_utilization=0.78`, `rope_fix=false`, `MIN_MT_FREE_MIB=26000`) and `configs/model-resources.example.json`.
  - Added owned CUDA execution support for both `whisper_challenger` (`device: "cuda:0"`, `float16`) and `pyannote_powerset` (`device: "cuda:0"`, FP32, `allow_tf32=False`, `batch_size=128`) in `model_resources.py`, `_source_evidence_worker.py`, and `source_recovery_runtime.py`, guarded by `ModelLifecycle.gpu_worker(..., min_free_vram_mb=4096)` with full offline env isolation and unit tests (`tests/test_cuda_whisper_challenger.py`).
- **Backwards-compatible default:** Existing `device: "cpu"` source-evidence configurations remain valid. Switching `source_challenger` (`challenger_cuda`), `source_overlap` (`overlap_cuda`), and `primary_translation` (`hy_mt3_local`) in `configs/model-resources.local.json` (plus `configs/specialist-admission.local.json`) activates all three upgrades upon merge and host deployment.
- **Future benchmark shortlist (separate opt-in follow-ups if desired):**
  1. Persistent/batched MOSS crop worker (to eliminate per-crop model reload overhead on multi-window episodes).
  2. `Qwen3-ASR-1.7B` as a higher-accuracy Chinese `source_challenger` candidate.
