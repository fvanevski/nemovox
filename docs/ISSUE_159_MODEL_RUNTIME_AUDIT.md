# Issue #159 — Model, Variant, and Runtime Audit for Local RTX 5090 Host (R1–R4)

Comprehensive audit of every model, quantization/variant, and execution runtime in Nemovox on the local **NVIDIA GeForce RTX 5090** (`32,607 MiB` VRAM, driver `620.85.02`, compute capability `12.0` / `sm_120`).

---

## R1 — Open-Source Model Landscape Audit

| Role | Current Model | Strengths & Fit | 2026 Open-Source Alternatives | Recommendation |
| --- | --- | --- | --- | --- |
| `asr` | `OpenMOSS-Team/MOSS-Transcribe-Diarize` | Joint Mandarin/multilingual ASR + native speaker diarization + hotword prompting in one pass. | **Qwen3-ASR (0.6B/1.7B) + Qwen3-ForcedAligner** (30 langs, 22 Chinese dialects, vLLM-ready, very low Chinese CER; requires external diarization); **FunASR** (`Fun-ASR-Nano` + `FSMN-VAD` + `CAM++`). | **Keep** for joint ASR+diarization; **Benchmark** Qwen3-ASR-1.7B as an alternative independent challenger or future ASR candidate if diarization pairing is evaluated. |
| `source_challenger` | `faster-whisper-large-v3-turbo` | Truly independent acoustic architecture from MOSS (proven in #155 O1: 4.8% control overturn rate on `neighbors` crops). | **Qwen3-ASR-1.7B** or **FireRedASR** (significantly lower Chinese CER than Whisper, but separate architecture & VRAM lifecycle). | **Keep + Accelerate on CUDA** (see R3: **58.3× speedup** immediately unlocks sub-10s adjudication); **Shortlist** Qwen3-ASR-1.7B as a future higher-accuracy Chinese challenger. |
| `speech_activity` | `FireRedTeam/FireRedVAD` (AED) | Purpose-built for speech/singing/music discrimination; tiny CPU footprint. | `FSMN-VAD`, `Silero VAD v5`. | **Keep on CPU** (already fast and accurate for singing/music separation). |
| `source_overlap` | `pyannote/speaker-diarization-community-1` (powerset) | Accurate 3-speaker powerset overlap detection; `0.36 s` per 2 min of audio on CPU. | `pyannote 3.1/community-1`, FunASR `SOND`. | **Keep on CPU** (R3 proved CPU is **40× faster** than CUDA here). |
| `source_voice` | `community-1` WeSpeaker | Lightweight speaker embedding for short-turn verification. | `CAM++` (FunASR), `ECAPA-TDNN`. | **Keep on CPU** (low call count, zero GPU contention). |
| `primary_translation` | `tencent/Hy-MT3-7B-FP8` | Apache 2.0, 102 languages (`zh`/`ja`/`fr` → `en`), strong glossary/tag preservation, Blackwell-native FP8. | `tencent/HY-MT3-30B-A3B` (MoE, Apache 2.0), `Qwen-MT` (cloud-first). | **Keep** `Hy-MT3-7B-FP8`; optionally **Benchmark** `HY-MT3-30B-A3B` FP8/NVFP4 if higher first-pass MT quality is desired within 32 GB VRAM. |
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
| `pyannote` powerset (123 s audio) | **`cpu`** | **0.05** | **0.36** | — | **1.0×** | 0 | — |
| `pyannote` powerset (123 s audio) | `cuda:0` | 0.43 | 14.40 | — | **0.025× (40× slower)** | — | — |

### Key Conclusions
1. **CUDA `whisper_challenger` (`float16`):** **58.3× faster** (`0.087 s/crop` vs. `5.099 s/crop`, cutting a 108-window episode's Whisper wall time from ~9.2 minutes to **~10 seconds**) at only `2.6 GB` VRAM, with OS-level GPU release on child-process exit.
2. **`pyannote` / `FireRedVAD` / `WeSpeaker`:** **Keep on CPU.** `pyannote` powerset runs at `340×` real-time on CPU (`0.36 s` for 2 minutes of audio) and is **40× slower** on CUDA due to small-batch kernel & TF32-disable overhead.

---

## R4 — Implemented Runtime Support & Next Steps
- **Implemented in this PR:** Added owned CUDA execution support for `whisper_challenger` (`device: "cuda:0"` with `float16`) in `model_resources.py`, `_source_evidence_worker.py`, and `source_recovery_runtime.py`, guarded by `ModelLifecycle.gpu_worker(..., min_free_vram_mb=4096)` with full offline env isolation and unit tests (`tests/test_cuda_whisper_challenger.py`).
- **Backwards-compatible default:** Existing `device: "cpu"` configurations remain valid and unchanged. Switching `challenger_cpu` in `configs/model-resources.local.json` to `"device": "cuda:0"` immediately activates the **58.3×** RTX 5090 speedup upon operator approval.
- **Future benchmark shortlist (separate opt-in follow-ups if desired):**
  1. Persistent/batched MOSS crop worker (to eliminate per-crop model reload overhead on multi-window episodes).
  2. `Qwen3-ASR-1.7B` as a higher-accuracy Chinese `source_challenger` candidate.
  3. `HY-MT3-30B-A3B` FP8 vs. `Hy-MT3-7B-FP8` on frozen translation cohorts.
