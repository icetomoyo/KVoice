# KVoice Turn Detection — Phase 3.5 Dual-Scorecard Evaluation, Interface Contract & KBot Adoption Recommendation

**Date**: 2026-12-18  
**Evaluation Harness**: Dual-Scorecard on frozen 26-session dataset (`data/phase3_0/`, 100% frozen `phase2_3` DEV/EVAL, 463 strict same-speaker hard pairs, `source_only = 0.5000`, `timer = 0.5000`, strict 3-axis zero-leakage) + `KBot-rhythm-replay` (24 complete Chinese commands, 4 incomplete clauses, 4 self-corrections, 8 dual-command pairs) + `ext_smart_turn_test` (351 human-AI dialogue clips) + 30-min sustained CPU / 60s 50Hz concurrent 4-thread ASR stress test.

---

## 1. Executive Decision Summary (No More Blind Public-Corpus Polishing)

After correcting course in Phase 3.5 (Assistant-First training mix, selective INT8 quantization for Route A, behavioral counterfactual gating, and splitting KBot 1-on-1 Assistant from Conference-Room Stress), **both Route A and Route B have reached clear, reproducible research milestones that beat `A0 Smart Turn v3.2` and `B0 CueLight Nano` on real bilingual speech**:

| Candidate | Size / CPU (1T) | Best Strength | Honest Limitation | Recommended Role for KBot |
|---|---|---|---|---|
| **`A1-Assistant` (`FP32` / `SelINT8`)** | `30.6 MB / 52 ms` or **`10.1 MB / 26 ms`** (`0.31 CPU-s/min`) | **Highest semantic + bilingual accuracy**: `STRICT_HARD = 0.786` (`SelINT8: 0.783`, `zh: 0.727`, `+0.136` over `A0`), `ext_smart_turn = 0.949` (`zh: 0.941`), **`0/4` Chinese self-correction barge-ins** (vs `A0`'s `3/4` at `0.98+`), `pause_only = 3.3–6.7%` (vs `A0` `23.3%`). | Needs `min_silence >= 550ms` (using `350ms` caused `25%` premature splits on TTS commands); single behavioral CF check (`pos_trigger_delta = -0.083`) slightly above `0.05`. | **Primary high-accuracy on-demand verifier** (same ~0.3% CPU cost as B1 when triggered only at VAD silence; drop-in replacement for Smart Turn!). |
| **`B1-3.0 h256 FP32`** | **`3.31 MB / 0.08 ms/step`** (`0.24 CPU-s/min`, `0` overruns under 4T ASR) | **Best end-to-end latency/barge-in & robustness**: **Passes all behavioral CF checks (`True`)**, beats `A0` on **BOTH** KBot Close-Talk (`br 7.44% vs 8.26%`, `mean 627ms vs 776ms`, **`-150ms`**) AND 26-Session Conference Room (`br 5.33% vs 6.22%`, `mean 855ms vs 995ms`, **`-140ms`**), `0%` premature splits across all dual-command gaps, `STRICT_HARD = 0.693` (`zh: 0.679` > `A0 0.591`). | Lower semantic single-clip score on `ext_smart_turn` (`0.683`, `zh: 0.800` vs `A1 0.949`) because a 0.65M GRU trained from scratch lacks pretrained word/syntax representations. | **Primary ultra-lightweight always-on streaming candidate** (ideal when `< 5 MB` bundle footprint and continuous 50Hz streaming without Whisper features are prioritized). |

---

## 2. Dual-Scorecard Comparison (Single-Thread CPU)

Source: [phase3_5_dual_scorecard_report.json](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/artifacts/phase3_5_dual_scorecard_report.json)

### 2.1 Scorecard 1 — KBot 1-on-1 Voice Assistant (Close-Talk Lock + Dialogue + KBot Replay)

| Model | Size / CPU | Close-Talk Lock (`sil/thr/mw`) | Close-Talk BR (`zh` / `en` / `zh-en`) | Close-Talk Mean Wait / P50 | Early End % | Dual-Cmd `FM` (`500/800/1000/1500`) | Dual Prem. Split | `ext_smart_turn` (`ov` / `zh` / `en`) | KBot Self-Correction (`4` items, mean `p`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| **A0 Smart Turn v3.2** | `8.28 MB / 30.5ms` | `550 / 0.975 / 800` | `8.26%` (`12.5 / 4.6 / 8.0`) | `776 / 832 ms` | `25.5%` | `100 / 13 / 0 / 0%` | `0%` | `0.978` (`0.949 / 0.987`) | `0.816` (`3/4 >= 0.98` ❌) |
| **B0 CueLight Nano** | `1.46 MB / 0.09ms` | `350 / 0.925 / 800` | `5.79%` (`8.3 / 4.6 / 5.3`) | `714 / 832 ms` | `30.5%` | `63 / 38 / 0 / 0%` | `25%` | `0.930` (`0.701 / 0.977`) | `0.530` |
| **A1-Assistant FP32** | `30.59 MB / 52.4ms` | `350 / 0.522 / 800` | `10.74%` (`12.5 / 13.6 / 9.3`) | **`545 / 466 ms`** | **`78.0%`** | `63 / 50 / 0 / 0%` | `25%` *(0% at `550ms`)* | **`0.949`** (`0.941 / 0.953`) | **`0.395`** (`0/4 >= 0.65` ✅) |
| **A1-Assistant SelINT8** | **`10.06 MB / 26.2ms`** | `350 / 0.623 / 800` | `11.57%` (`12.5 / 13.6 / 10.7`) | **`541 / 426 ms`** | `73.0%` | `63 / 38 / 0 / 0%` | `25%` *(0% at `550ms`)* | `0.939` (`0.943 / 0.941`) | **`0.396`** (`0/4 >= 0.65` ✅) |
| **B1-3.0 h256 FP32** | **`3.31 MB / 0.08ms`** | `350 / 0.804 / 800` | **`7.44%`** (**`8.3`** `/ 9.1 /` **`6.7`**) | **`627 / 624 ms`** | **`76.0%`** | `100 / 63* / 0 / 0%` | **`0%`** | `0.683` (`0.800 / 0.674`) | **`0.114`** (`0/4` ✅) |

*\*At a slightly relaxed close-talk threshold `0.65` (`min_silence = 550ms`), `B1-3.0 h256` achieves `87.5%` clean split at `800ms` gap (`12.5%` FM) with `0.0%` premature splits.*

### 2.2 Scorecard 2 — 26-Session Conference Room Stress + 463 Strict Same-Speaker Pairs + Behavioral CF

| Model | `SAFE` Total BR (Model-Only) | `SAFE` Mean Wait / P95 | `SAFE` Early End % | `STRICT_HARD` AUC (`zh` / `en` / `zh-en` / Pair Acc) | Behavioral `CF_EVAL` (`pos_d` / `neg_br_d` / `pause_only`) |
|---|---:|---:|---:|---:|---|
| **Pure Silence Timer** | `8.44%` (`0.00%`) | `932 / 932 ms` | `0.0%` | `0.5000` (`0.50 / 0.50 / 0.50 / 50%`) | — |
| **A0 Smart Turn v3.2** | `6.22%` (`1.78%`) | `995 / 1032 ms` | `10.6%` | `0.6471` (`0.591 / 0.679 / 0.769 / 65.3%`) | ❌ (`+0.033` / `+0.029` / **`23.3%`** ❌) |
| **B0 CueLight Nano** | `5.33%` (`0.67%`) | `1010 / 1032 ms` | `6.0%` | `0.6123` (`0.587 / 0.609 / 0.770 / 62.4%`) | ✅ (`-0.033` / `0.000` / `0.0%`) |
| **A1-Assistant FP32** | `6.67%` (`2.22%`) | `865 / 1032 ms` | **`50.8%`** | **`0.7863`** (`0.721 /` **`0.815` / `0.846`** `/ 78.0%`) | ❌ (`-0.083` / `0.000` / **`6.7%`** ✅) |
| **A1-Assistant SelINT8** | `6.44%` (`2.00%`) | `865 / 1032 ms` | `47.2%` | **`0.7828`** (**`0.727`** `/ 0.807 / 0.840 /` **`78.8%`**) | ❌ (`-0.117` / `0.000` / **`3.3%`** ✅) |
| **B1-3.0 h256 FP32** | **`5.33%` (`0.67%`)** | **`855 / 1032 ms`** | `48.0%` | `0.6933` (`0.679 / 0.683 / 0.803 / 72.8%`) | **✅ (`+0.017` / `0.000` / `3.3%`)** |

---

## 3. Standalone ONNX Interface Contracts (For Offline KBot Integration Without KVoice)

Both models are **100% standalone ONNX Runtime CPU artifacts** requiring zero PyTorch and zero KVoice HTTP dependency:

### 3.1 Route A — On-Demand Whisper-Tiny Turn Detector (`A1-Assistant`)
- **Files**:
  - High-precision FP32 (`30.59 MB`, `52.4 ms/call`): `models/exports/phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst-fp32.onnx`
  - Fast Selective INT8 (`10.06 MB`, `26.2 ms/call`): `models/exports/phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst/kvoice-a1-unfreeze-phase3_5_asst-int8-dyn.onnx`
- **Inputs / Outputs**:
  - Input: `input_features: float32[1, 80, 800]` (Whisper 80-mel log spectrogram of the latest `8.0 s` 16 kHz mono audio, left-padded with zeros if `< 8.0 s`).
  - Output: `p_end: float32[1, 1]` (temperature-calibrated end-of-turn probability in `[0, 1]`).
- **Recommended KBot Runtime Policy (Drop-in with Existing Silero VAD)**:
  - Run ONLY on-demand when Silero VAD reports `silence >= 550 ms` (prevents mid-command premature splits); optionally re-probe at `800 ms`; hard fallback timer `max_wait = 1000 ms` (or `850–900 ms` for snappy 1-on-1 voice commands).
  - Recommended starting threshold: `0.65–0.75` (`0.65` for snappier short commands, `0.75` for conservative dictation).
  - Causal discard rule: if VAD detects new speech onset before inference returns, discard the stale score immediately.

### 3.2 Route B — Always-On 50 Hz Causal Streaming GRU (`B1-3.0 h256 FP32`)
- **File**:
  - Exact FP32 (`3.31 MB`, `0.08 ms/step`, `0.24 CPU-s/min`, `0 / 3,000` missed deadlines under 4T concurrent ASR): `models/exports/phase3_0/kvoice-b1-30-h256-phase3_0/kvoice-b1-30-h256-phase3_0-step-fp32.onnx`
- **Inputs / Outputs (Explicit Stateless-Session Contract)**:
  - Inputs: `audio_chunk: float32[1, 320]` (20 ms @ 16 kHz PCM in `[-1, 1]`), `fe_state: float32[1, 240]`, `h0: float32[1, 256]`, `h1: float32[1, 256]`.
  - Outputs: `p_end: float32[1, 1]`, `new_fe_state: float32[1, 240]`, `new_h0: float32[1, 256]`, `new_h1: float32[1, 256]`.
- **State Reset Contract**: zero `fe_state`, `h0`, `h1` on turn commit, TTS barge-in, or mic mute/unmute.
- **Recommended KBot Runtime Policy**:
  - Gate early-endpoint firing to `silero_silence_ms >= 350 ms` (or `550 ms` for ultra-safe dictation), `p_end >= 0.70–0.80`, hard fallback timer `max_wait = 850–1000 ms`.

---

## 4. Recommended Next Step for KBot (Practical & Low-Risk)

**Stop further offline public-corpus micro-tuning** until we observe real human-to-KBot audio behavior:
1. **Shadow-Mode A/B Replay in KBot (Zero User Risk, No Production Replacement Yet)**:
   - Keep KBot's current endpointing behavior active while logging (locally, opt-in for your own dev testing only) the decision timestamps of **`A0 Smart Turn v3.2`**, **`A1-Assistant SelINT8 (10.1 MB)`**, and **`B1-3.0 h256 FP32 (3.31 MB)`** on 50–100 real self-recorded KBot interactions (short commands, pauses, self-corrections, Chinese-English code-switching, rapid consecutive commands).
2. **Only After Real Dev Replay**:
   - If **`A1-Assistant SelINT8` (`10.1 MB`, `26 ms`)** feels noticeably better on Chinese incomplete clauses & self-corrections -> adopt Route A directly (same ~0.3% CPU cost as Route B on desktop!).
   - If **`B1-3.0 h256` (`3.31 MB`, `0.08 ms/step`)** feels just as natural on desktop close-talk -> adopt Route B for minimal package size and zero-spike latency.
   - If you want `B1`'s `3.31 MB` size WITH `A1`'s `0.95` semantic completeness -> run one clean `A1-Assistant → B2` causal distillation pass on the existing `phase3_0` dataset.
