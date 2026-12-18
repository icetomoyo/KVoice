# KVoice

[English](README.md) | [简体中文](README.zh-CN.md)

**KVoice** is a local-first speech infrastructure project comprising:

1. **Unified OpenAI-Compatible Audio Gateway** (architecture & specification in [`docs/`](docs/README.md)) for accessing local speech models, LAN services, and explicitly authorized cloud providers through a single HTTP interface.
2. **Standalone Bilingual Turn Detection (`kvoice-turn-hybrid-v1`)** (ready-to-ship offline ONNX runtime & R&D suite in [`experiments/turn-detection/`](experiments/turn-detection/README.md)) — an edge-ready **Mandarin / English / Code-Switching (`zh-en`)** end-of-turn detector built for real-time voice assistants (starting with **KBot**), requiring **zero KVoice server**, **zero PyTorch**, and **zero Transformers** at runtime.

---

## Why `kvoice-turn-hybrid-v1` Beats Open-Source Baselines

Open-source turn detectors face a well-known tradeoff:

- **Audio-only streaming models** (e.g., **CueLight Nano**) are tiny and noise-robust, but lack Mandarin/code-switching semantics and struggle on mid-sentence hesitations.
- **Whisper-based semantic classifiers** (e.g., **Smart Turn v3.2**) excel on clean English clips, but suffer heavily on Mandarin pauses/self-corrections, trigger falsely on pure silence/background noise, and wait conservatively in real multi-turn sessions.

**`kvoice-turn-hybrid-v1` (`F3-Plus` Unified Hybrid Architecture)** combines both paradigms into a single **`13.44 MB`** offline ONNX bundle that achieves **`1 + 1 > 2`** across accuracy, latency, Chinese robustness, and CPU cost:

- **+0.1474 AUC over Smart Turn v3.2 on Strict Same-Speaker Blind Pairs** — **`0.7945` AUC (`80.6%` pair accuracy)** across 463 strict same-speaker / same-session / equal-pause blind pairs (`source_only = 0.5000`), with a **`+0.1564` lead in Mandarin (`0.7478` vs `0.5914`)**, **`+0.134` in English (`0.8134` vs `0.679`)**, and **`+0.080` in `zh-en` code-switching (`0.8494` vs `0.769`)**.
- **179 ms Faster Response & 5.8× Higher Early Endpointing at Matched Barge-In Rate** — On 26 independent real conversation sessions (`balanced` profile), average wait drops from **`994.8 ms` → `815.6 ms`** while early endpointing jumps from **`10.6%` → `61.9%`** at matched barge-in (`6.44%` vs `6.22%`, model-only `2.22%`). In close-talk 1-on-1 mode (`snappy_assistant`), mean wait reaches **`554 ms`** (**`411 ms` median**, **`77%` early endpointing**).
- **0 / 4 Barge-Ins on Chinese Hesitations & Self-Corrections** — On real KBot rhythm replay (Mandarin pauses, restarts, and mid-sentence self-corrections), **`kvoice-turn-hybrid-v1` triggers `0 / 4` interruptions**, whereas **Smart Turn v3.2 interrupts `3 / 4` times at `>= 0.98` confidence**. Dual-command consecutive playback yields **`0.0%` premature splits** across `500 / 800 / 1000 / 1500 ms` gaps.
- **100% Behavioral Counterfactual Pass & `0.0%` Pure-Silence False Triggers** — Replacing pause acoustics with matched-energy Gaussian noise or feeding pure pause audio passes every behavioral gate (**`0.0%` pure-silence false triggers**, vs **Smart Turn v3.2's `23.3%` failure rate**).
- **`< 0.5%` Single-Core CPU Usage & Real-Time Stress Verified** — The 50 Hz streaming sentinel (`3.31 MB`, `0.094 ms` P95/step) vetoes **`72.9%`** of pauses on the spot, so the selective-INT8 semantic judge (`10.06 MB`, `27.4 ms` P95/call) only wakes on `~27%` of pauses. Total load is **`~0.31 CPU-s / audio-min`**, `~60 MB` delta RSS, with **`0 / 3,000` missed 20 ms deadlines** under concurrent 4-thread ASR CPU saturation and **30-minute continuous streaming** (`90,000` steps) verified drift- and NaN-free.

---

## Head-to-Head Benchmark Comparison (Single-Thread CPU)

Evaluated on a strictly frozen, 3-axis zero-leakage (speaker / session / script-family) benchmark spanning **26 independent sessions**, **463 strict same-speaker equal-pause pairs**, **351 external human-AI dialogue clips (`ext_smart_turn_test`)**, and **real KBot Mandarin replay**:

| Metric | `kvoice-turn-hybrid-v1` (`F3-Plus`) | `Smart Turn v3.2` (Open-Source Semantic) | `CueLight Nano` (Open-Source Streaming) | Pure Silence Timer (`900 ms`) |
|---|---:|---:|---:|---:|
| **Strict 463-Pair Blind AUC (Overall / Pair Acc)** | **`0.7945` (`80.6%`)** | `0.6471` (`65.3%`) | `0.6123` (`62.4%`) | `0.5000` (`50.0%`) |
| **Strict Blind AUC — Mandarin (`zh`)** | **`0.7478`** | `0.5914` | `0.587` | `0.500` |
| **Strict Blind AUC — English (`en`)** | **`0.8134`** | `0.679` | `0.609` | `0.500` |
| **Strict Blind AUC — Code-Switch (`zh-en`)** | **`0.8494`** | `0.769` | `0.770` | `0.500` |
| **External Human-AI Dialogue AUC (`zh` / Overall)** | **`0.9442`** / `0.9312` | `0.9485` / `0.9777` | `0.701` / `0.930` | — |
| **26-Session Mean Wait (`balanced`)** | **`815.6 ms`** (`-179 ms`) | `994.8 ms` | `1010 ms` | `932 ms` |
| **26-Session Early Endpoint Rate (`balanced`)** | **`61.9%`** (**`5.8×`**) | `10.6%` | `6.0%` | `0.0%` |
| **26-Session Turn Barge-In (Model-Only)** | `6.44%` (`2.22%`) | `6.22%` (`1.78%`) | `5.33%` (`0.67%`) | `8.44%` (`0.00%`) |
| **Close-Talk 1-on-1 Mean / Median Wait** | **`554 / 411 ms`** (`77%` early) | `776 / 832 ms` (`25.5%`) | `714 / 832 ms` (`30.5%`) | — |
| **KBot Mandarin Self-Correction Barge-In** | **`0 / 4` ✅** | `3 / 4` (`>= 0.98`) ❌ | `0 / 4` ✅ | — |
| **Dual-Command Premature Split Rate** | **`0.0%` ✅** | `0.0%` ✅ | `25.0%` ❌ | `0.0%` |
| **Pure-Silence / Pause-Only False Trigger** | **`0.0%` (CF Gate PASS ✅)** | `23.3%` (CF Gate FAIL ❌) | `0.0%` (CF Gate PASS ✅) | — |
| **Offline Bundle Size / CPU Cost (1T)** | **`13.44 MB`** / `~0.31 CPU-s/min` | `8.28 MB` / `0.30 CPU-s/min` | `1.46 MB` / `~0.27 CPU-s/min` | `0 MB` |

> **Why `1 + 1 > 2`?** Even compared against our own standalone component models on the same 463 strict pairs, the hybrid score (**`0.7945`** AUC, `zh 0.7478`) outperforms standalone **A1-Assistant SelINT8** (`0.7828`, `zh 0.7271`) and standalone **B1-3.0 h256** (`0.6933`, `zh 0.6792`), while passing the full behavioral counterfactual gate that standalone Whisper-based models struggle with.

---

## Architecture (`F3-Plus` Unified Hybrid Pipeline)

Keep your existing VAD (e.g., Silero VAD) untouched. `kvoice-turn-hybrid-v1` plugs directly between microphone PCM capture and VAD silence endpointing:

```text
Microphone 16 kHz Mono PCM
  ├─► Every 20 ms (320 samples) ─► Sentinel B1 (3.31 MB FP32 GRU, ~0.08 ms)
  │                                  └─► updates streaming p_b1 + writes 8 s ring buffer
  └─► Existing VAD silence >= min_silence_ms:
        1) vad_silence_ms >= max_wait_ms (1000 ms)   ─► END ("timeout" hard fallback)
        2) p_b1 < b1_gate (0.65)                     ─► WAIT ("b1_veto", skips 72.9% of A1 calls!)
        3) Else extract 8 s Whisper 80-Mel ─► Judge A1 (10.06 MB Selective INT8, ~26 ms) ─► p_a1
           ⚠️ Causal Guard: if user resumes speaking during the 26 ms inference, discard score!
        4) 0.60 * p_a1 + 0.40 * p_b1 >= 0.60         ─► END ("hybrid_confirm")
           Else                                      ─► WAIT ("judge_wait")
  └─► On turn commit / TTS barge-in / mic mute       ─► reset() clears B1 states & 8 s buffer
```

---

## Quick Start (Zero-PyTorch Offline Inference)

### 1. Build or Locate the Self-Contained Release Bundle

The offline bundle (`13.44 MB`, 5 files with SHA-256 checksums and cross-language `test_vectors.json`) can be reproduced anytime via:

```bash
cd experiments/turn-detection
python package_hybrid_release.py
# Output: experiments/turn-detection/models/release/kvoice-turn-hybrid-v1/
```

### 2. Run Inference (Python — `numpy` + `onnxruntime` Only)

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "experiments/turn-detection/models/release/kvoice-turn-hybrid-v1",
    profile="balanced",   # or "snappy_assistant" for snappy 1-on-1 close-talk
    threads=1,
    verify_sha256=True,
)

# 1. Audio callback: every 20 ms (320 float32 samples @ 16 kHz in [-1, 1])
p_b1 = detector.feed_pcm_20ms(pcm_320)

# 2. When Silero VAD reports silence:
gen = detector.turn_generation
decision = detector.check_pause(
    vad_silence_ms=current_vad_silence_ms,
    speech_resumed_during_eval=vad_detected_speech,
    expected_generation=gen,
)
if decision.should_end:
    commit_user_turn()
    detector.reset()
```

### 3. Verify Release Integrity & All Regression Suites

```powershell
$env:PYTHONPATH = "experiments/turn-detection"
python experiments/turn-detection/tests/test_hybrid_release.py
```

For **TypeScript / Node / Rust / C++** integration (exact ONNX tensor schemas, 20-line pure Whisper 80-Mel formula using `whisper_mel_filters.bin`, and golden `test_vectors.json` validation), see [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md).

---

## Honest Limitations & Licensing Notes

- **Far-field reverberant multi-speaker rooms**: On 4–8 speaker far-field Mandarin conference recordings (`AISHELL-4`), the model intentionally stays conservative (`~25%` early endpointing, safely falling back to `1000 ms`) to prevent false interruptions.
- **Minimum silence floor**: Do not set `min_silence_ms < 350 ms`. Ship with `balanced` (`550 ms / 1000 ms`) by default and offer `snappy_assistant` (`350 ms / 850 ms`) for close-talk single-speaker commands.
- **Data provenance & licenses**: No private user voice data was collected or used. Route A builds on `openai/whisper-tiny` (MIT); fine-tuning corpora include `pipecat-ai/smart-turn-data-v3.2-train` (CC-BY-4.0), `CAiRE/ASCEND` (CC-BY-SA-4.0), `edinburghcstr/ami` (CC-BY-4.0), and `AISHELL-4` (Apache-2.0). Review `CC-BY-SA-4.0` attribution/share-alike requirements before closed-source commercial redistribution of weights.

---

## Repository Navigation

| Path | Description |
|---|---|
| [`docs/README.md`](docs/README.md) | KVoice unified OpenAI-compatible Audio Gateway design & specification |
| [`docs/research/turn-detection-training.md`](docs/research/turn-detection-training.md) | Original A/B turn-detection training research specification |
| [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md) | Complete offline KBot integration contract, tensor specs & release checklist |
| [`experiments/turn-detection/kvoice_td/hybrid.py`](experiments/turn-detection/kvoice_td/hybrid.py) | Standalone zero-PyTorch / zero-Transformers `KVoiceHybridTurnDetector` runtime |
| [`experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md`](experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md) | Full Phase 3.5 dual-scorecard evaluation & ablation report |
| [`experiments/turn-detection/README.md`](experiments/turn-detection/README.md) | Training, data preparation, evaluation, and export commands |
