<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="KVoice — Know When to Speak. Never Interrupt." src="docs/assets/hero-light.svg" width="100%" />
</picture>

<br />

<p>
  <img alt="Offline Bundle 13.44 MB ONNX" src="https://img.shields.io/badge/Offline%20Bundle-13.44%20MB%20ONNX-0062CC?style=flat-square" />
  <img alt="Runtime Zero PyTorch" src="https://img.shields.io/badge/Runtime-Zero%20PyTorch-171717?style=flat-square" />
  <img alt="Languages zh en zh-en" src="https://img.shields.io/badge/Languages-zh%20%C2%B7%20en%20%C2%B7%20zh--en-15803D?style=flat-square" />
  <img alt="CPU Load under 0.5 percent" src="https://img.shields.io/badge/CPU%20Load-%3C%200.5%25%201--Core-0F766E?style=flat-square" />
</p>

<p>
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#zero-barge-in">Zero-Barge-In</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#project-scope">Project Scope</a>
</p>

</div>

---

**KVoice** is a local-first speech infrastructure project anchored by **`kvoice-turn-hybrid-v1`** — a ready-to-ship, edge-native **Mandarin / English / Code-Switching (`zh-en`)** end-of-turn detector in a single **`13.44 MB`** offline ONNX bundle (**zero KVoice server, zero PyTorch, zero Transformers**) — alongside KVoice's unified OpenAI-compatible local Audio Gateway specification.

| Strict Blind AUC Lead | Early Endpoint Rate | Mandarin Self-Corrections | Pure-Silence False Trigger |
|:---:|:---:|:---:|:---:|
| **`+0.1474`** | **`5.8×`** | **`0 / 4`** | **`0.0%`** |
| `0.7945` vs `0.6471` Smart Turn | `61.9%` vs `10.6%` · **`-179 ms`** faster | Zero barge-ins (vs `3 / 4` Smart Turn) | 100% CF gate pass (vs `23.3%` fail) |

---

<h2 id="benchmarks">Head-to-Head Benchmarks</h2>

Evaluated on a strictly frozen, **3-axis zero-leakage** (speaker / session / script-family) benchmark on single-thread CPU across **26 independent sessions**, **463 strict same-speaker equal-pause pairs**, **351 external human-AI dialogue clips (`ext_smart_turn_test`)**, and **real KBot Mandarin replay**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg" />
  <img alt="KVoice Head-to-Head Benchmark Comparison" src="docs/assets/benchmarks-light.svg" width="100%" />
</picture>

<br />

<details>
<summary><strong>View Full 13-Metric Benchmark &amp; Ablation Table (Single-Thread CPU)</strong></summary>

<br />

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

</details>

> **Why `1 + 1 > 2`?** Even against our own standalone component models on the same 463 strict blind pairs (`source_only = 0.5000`), the hybrid score (**`0.7945`** AUC, `zh 0.7478`) beats both standalone **A1-Assistant SelINT8** (`0.7828`, `zh 0.7271`) and standalone **B1-3.0 h256** (`0.6933`, `zh 0.6792`), while passing every behavioral counterfactual gate that standalone Whisper classifiers fail.

---

<h2 id="zero-barge-in">No Mid-Sentence Interruptions. Zero Silence False Triggers.</h2>

Open-source turn detectors face a painful tradeoff: tiny audio-only models (like **CueLight Nano**) lack Mandarin/code-switch semantics and split dual commands (`25.0%`), while Whisper-based classifiers (like **Smart Turn v3.2**) interrupt mid-sentence Mandarin hesitations and misfire on pure silence (`23.3%`). **`kvoice-turn-hybrid-v1`** eliminates both failure modes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/safety-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/safety-light.svg" />
  <img alt="Mandarin Self-Correction Anti-Barge-In and Counterfactual Safety Gates" src="docs/assets/safety-light.svg" width="100%" />
</picture>

- **Zero Mandarin Self-Correction Barge-Ins**: On real KBot rhythm replay (mid-sentence pauses, restarts, and revisions), `kvoice-turn-hybrid-v1` triggers **`0 / 4`** interruptions while Smart Turn v3.2 interrupts **`3 / 4`** times at `>= 0.98` confidence.
- **100% Counterfactual & Noise Robustness**: Replacing pause acoustics with matched-energy Gaussian noise or feeding pure silence triggers **`0.0%`** false endpoints (vs Smart Turn v3.2's **`23.3%`** failure rate), and dual-command playback across `500 / 800 / 1000 / 1500 ms` gaps stays at **`0.0%`** premature splits.
- **Snappy When It Matters**: In close-talk 1-on-1 mode (`snappy_assistant`), mean wait drops to **`554 ms`** (**`411 ms` median**, **`77%`** early endpointing).

---

<h2 id="architecture">F3-Plus Unified Hybrid Architecture</h2>

Keep your existing VAD (e.g., Silero VAD) completely untouched. `kvoice-turn-hybrid-v1` drops cleanly between microphone PCM capture and VAD silence endpointing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="KVoice F3-Plus Unified Hybrid Architecture" src="docs/assets/architecture-light.svg" width="100%" />
</picture>

- **Always-On Sentinel (`B1`)**: Runs every `20 ms` (`3.31 MB` FP32 GRU, `0.094 ms` P95/step) and immediately vetoes **`72.9%`** of pauses (`p_b1 < 0.65`) without waking the semantic model.
- **On-Demand Semantic Judge (`A1`)**: Wakes on only `~27%` of pauses (`10.06 MB` selective INT8, `27.4 ms` P95/call), protected by a strict **Causal Guard** that discards stale scores if speech resumes during inference.
- **Real-Time Stress Verified**: Total compute is **`~0.31 CPU-s / audio-min`** (`< 0.5%` 1-core CPU, `~60 MB` delta RSS), with **`0 / 3,000` missed 20 ms deadlines** under 4-thread concurrent ASR saturation and **30 minutes (`90,000` steps)** continuous streaming verified drift- and NaN-free.

---

<h2 id="quick-start">60-Second Quick Start (Zero PyTorch)</h2>

### 1. Build or Locate the Self-Contained Release Bundle

Reproduce the `13.44 MB` offline bundle (2 ONNX models, Mel filterbank binary, locked `policy.json`, SHA-256 manifest, and cross-language `test_vectors.json`) anytime:

```bash
cd experiments/turn-detection
python package_hybrid_release.py
# Output: experiments/turn-detection/models/release/kvoice-turn-hybrid-v1/
```

### 2. Run Offline Inference (Python — `numpy` + `onnxruntime` Only)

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

### 3. Verify Release Integrity & Regression Suites

```powershell
$env:PYTHONPATH = "experiments/turn-detection"
python experiments/turn-detection/tests/test_hybrid_release.py
```

> **TypeScript / Node / Rust / C++ Integration**: Complete ONNX tensor contracts, the 20-line pure Whisper 80-Mel formula using `whisper_mel_filters.bin`, and golden `test_vectors.json` validation are documented in [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md).

---

<h2 id="project-scope">Project Scope, Honest Limitations &amp; Licensing</h2>

| Module | Status | Overview |
|---|---|---|
| **`kvoice-turn-hybrid-v2-clean` (`v0.2.1`)** | **Commercial Ready (Zero-SA)** | **100% ShareAlike-free** (`MIT + Apache-2.0 + CC-BY-4.0`) distilled bundle (`17.26 MB`, incl. `silero-vad.onnx`): **`81.6%` pair acc / `0.786` strict blind AUC** (zero-shot ASCEND, **`zh 0.749`** beating `v1`!), **`0.971` dialogue AUC (`zh 0.959` beating Smart Turn!)**, `861 ms` balanced wait (`4.4×` early endpoint), **`632 ms` / `4.13%` BR** close-talk `snappy`, `0/4` Mandarin self-corrections, and **CF gate PASS (`0.0%` pure silence)**. |
| **`kvoice-turn-hybrid-v1` (`v0.1.0`)** | **Research Edition** | Peak close-talk bilingual bundle (`13.44 MB`, incl. `CAiRE/ASCEND` `CC-BY-SA-4.0`): `0.795` strict AUC, `816 ms` mean wait, `61.9%` early endpoint. |
| **Unified OpenAI Audio Gateway** | **Design & Spec** | Architecture & HTTP contract in [`docs/`](docs/README.md) for accessing local speech models, LAN services, and authorized cloud providers through a single OpenAI-compatible interface. |

### Honest Limitations & Data Provenance

- **Use bundled `silero-vad.onnx` instead of energy-only VAD**: On 415 real turn-ends, energy-only VAD stuck on `33%–44%` of normal `-47 dBFS` room-noise pauses, whereas `silero-vad.onnx` (`2.14 MB` MIT, `0.082 ms/32 ms`) cleanly reached `97.4%` close-talk / `95.9%` far-field silence detection.
- **Far-field reverberant multi-speaker rooms**: On 4–8 speaker far-field Mandarin conference recordings (`AISHELL-4`), the model intentionally stays conservative (`~25%` early endpointing, safely falling back to `1000 ms`) to prevent false interruptions.
- **Minimum silence floor**: Do not set `min_silence_ms < 350 ms`. Ship with `balanced` (`550 ms / 1000 ms`) by default and offer `snappy_assistant` (`350 ms / 850 ms`) for close-talk single-speaker commands.
- **Data provenance & licenses**: No private user voice data was collected or used. **`kvoice-turn-hybrid-v2-clean` (`v0.2.0`)** is **100% ShareAlike-free and NonCommercial-free** (`snakers4/silero-vad` MIT, `openai/whisper-tiny` MIT, `AISHELL-4` Apache-2.0, `smart-turn-data-v3.2-train` CC-BY-4.0, `AMI` CC-BY-4.0 — standard attribution only for closed-source commercial shipping). The research edition `v1` additionally includes `CAiRE/ASCEND` (`CC-BY-SA-4.0`).

---

## Repository Navigation

| Path | Description |
|---|---|
| [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md) | Complete offline KBot integration contract, tensor specs & release checklist |
| [`experiments/turn-detection/kvoice_td/hybrid.py`](experiments/turn-detection/kvoice_td/hybrid.py) | Standalone zero-PyTorch / zero-Transformers `KVoiceHybridTurnDetector` runtime |
| [`experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md`](experiments/turn-detection/PHASE3_5_FINAL_SUMMARY.md) | Full Phase 3.5 dual-scorecard evaluation & ablation report |
| [`experiments/turn-detection/README.md`](experiments/turn-detection/README.md) | Training, data preparation, evaluation, and export commands |
| [`docs/README.md`](docs/README.md) | KVoice unified OpenAI-compatible Audio Gateway design & specification |
| [`docs/research/turn-detection-training.md`](docs/research/turn-detection-training.md) | Original A/B turn-detection training research specification |
