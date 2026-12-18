<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="KVoice — Know When to Speak. Never Interrupt." src="docs/assets/hero-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://huggingface.co/icetomoyo/kvoice-turn-hybrid-v2-clean"><img alt="HuggingFace Weights" src="https://img.shields.io/badge/HuggingFace-Weights%20(17.26%20MB)-FFD21E?style=flat-square&logo=huggingface&logoColor=14161A" /></a>
  <a href="https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid-v2-clean"><img alt="ModelScope Mirror" src="https://img.shields.io/badge/ModelScope-China%20Mirror-624AFF?style=flat-square" /></a>
  <a href="LICENSE"><img alt="License MPL-2.0 Zero-SA" src="https://img.shields.io/badge/License-MPL--2.0%20%C2%B7%20Zero--SA-15803D?style=flat-square" /></a>
  <img alt="Runtime Zero PyTorch" src="https://img.shields.io/badge/Runtime-Zero%20PyTorch-171717?style=flat-square" />
  <img alt="Languages zh en zh-en" src="https://img.shields.io/badge/Languages-zh%20%C2%B7%20en%20%C2%B7%20zh--en-0369A1?style=flat-square" />
  <img alt="CPU Load under 0.9 percent" src="https://img.shields.io/badge/CPU%20Load-%3C%200.9%25%201--Core-0F766E?style=flat-square" />
</p>

<p>
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#zero-barge-in">Zero-Barge-In</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#project-scope">Licensing &amp; Scope</a>
</p>

</div>

---

**KVoice** is a local-first speech infrastructure project anchored by **`kvoice-turn-hybrid-v2-clean`** (`v0.2.1`) — a **100% Zero-SA commercial-ready**, edge-native **Mandarin / English / Code-Switching (`zh-en`)** end-of-turn detector in a single **`17.26 MB`** offline ONNX bundle (**including bundled `silero-vad.onnx`, zero KVoice server, zero PyTorch, zero Transformers**) — alongside KVoice's unified OpenAI-compatible local Audio Gateway specification.

| Strict Blind AUC &amp; Pair Acc | Mandarin Dialogue AUC | Mandarin Self-Corrections | Pure-Silence False Trigger |
|:---:|:---:|:---:|:---:|
| **`+0.1391` / `81.6%`** | **`0.9587`** | **`0 / 4`** | **`0.0%`** |
| `0.7862` vs `0.6471` Smart Turn (`zh +0.1575`) | Beats `Smart Turn v3.2` (`0.9485`) | Zero barge-ins (vs `3 / 4` Smart Turn) | 100% CF gate pass (vs `23.3%` fail) |

---

<h2 id="benchmarks">Head-to-Head Benchmarks</h2>

Evaluated on a strictly frozen, **3-axis zero-leakage** (speaker / session / script-family) benchmark on single-thread CPU across **26 independent sessions**, **463 strict same-speaker equal-pause pairs** (100% zero-shot on `ASCEND`), **351 external human-AI dialogue clips (`ext_smart_turn_test`)**, and **real KBot Mandarin replay**:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg" />
  <img alt="KVoice Head-to-Head Benchmark Comparison" src="docs/assets/benchmarks-light.svg" width="100%" />
</picture>

<br />

<details>
<summary><strong>View Full 13-Metric Benchmark &amp; Ablation Table (Single-Thread CPU, 100% Zero-SA)</strong></summary>

<br />

| Metric | `kvoice-turn-hybrid-v2-clean` (`F3-Plus`) | `Smart Turn v3.2` (Open-Source Semantic) | `CueLight Nano` (Open-Source Streaming) | Pure Silence Timer (`900 ms`) |
|---|---:|---:|---:|---:|
| **Commercial License Purity** | **100% Zero-SA (`MIT + Apache-2.0 + CC-BY-4.0`) ✅** | `BSD-2 + CC-BY-4.0` ✅ | `Apache-2.0` ✅ | N/A |
| **Strict 463-Pair Blind AUC (Overall / Pair Acc)** | **`0.7862` (`81.6%`)** | `0.6471` (`65.3%`) | `0.6123` (`62.4%`) | `0.5000` (`50.0%`) |
| **Strict Blind AUC — Mandarin (`zh`)** | **`0.7489`** (`+0.1575`) | `0.5914` | `0.587` | `0.500` |
| **Strict Blind AUC — English (`en`)** | **`0.8070`** (`+0.1280`) | `0.679` | `0.609` | `0.500` |
| **Strict Blind AUC — Code-Switch (`zh-en`, Zero-Shot)** | **`0.7906`** (`+0.0216`) | `0.769` | `0.770` | `0.500` |
| **External Human-AI Dialogue AUC (`zh` / Overall)** | **`0.9587`** / **`0.9712`** | `0.9485` / `0.9777` | `0.701` / `0.930` | — |
| **26-Session Mean Wait (`balanced`)** | **`860.6 ms`** (`-134 ms`) | `994.8 ms` | `1010 ms` | `932 ms` |
| **26-Session Early Endpoint Rate (`balanced`)** | **`46.3%`** (**`4.4×`**) | `10.6%` | `6.0%` | `0.0%` |
| **26-Session Turn Barge-In (Model-Only)** | `7.11%` (`3.11%`) | `6.22%` (`1.78%`) | `5.33%` (`0.67%`) | `8.44%` (`0.00%`) |
| **Close-Talk 1-on-1 (`snappy_assistant`) Wait / Barge-In** | **`631.5 / 434 ms`** (`60%` early, **`4.13%` BR**) | `776 / 832 ms` (`25.5%`, `8.26%` BR) | `714 / 832 ms` (`30.5%`) | — |
| **KBot Mandarin Self-Correction Barge-In** | **`0 / 4` ✅** | `3 / 4` (`>= 0.98`) ❌ | `0 / 4` ✅ | — |
| **Dual-Command Premature Split Rate** | **`0.0%` ✅** | `0.0%` ✅ | `25.0%` ❌ | `0.0%` |
| **Pure-Silence / Pause-Only False Trigger** | **`0.0%` (CF Gate PASS ✅)** | `23.3%` (CF Gate FAIL ❌) | `0.0%` (CF Gate PASS ✅) | — |
| **Offline Bundle Size / CPU Cost (1T, incl. Silero VAD)** | **`17.26 MB`** / `~0.50 CPU-s/min` | `8.28 MB` / `0.30 CPU-s/min` | `1.46 MB` / `~0.27 CPU-s/min` | `0 MB` |

</details>

> **Why `1 + 1 > 2`?** Trained on **100% Zero-SA data** (`64` Smart Turn shards + `70` AISHELL-4 meetings + `28` AMI shards, zero `ASCEND`), our causally distilled **B2-Clean-Full** sentinel (`0.6641` AUC, `zh +0.070` over non-distilled B1) and full 4-layer unfrozen **A1-Clean-Full (`L2_fc2` selective INT8)** judge (`0.7856` AUC) fuse to **`0.7862` AUC / `81.64%` pair accuracy** on the 463 strict blind pairs (`source_only = 0.5000`), surpass `Smart Turn v3.2` on Mandarin human-AI dialogue (**`0.9587`** vs `0.9485`), and pass every behavioral counterfactual gate that standalone Whisper classifiers fail.

---

<h2 id="zero-barge-in">No Mid-Sentence Interruptions. Zero Silence False Triggers.</h2>

Open-source turn detectors face a painful tradeoff: tiny audio-only models (like **CueLight Nano**) lack Mandarin/code-switch semantics and split dual commands (`25.0%`), while Whisper-based classifiers (like **Smart Turn v3.2**) interrupt mid-sentence Mandarin hesitations and misfire on pure silence (`23.3%`). **`kvoice-turn-hybrid-v2-clean`** eliminates both failure modes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/safety-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/safety-light.svg" />
  <img alt="Mandarin Self-Correction Anti-Barge-In and Counterfactual Safety Gates" src="docs/assets/safety-light.svg" width="100%" />
</picture>

- **Zero Mandarin Self-Correction Barge-Ins**: On real KBot rhythm replay (mid-sentence pauses, restarts, and revisions), `kvoice-turn-hybrid-v2-clean` triggers **`0 / 4`** interruptions while Smart Turn v3.2 interrupts **`3 / 4`** times at `>= 0.98` confidence.
- **100% Counterfactual & Noise Robustness**: Replacing pause acoustics with matched-energy Gaussian noise or feeding pure silence triggers **`0.0%`** false endpoints (vs Smart Turn v3.2's **`23.3%`** failure rate), and dual-command playback across `500 / 800 / 1000 / 1500 ms` gaps stays at **`0.0%`** premature splits (`100%` clean split at `1500 ms`).
- **Half the Barge-In, Nearly Half the Median Wait in 1-on-1 Close-Talk**: With `snappy_assistant`, zero-shot bilingual close-talk hits **`434 ms` median** (`631.5 ms` mean, `60.0%` early endpoint) at only **`4.13%` turn barge-in (`1.65%` model-only)** — half of Smart Turn v3.2's `8.26%` barge-in while `398 ms` faster at median.

---

<h2 id="architecture">F3-Plus Unified Hybrid Architecture (Bundled Silero VAD)</h2>

Everything needed for offline voice endpointing ships inside one self-contained `17.26 MB` directory — including **`silero-vad.onnx`** (`2.14 MB` MIT) so host clients do not suffer from energy-only VAD noise lockups:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="KVoice F3-Plus Unified Hybrid Architecture" src="docs/assets/architecture-light.svg" width="100%" />
</picture>

- **Bundled Neural VAD (`silero-vad.onnx`)**: `2.14 MB` MIT (`0.082 ms / 32 ms` frame), lifting normal room-noise silence detection from `39.7%–55.0%` (energy-only VAD) to **`95.9%–97.4%`**.
- **Always-On Distilled Sentinel (`B2`)**: Runs every `20 ms` (`3.31 MB` FP32 GRU, `0.094 ms` P95/step) and immediately vetoes **`64.2%`** of pauses (`p_b2 < 0.35`) without waking the semantic model.
- **On-Demand Semantic Judge (`A1`)**: Wakes on only `~36%` of pauses (`11.75 MB` selective INT8 with FP32 attention + head + outlier layer `L2_fc2`, `35.1 ms` median/call, `5.1×` lower quantization error), protected by a strict **Causal Guard** that discards stale scores if speech resumes during inference.
- **Real-Time Stress Verified**: Total compute including Silero VAD is **`~0.50 CPU-s / audio-min`** (`< 0.9%` 1-core CPU, `~68 MB` delta RSS), with **`0 / 3,000` missed 20 ms deadlines** under 4-thread concurrent ASR saturation and **30 minutes (`90,000` steps)** continuous streaming verified drift- and NaN-free.

---

<h2 id="quick-start">60-Second Quick Start (Zero PyTorch)</h2>

### 1. Download the Pretrained Zero-SA Bundle (`17.26 MB`, 2 Seconds)

Pull the complete offline bundle (`silero-vad.onnx` + 2 ONNX turn models + Mel filterbank + locked `policy.json` + SHA-256 + `test_vectors.json`) from [HuggingFace](https://huggingface.co/icetomoyo/kvoice-turn-hybrid-v2-clean) or [ModelScope](https://modelscope.cn/models/icetomoyo/kvoice-turn-hybrid-v2-clean):

```bash
# Option A: HuggingFace (Global)
hf download icetomoyo/kvoice-turn-hybrid-v2-clean --local-dir ./kvoice-turn-hybrid-v2-clean

# Option B: ModelScope (China fast mirror)
modelscope download --model icetomoyo/kvoice-turn-hybrid-v2-clean --local_dir ./kvoice-turn-hybrid-v2-clean
```

*(Or reproduce locally from source via `cd experiments/turn-detection && python package_hybrid_release.py --variant v2-clean`.)*

### 2. Run Offline Inference (Python — `numpy` + `onnxruntime` Only)

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "./kvoice-turn-hybrid-v2-clean",
    profile="balanced",   # or "snappy_assistant" for snappy 1-on-1 close-talk
    threads=1,
    verify_sha256=True,
)

# 1. Audio callback: every 20 ms (320 float32 samples @ 16 kHz in [-1, 1])
p_b2 = detector.feed_pcm_20ms(pcm_320)

# 2. When bundled silero-vad.onnx reports silence:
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

### 3. Verify Release Integrity &amp; Zero-SA Compliance Tests

```powershell
$env:PYTHONPATH = "experiments/turn-detection"
python experiments/turn-detection/tests/test_hybrid_release.py
```

> **TypeScript / Node / Rust / C++ Integration**: Complete ONNX tensor contracts (including `silero-vad.onnx` hysteresis parameters), the 20-line pure Whisper 80-Mel formula using `whisper_mel_filters.bin`, and golden `test_vectors.json` validation are documented in [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md).

---

<h2 id="project-scope">Project Scope, Honest Limitations &amp; Commercial Licensing</h2>

| Module | Status | Overview |
|---|---|---|
| **`kvoice-turn-hybrid-v2-clean` (`v0.2.1`)** | **Commercial Ready (100% Zero-SA)** | **100% ShareAlike-free &amp; NonCommercial-free** (`MIT + Apache-2.0 + CC-BY-4.0`) causally distilled bundle (`17.26 MB`, incl. `silero-vad.onnx`): **`81.6%` pair acc / `0.786` strict blind AUC** (`zh 0.749`), **`0.971` dialogue AUC (`zh 0.959` beating Smart Turn)**, `861 ms` balanced wait (`4.4×` early endpoint), **`632 ms` (`434 ms` median) / `4.13%` BR** close-talk `snappy`, `0/4` Mandarin self-corrections, and **CF gate PASS (`0.0%` pure silence)**. |
| **Unified OpenAI Audio Gateway** | **Design &amp; Spec** | Architecture &amp; HTTP contract in [`docs/`](docs/README.md) for accessing local speech models, LAN services, and authorized cloud providers through a single OpenAI-compatible interface. |

### Open-Source License (`MPL-2.0`) &amp; Zero-SA Data Provenance

- **Project License**: Licensed under the **Mozilla Public License 2.0 ([`LICENSE`](LICENSE))** — file-level copyleft: modifications to existing KVoice files must be shared under `MPL-2.0`, while embedding or calling KVoice and its `v2-clean` ONNX weights inside closed-source commercial applications is fully permitted with standard attribution ([`NOTICE`](NOTICE)).
- **100% ShareAlike-Free (`zero_sharealike_verified: true`) &amp; NonCommercial-Free (`zero_noncommercial_verified: true`)**: Every weight and training sample in `kvoice-turn-hybrid-v2-clean` is built exclusively from permissive/attribution-only upstream assets — **closed-source commercial bundling requires standard attribution notices only**:
  - `snakers4/silero-vad` v5 — **MIT**
  - `openai/whisper-tiny` — **MIT**
  - `AISHELL/AISHELL-4` (`70` training meetings) — **Apache-2.0**
  - `pipecat-ai/smart-turn-data-v3.2-train` (`64` shards) — **CC-BY-4.0**
  - `edinburghcstr/ami` (`28` IHM training shards) — **CC-BY-4.0**
- **Strict Exclusion of ShareAlike Corpora**: No private user voice recordings were collected or used. `CAiRE/ASCEND` (`CC-BY-SA-4.0`) is **completely excluded from all `v2-clean` training (`0` clips)** and is used solely as an untouched zero-shot blind evaluation benchmark.

### Honest Limitations

- **Always pair with bundled `silero-vad.onnx` (do not attach to energy-only VAD)**: On 415 real turn-ends, energy-only VAD got stuck on `33%–44%` of normal `-47 dBFS` room-noise pauses, whereas bundled `silero-vad.onnx` (`2.14 MB` MIT, `0.082 ms/32 ms`) cleanly reached `97.4%` close-talk / `95.9%` far-field silence detection.
- **Far-field reverberant multi-speaker rooms**: On 4–8 speaker far-field Mandarin conference recordings (`AISHELL-4`), the model intentionally stays conservative and safely falls back to the `1000 ms` timeout to prevent false interruptions.
- **Minimum silence floor**: Do not set `min_silence_ms < 350 ms`. Ship with `balanced` (`550 ms / 1000 ms`) by default and offer `snappy_assistant` (`350 ms / 850 ms`) for close-talk single-speaker commands.

---

## Repository Navigation

| Path | Description |
|---|---|
| [`experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md`](experiments/turn-detection/KBOT_INTEGRATION_GUIDE.md) | Complete offline KBot integration contract (`v2-clean`), tensor specs &amp; release checklist |
| [`experiments/turn-detection/kvoice_td/hybrid.py`](experiments/turn-detection/kvoice_td/hybrid.py) | Standalone zero-PyTorch / zero-Transformers `KVoiceHybridTurnDetector` runtime |
| [`experiments/turn-detection/README.md`](experiments/turn-detection/README.md) | Zero-SA data preparation, training, distillation, evaluation, and export commands |
| [`experiments/turn-detection/reports/PHASE3_5_FINAL_SUMMARY.md`](experiments/turn-detection/reports/PHASE3_5_FINAL_SUMMARY.md) | Historical Phase 1–3.5 research &amp; ablation archive |
| [`docs/README.md`](docs/README.md) | KVoice unified OpenAI-compatible Audio Gateway design &amp; specification |
| [`docs/research/turn-detection-training.md`](docs/research/turn-detection-training.md) | Original A/B turn-detection training research specification |
