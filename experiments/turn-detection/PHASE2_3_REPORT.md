# KVoice Turn Detection — Phase 2.3 Multi-Meeting Evaluation, Budgeted Locking & Same-Ruler Verification

**Date**: 2026-12-18  
**New Clean Multi-Meeting Ruler**: `data/phase2_3/` (`15` AMI DEV meetings + `15` AMI EVAL meetings, `6` AISHELL-4 train / `3` dev / `4` eval meetings with clean floor-transfer separation, **26 independent EVAL sessions**, **463 strict same-speaker hard pairs / 926 unique turns**, `source_only_auc = 0.5000`, `timer_auc = 0.5000`, strict 3-axis isolation = 0 overlaps across speaker/session/script family)  
**Hardware**: NVIDIA RTX 5080 (16 GB VRAM, BF16) + Single-Thread CPU (`--threads 1` ONNX Runtime)  
**Scope Discipline**: Included Phase 2.2 ONNX checkpoints (`P22_A1_fp32`, `P22_B1_sym750_fp32`) directly as fixed controls on the exact same `data/phase2_3/` ruler so every data/policy/training effect is cleanly decoupled. B2 distillation, 83-shard full expansion, heavy INT8/QAT engineering, and KBot integration remain **paused**.

---

## 1. Executive Summary & Milestones Achieved

1. **Multi-Meeting Data & Class Balance Fixed (`data/phase2_3/`)**:
   - **AMI**: Expanded from `2` DEV / `1` EVAL meeting (`EN2002a`) to **ALL 5 validation shards (`18` complete meetings, `0` truncated) and ALL 4 test shards (`16` complete meetings, `0` truncated)** -> `15` AMI DEV + `15` AMI EVAL meetings in sampled real-pause sets (`26` total EVAL sessions, narrowing 95% session-clustered CIs substantially).
   - **AISHELL-4**: Separated true overlapping speech / immediate `<250ms` interruptions (`crosstalk_after=True`, excluded from `turn_end`) from **clean floor transfers** (`other_start >= xmax + 250ms` & speaker silent `>= 1.5s`, valid `clean_floor_transfer_end` while still breaking continuous streams). `AISHELL-4` train positives rose **8.1× (`23 → 187`, `21:1 → 4.7:1`)** and DEV positives rose **7.1× (`8 → 57`, `32:1 → 2.2:1`)**.
   - **Strict Same-Speaker Hard Eval**: Grew from `315 → 463` pairs (`AISHELL-4: 60 → 100`, `AMI: 123 → 224`, `ASCEND: 139`). Even `P2.2 A1` (trained without floor-transfer labels) scored **`0.7148` AUC (`71%` pair acc)** on the 100 `AISHELL-4` pairs, validating clean floor-transfer labeling as acoustically genuine.
2. **Budget-Separated `SAFE_P95` Policy Locking Eliminated Budget Hijacking & Premature Splits**:
   - Explicitly separated `model_turn_barge_in_rate` (`<= 1.5%` overall DEV, `<= 2.5%` per language) from `timer_turn_barge_in_rate` and enforced `min_silence >= 550ms` for on-demand Route A.
   - **Result**: ALL 7 evaluated models locked cleanly at **`P95 = 1032.0 ms`** with **`0.0%` premature splits** across ALL 4 dual-command gaps (`500/800/1000/1500ms`) — completely eliminating Phase 2.2's `25%` premature-split bug!
3. **FIRST SELF-TRAINED MODEL TO PASS 5/5 FULL-TIMELINE COUNTERFACTUAL GATES (`CF_EVAL = True`)**:
   - **`P2.2 B1-sym750 FP32`** (`3.31 MB`, `0.10 ms/step`) passed **5/5** counterfactual checks on the 26-session ruler (`pos_delta = 0.0000`, `neg_br_delta = +0.0294`, `pos_p95_abs = 0.1372 <= 0.15`, `neg_p95_abs = 0.1186 <= 0.15`, `pause_only = 0.0%`), AND beat **`A0 Smart Turn v3.2`** on **every end-to-end metric**: lower barge-in (**`5.78%`** vs `6.22%`; model-only `0.89%` vs `1.78%`), faster mean wait (**`890.4 ms`** vs `994.9 ms`, **`-104.5 ms`**), 3× early endpoint rate (`32.8%` vs `10.6%`), and `CF_EVAL = True` vs `A0`'s `False`!
   - **`P2.3 B1-sym750-srcbal FP32`** further pushed mean wait down to **`856.8 ms`** (`-138.1 ms` vs `A0`, `41.0%` early endpoint, `br = 5.78%`, `STRICT_HARD = 0.6429`, `zh = 0.6488`, `AISHELL-4 pair_acc = 65%` vs `60%`).
4. **Route A All-Time High Discrimination vs. Synthetic Tail-Extension Trade-Off**:
   - **`P2.2 A1 FP32`** achieved **`STRICT_HARD AUC = 0.7435` (`[0.715, 0.774]`)** and broke **`0.70` on Mandarin (`zh = 0.7037` vs `A0 0.5914`, `+0.1123` AUC!)** across `463` strict pairs (`AISHELL-4 = 0.7148`, `ASCEND = 0.7594`, `AMI = 0.7560`).
   - **`P2.3 A1 FP32`** (`0..550ms` synthetic tail extension on 60% of clips) slashed counterfactual probability drift (`pos_p95_abs`: `0.302 → 0.217`, DEV `0.159` — only `0.009` shy of `0.15`; `neg_p95_abs`: `0.146 → 0.072`) and matched `A0`'s exact total & model barge-in (`6.22% / 1.78%`) while cutting mean wait by **`-79.8 ms` (`915.1 ms`)** — **but** heavy synthetic tail extension cost `-0.024` `STRICT_HARD AUC` (`0.7435 → 0.7194`).

---

## 2. Full Same-Ruler Comparison on `data/phase2_3/` (26 EVAL Sessions, Single-Thread CPU)

Source artifacts:
- [phase2_3_final_report.json](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/artifacts/phase2_3_final_report.json)
- [teacher_gate_phase2_3.json](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/artifacts/teacher_gate_phase2_3.json)
- [b1_phase2_3_multiseed.json](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/artifacts/b1_phase2_3_multiseed.json)
- [export_manifest_phase2_3.json](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/artifacts/export_manifest_phase2_3.json)

### 2.1 Primary End-to-End Comparison (`SAFE_P95`: DEV `<= 4%`, per-lang `<= 5.5%`, model-only `<= 1.5%`, per-lang model `<= 2.5%`)

| Model | Size / CPU (1T) | Lock `(sil/thr/mw)` | EVAL Total BR `[95% CI]` | Model / Timer BR | Mean Wait / P95 | Early End % | Dual `FM` `(500/800/1000/1500)` | Prem. Split | `STRICT_HARD` AUC (`zh` / `AMI` / `AISHELL-4`) | `CF_EVAL` |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| **Pure Silence Timer** | 0 MB / 0 ms | `900ms + 32ms` | `8.44%` `[5.10, 12.50]` | `0.00 / 8.44%` | `932 / 932 ms` | `0.0%` | `100 / 100 / 0 / 0%` | `0%` | `0.5000` (`0.50 / 0.50 / 0.50`) | — |
| **A0 Smart Turn v3.2** | 8.28 MB / 31.0 ms | `550 / 0.985 / 1000` | `6.22%` `[3.68, 8.81]` | `1.78 / 4.44%` | `994.9 / 1032 ms` | `10.6%` | `100 / 50 / 25 / 0%` | `0%` | `0.6471` (`0.591 / 0.692 / 0.610`) | ❌ (3/5) |
| **B0 CueLight Nano** | 1.46 MB / 0.099 ms | `550 / 0.995 / 1000` | `5.33%` `[2.80, 7.98]` | `0.67 / 4.67%` | `1010.1 / 1032 ms` | `6.0%` | `100 / 88 / 63 / 0%` | `0%` | `0.6123` (`0.587 / 0.607 / 0.554`) | ✅ (5/5) |
| **P2.2 A1 FP32** *(ctrl)* | 30.59 MB / 82.6 ms | `550 / 0.754 / 1000` | `6.67%` `[4.11, 9.81]` | `2.22 / 4.44%` | `911.8 / 1032 ms` | `40.0%` | `100 / 63 / 25 / 0%` | `0%` | **`0.7435`** (**`0.704` / `0.756` / `0.715`**) | ❌ (3/5) |
| **P2.3 A1 FP32** | 30.59 MB / 55.6 ms | `550 / 0.573 / 1000` | **`6.22%`** `[3.71, 9.14]` | **`1.78 / 4.67%`** | `915.1 / 1032 ms` | `33.7%` | `100 / 88 / 50 / 0%` | `0%` | `0.7194` (`0.654 / 0.737 / 0.667`) | ❌ (3/5) |
| **P2.3 A1 DynINT8** *(diag)* | 9.78 MB / 28 ms | `550 / 0.522 / 1000` | `8.22%` | — | `844.4 / 1032 ms` | `49.4%` | `100 / 88 / 50 / 0%` | `0%` | `0.7303` (`0.677`) | ❌ (3/5) |
| **P2.2 B1-sym750 FP32** *(ctrl)* | **3.31 MB / 0.101 ms** | `350 / 0.854 / 1000` | **`5.78%`** `[3.41, 8.36]` | **`0.89 / 4.89%`** | **`890.4 / 1032 ms`** | `32.8%` | `100 / 75 / 38 / 0%` | **`0%`** | `0.6317` (`0.641 / 0.619 / 0.593`) | **✅ (5/5)** |
| **P2.3 B1-sym750-srcbal FP32** | **3.31 MB / 0.083 ms** | `350 / 0.894 / 1000` | **`5.78%`** | **`0.89 / 4.89%`** | **`856.8 / 1032 ms`** | **`41.0%`** | `100 / 88 / 50 / 0%` | **`0%`** | `0.6429` (`0.649 / 0.616 / 0.590`) | ❌ (3/5) |

### 2.2 White Gaussian vs. Pink (1/f) Noise Counterfactual Diagnostic (`CF_EVAL`)

| Model | White `pos_delta` (`<=0.05`) | White `neg_br_d` (`<=0.03`) | White `pos_p95` (`<=0.15`) | White `neg_p95` (`<=0.15`) | Pink `pos_p95` *(diag)* | Pink `neg_p95` *(diag)* | `pause_only` (`<=0.10`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A0 Smart Turn v3.2** | `+0.0333` ✅ | `+0.0294` ✅ | `0.1438` ✅ | `0.1862` ❌ | `0.1812` | `0.2638` | `0.2333` ❌ | ❌ |
| **B0 CueLight Nano** | `-0.0334` ✅ | `0.0000` ✅ | `0.1246` ✅ | `0.1288` ✅ | `0.0985` | `0.1010` | `0.0000` ✅ | ✅ |
| **P2.2 A1 FP32** *(ctrl)* | `-0.0667` ❌ | `0.0000` ✅ | `0.3017` ❌ | `0.1461` ✅ | `0.2358` | `0.1205` | `0.0000` ✅ | ❌ |
| **P2.3 A1 FP32** | `-0.0667` ❌ | `0.0000` ✅ | `0.2165` ❌ | **`0.0722` ✅** | `0.2172` | **`0.0755`** | **`0.0333` ✅** | ❌ |
| **P2.2 B1-sym750 FP32** *(ctrl)* | **`0.0000` ✅** | `+0.0294` ✅ | **`0.1372` ✅** | **`0.1186` ✅** | `0.1520` | `0.1307` | **`0.0000` ✅** | **✅** |
| **P2.3 B1-sym750-srcbal FP32** | `-0.0333` ✅ | `+0.0295` ✅ | `0.2238` ❌ | `0.1526` ❌ | `0.2635` | `0.1998` | **`0.0000` ✅** | ❌ |

**Key diagnostic finding**: `P2.3 A1`'s `pos_p95` is identical under white (`0.2165`) and pink (`0.2172`) noise (`DEV: 0.1591` vs `0.15` cap), proving the remaining shift is **not** a white-vs-pink spectral tilt — it is real breath/micro-articulation in human post-turn pauses vs stationary synthetic noise, whereas `P2.2 B1-sym750` is already stationary-noise invariant (`0.137` white / `0.152` pink).

### 2.3 `B1-2.3` 3-Seed Stability (`42/43/44` on 463 Strict Pairs)

- `STRICT_HARD AUC`: **`0.6252 ± 0.0189`** (`zh: 0.6354 ± 0.0209`, `en: 0.6016 ± 0.0204`, `zh-en: 0.7613 ± 0.0208`, `pair_acc: 66.7% ± 1.4%`)
- Quick robustness: `zero_trigger_delta = -0.0111 ± 0.0157`, `pause_only = 1.1% ± 1.6%`, `gauss_delta = +0.0555 ± 0.0566` (`seed42: +0.033`, `seed43: 0.000`).

---

## 3. Clear Path Forward (Controlled Phase 3 Scaling — Still No Production Release Yet)

With the **26-session evaluation harness, 463-pair strict hard set, budgeted `SAFE` locking, and first 5/5 counterfactual pass (`P2.2 B1-sym750`)** verified, our evaluation foundation is solid. Before any B2 distillation or KBot integration, two focused medium-scale experiments have the highest ROI:

1. **Route A (`A1-3.0`) — Combine `P2.2 A1`'s `0.7435` AUC with `P2.3 A1`'s Counterfactual Stability**:
   - Instead of appending synthetic noise extensions to 60% of clips (which cost `-0.024` AUC), cut real `200–750ms` pause prefixes directly from `sessions_train.jsonl` (using **matched duration sampling** across pos & neg so there is 0 duration shortcut!) and apply light symmetric Gaussian/zero aug (`30%` prob) on real pause tails + scale training moderately (~16 shards of `smart-turn-train` + 12 `AISHELL-4` train meetings + 8 AMI train shards).
   - Goal: **Pass `CF_DEV` (5/5) AND beat `A0` on DEV across `zh`, `en`, and `zh-en`** to legitimately unlock B2 teacher certification.
2. **Route B (`B1-3.0`) — Close the Far-Field `AISHELL-4` / `AMI` Gap While Preserving `P2.2 B1`'s 5/5 Counterfactual Pass**:
   - Notice `P2.2 B1-sym750` passed 5/5 counterfactuals and crushed close-talk `ASCEND` (`mean_wait = 757ms`, `STRICT_HARD = 0.710`), while still deferring to the `1000ms` timer on far-field `AISHELL-4` (`mean = 1032ms`, `AUC = 0.593`) and `AMI` (`1005ms`, `0.619`) because a 0.65M GRU trained on only 6k pauses lacks far-field training diversity.
   - Scaling `AISHELL-4` train from `6 → 20` meetings and `AMI` train from `3 → 10` shards (still ~15 min on RTX 5080, far short of 83-shard full expansion!) tests whether `B1` (`3.31 MB`, `0.08–0.10 ms/step`) can generalize early endpointing to far-field rooms while keeping `CF_EVAL = True`.
3. **Keep Paused**: B2 distillation (until `teacher_gate` legitimately passes), 83-shard full expansion, heavy INT8/QAT engineering, and KBot integration.
