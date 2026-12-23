import fsp from 'node:fs/promises';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { readBundlePolicy, verifyBundleFiles } from './manifest.mjs';
import { assertOrtModule, createOrtSession, releaseOrtSession } from './ort-utils.mjs';
import {
  WHISPER_N_FRAMES,
  WHISPER_N_MELS,
  WHISPER_RING_SAMPLES,
  WhisperMelExtractor,
} from './whisper-mel.mjs';

export const TURN_FRAME_SAMPLES = 320; // 20 ms @ 16 kHz

/**
 * Create a standalone KVoice Hybrid Turn Detector (F3-Plus: B2 Causal Sentinel + A1 Selective INT8 Judge).
 * Matches Python `KVoiceHybridTurnDetector` outputs within `<= 1e-4` tolerance on `test_vectors.json`.
 */
export async function createTurnDetector({
  ort,
  bundleDir,
  profile,
  threads = 1,
  provider = 'cpu',
  verifySha256 = true,
}) {
  assertOrtModule(ort);
  const policyDoc = await readBundlePolicy(bundleDir);
  const profileName = profile ?? policyDoc.default_profile ?? 'balanced';
  const profileCfg = policyDoc.profiles?.[profileName];
  if (!profileCfg) {
    const available = Object.keys(policyDoc.profiles ?? {}).join(', ');
    throw new Error(`Unknown profile "${profileName}". Available: ${available}`);
  }

  const requiredKeys = ['sentinel_b1', 'judge_a1', 'whisper_mel_filters'];
  if (verifySha256) {
    const keysToVerify = policyDoc.files?.vad_silero
      ? [...requiredKeys, 'vad_silero']
      : requiredKeys;
    await verifyBundleFiles(bundleDir, policyDoc, keysToVerify);
  }

  const sentinelPath = path.join(bundleDir, policyDoc.files.sentinel_b1.filename);
  const judgePath = path.join(bundleDir, policyDoc.files.judge_a1.filename);
  const melPath = path.join(bundleDir, policyDoc.files.whisper_mel_filters.filename);

  const [sentinelSession, judgeSession, melBytes] = await Promise.all([
    createOrtSession(ort, sentinelPath, { threads, provider }),
    createOrtSession(ort, judgePath, { threads, provider }),
    fsp.readFile(melPath),
  ]);

  const melExtractor = new WhisperMelExtractor(melBytes);
  const judgeInputName = judgeSession.inputNames[0] ?? 'input_features';
  const hiddenDim =
    Number(policyDoc.files.sentinel_b1?.inputs?.h0?.shape?.[1]) || 256;
  const feStateDim =
    Number(policyDoc.files.sentinel_b1?.inputs?.fe_state?.shape?.[1]) || 240;

  const minSilenceMs = Number(profileCfg.min_silence_ms);
  const maxWaitMs = Number(profileCfg.max_wait_ms);
  const b1Gate = Number(profileCfg.b1_gate);
  const wA = Number(profileCfg.w_a);
  const wB = Number(profileCfg.w_b);
  const thrFused = Number(profileCfg.thr_fused);

  let feState = new Float32Array(feStateDim);
  let h0 = new Float32Array(hiddenDim);
  let h1 = new Float32Array(hiddenDim);
  let ring = new Float32Array(WHISPER_RING_SAMPLES);
  let remainder = new Float32Array(0);
  let samplesSeen = 0;
  let lastPB1 = 0.0;
  let turnGeneration = 0;

  function reset() {
    feState = new Float32Array(feStateDim);
    h0 = new Float32Array(hiddenDim);
    h1 = new Float32Array(hiddenDim);
    ring = new Float32Array(WHISPER_RING_SAMPLES);
    remainder = new Float32Array(0);
    samplesSeen = 0;
    lastPB1 = 0.0;
    turnGeneration += 1;
  }

  // Initialize turnGeneration = 1 (matching Python KVoiceHybridTurnDetector.__init__ calling reset())
  reset();

  async function feedPcm20ms(chunk320) {
    if (chunk320.length !== TURN_FRAME_SAMPLES) {
      throw new RangeError(
        `feedPcm20ms expects ${TURN_FRAME_SAMPLES} samples (20ms @ 16kHz), got ${chunk320.length}`,
      );
    }

    // Shift 8s ring buffer left by 320 samples and append chunk320
    ring.copyWithin(0, TURN_FRAME_SAMPLES);
    ring.set(chunk320, WHISPER_RING_SAMPLES - TURN_FRAME_SAMPLES);
    samplesSeen += TURN_FRAME_SAMPLES;

    const outputs = await sentinelSession.run({
      audio_chunk: new ort.Tensor('float32', chunk320, [1, TURN_FRAME_SAMPLES]),
      fe_state: new ort.Tensor('float32', feState, [1, feStateDim]),
      h0: new ort.Tensor('float32', h0, [1, hiddenDim]),
      h1: new ort.Tensor('float32', h1, [1, hiddenDim]),
    });

    const pTensor = outputs.p_end ?? outputs[sentinelSession.outputNames[0]];
    const feTensor = outputs.new_fe_state ?? outputs[sentinelSession.outputNames[1]];
    const h0Tensor = outputs.new_h0 ?? outputs[sentinelSession.outputNames[2]];
    const h1Tensor = outputs.new_h1 ?? outputs[sentinelSession.outputNames[3]];

    lastPB1 = Number(pTensor.data[0]);
    feState = new Float32Array(feTensor.data);
    h0 = new Float32Array(h0Tensor.data);
    h1 = new Float32Array(h1Tensor.data);
    return lastPB1;
  }

  /**
   * Feed arbitrary-length 16 kHz Float32 PCM; carries unconsumed tail (< 320 samples) causally
   * with zero future-silence padding.
   */
  async function feedPcm(pcm16k) {
    if (!pcm16k || pcm16k.length === 0) {
      return lastPB1;
    }
    const combined = new Float32Array(remainder.length + pcm16k.length);
    combined.set(remainder, 0);
    combined.set(pcm16k, remainder.length);

    const nFull = Math.floor(combined.length / TURN_FRAME_SAMPLES);
    for (let i = 0; i < nFull; i++) {
      await feedPcm20ms(
        combined.subarray(i * TURN_FRAME_SAMPLES, (i + 1) * TURN_FRAME_SAMPLES),
      );
    }
    remainder = combined.slice(nFull * TURN_FRAME_SAMPLES);
    return lastPB1;
  }

  function getAudioWindow8s() {
    return ring.slice();
  }

  async function scoreJudgeNow() {
    const t0 = performance.now();
    const feats = melExtractor.extract(ring);
    const outputs = await judgeSession.run({
      [judgeInputName]: new ort.Tensor('float32', feats, [1, WHISPER_N_MELS, WHISPER_N_FRAMES]),
    });
    const outTensor = outputs.p_end ?? outputs[judgeSession.outputNames[0]];
    const pA1 = Number(outTensor.data[0]);
    const latencyMs = performance.now() - t0;
    return { pA1, latencyMs };
  }

  async function checkPause({
    vadSilenceMs,
    speechResumedDuringEval = false,
    expectedGeneration,
  }) {
    const gen = turnGeneration;
    if (
      speechResumedDuringEval ||
      (expectedGeneration !== undefined && expectedGeneration !== gen)
    ) {
      return {
        shouldEnd: false,
        reason: 'stale_discarded',
        pB1: lastPB1,
        pA1: null,
        pFused: null,
        judgeCalled: false,
        judgeLatencyMs: 0.0,
        turnGeneration: gen,
      };
    }

    if (vadSilenceMs >= maxWaitMs) {
      return {
        shouldEnd: true,
        reason: 'timeout',
        pB1: lastPB1,
        pA1: null,
        pFused: null,
        judgeCalled: false,
        judgeLatencyMs: 0.0,
        turnGeneration: gen,
      };
    }

    if (vadSilenceMs < minSilenceMs) {
      return {
        shouldEnd: false,
        reason: 'min_silence_wait',
        pB1: lastPB1,
        pA1: null,
        pFused: null,
        judgeCalled: false,
        judgeLatencyMs: 0.0,
        turnGeneration: gen,
      };
    }

    if (lastPB1 < b1Gate) {
      return {
        shouldEnd: false,
        reason: 'b1_veto',
        pB1: lastPB1,
        pA1: null,
        pFused: null,
        judgeCalled: false,
        judgeLatencyMs: 0.0,
        turnGeneration: gen,
      };
    }

    const { pA1, latencyMs } = await scoreJudgeNow();

    // Re-check causal generation after async ONNX inference
    if (turnGeneration !== gen) {
      return {
        shouldEnd: false,
        reason: 'stale_discarded',
        pB1: lastPB1,
        pA1: null,
        pFused: null,
        judgeCalled: true,
        judgeLatencyMs: Number(latencyMs.toFixed(2)),
        turnGeneration,
      };
    }

    const pFused = wA * pA1 + wB * lastPB1;
    const shouldEnd = pFused >= thrFused;
    return {
      shouldEnd,
      reason: shouldEnd ? 'hybrid_confirm' : 'judge_wait',
      pB1: lastPB1,
      pA1,
      pFused,
      judgeCalled: true,
      judgeLatencyMs: Number(latencyMs.toFixed(2)),
      turnGeneration: gen,
    };
  }

  async function dispose() {
    await Promise.all([
      releaseOrtSession(sentinelSession),
      releaseOrtSession(judgeSession),
    ]);
  }

  return {
    bundleId: policyDoc.bundle_id ?? 'kvoice-turn-hybrid',
    profileName,
    policy: policyDoc,
    get turnGeneration() {
      return turnGeneration;
    },
    get lastPB1() {
      return lastPB1;
    },
    get samplesSeen() {
      return samplesSeen;
    },
    feedPcm20ms,
    feedPcm,
    getAudioWindow8s,
    scoreJudgeNow,
    checkPause,
    reset,
    dispose,
  };
}
