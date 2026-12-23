import path from 'node:path';
import { readBundlePolicy } from './manifest.mjs';
import { assertOrtModule } from './ort-utils.mjs';
import { createSileroVad } from './silero-vad.mjs';
import { createTurnDetector } from './turn-detector.mjs';

const SAMPLE_RATE = 16000;
const MAX_UTTERANCE_SAMPLES = SAMPLE_RATE * 30; // safety cap for offline utterance buffer

/**
 * Universal modular offline voice frontend pipeline.
 *
 * Composes:
 *   - Optional denoiser plugin (`denoiser`)
 *   - Built-in MIT Silero VAD v5 (from turn bundle when `useBundledVad !== false`)
 *   - Optional customizable KWS plugin (`kws`, e.g. user-enrolled few-shot wake word)
 *   - Core `kvoice-turn-hybrid` turn detector
 *   - Optional offline-on-turn ASR plugin (`asr`)
 */
export async function createVoicePipeline({
  ort,
  turn,
  asr = null,
  kws = null,
  denoiser = null,
}) {
  assertOrtModule(ort);
  if (!turn?.bundleDir) {
    throw new Error('createVoicePipeline requires `turn.bundleDir`');
  }

  const turnDetector = await createTurnDetector({
    ort,
    bundleDir: turn.bundleDir,
    profile: turn.profile,
    threads: turn.threads ?? 1,
    provider: turn.provider ?? 'cpu',
    verifySha256: turn.verifySha256 ?? true,
  });

  const policyDoc = await readBundlePolicy(turn.bundleDir);
  let vad = null;
  if (turn.useBundledVad !== false && policyDoc.files?.vad_silero?.filename) {
    const h = policyDoc.files.vad_silero.recommended_hysteresis ?? {};
    vad = await createSileroVad({
      ort,
      modelPath: path.join(turn.bundleDir, policyDoc.files.vad_silero.filename),
      threads: turn.threads ?? 1,
      provider: turn.provider ?? 'cpu',
      hysteresis: {
        frameSamples: h.frame_samples,
        contextSamples: h.context_samples,
        startThreshold: h.start_threshold,
        startMinFrames: h.start_min_frames,
        endThreshold: h.end_threshold,
      },
    });
  }

  const judgeCooldownMs = turn.judgeCooldownMs ?? 160;
  let audioThroughSamples = 0;
  let lastJudgeCheckAudioMs = -Infinity;
  let utteranceChunks = [];
  let utteranceSamples = 0;

  function appendUtterance(pcm) {
    if (!pcm || pcm.length === 0) return;
    utteranceChunks.push(pcm.slice());
    utteranceSamples += pcm.length;
    while (utteranceSamples > MAX_UTTERANCE_SAMPLES && utteranceChunks.length > 1) {
      const dropped = utteranceChunks.shift();
      utteranceSamples -= dropped.length;
    }
  }

  function flushUtterance() {
    const out = new Float32Array(utteranceSamples);
    let offset = 0;
    for (const c of utteranceChunks) {
      out.set(c, offset);
      offset += c.length;
    }
    utteranceChunks = [];
    utteranceSamples = 0;
    return out;
  }

  function reset() {
    turnDetector.reset();
    if (vad) vad.reset();
    if (kws && typeof kws.reset === 'function') kws.reset();
    if (denoiser && typeof denoiser.reset === 'function') denoiser.reset();
    utteranceChunks = [];
    utteranceSamples = 0;
    lastJudgeCheckAudioMs = -Infinity;
  }

  async function feedPcm(rawPcm16k) {
    if (!rawPcm16k || rawPcm16k.length === 0) {
      return [];
    }
    const pcm = denoiser ? await denoiser.process(rawPcm16k) : rawPcm16k;
    const events = [];
    audioThroughSamples += pcm.length;
    const audioThroughMs = (audioThroughSamples / SAMPLE_RATE) * 1000;

    // 1. Optional customizable KWS plugin
    if (kws) {
      const detections = await kws.feedPcm(pcm);
      for (const det of detections) {
        events.push({
          type: 'wake',
          keyword: det.keyword,
          score: det.score,
          audioThroughMs,
        });
      }
    }

    // 2. Always-on 50 Hz causal sentinel + 8s ring buffer
    await turnDetector.feedPcm(pcm);

    // 3. Built-in Silero VAD & F3-Plus turn decision
    if (vad) {
      const vadSteps = await vad.feedPcm(pcm);
      let speechResumed = false;
      for (const st of vadSteps) {
        if (st.speechStarted) {
          speechResumed = true;
          events.push({ type: 'speech_start', audioThroughMs, vadProb: st.prob });
        }
        if (st.speechEnded) {
          events.push({ type: 'speech_end', audioThroughMs, vadProb: st.prob });
        }
      }

      if (vad.hasSpoken) {
        appendUtterance(pcm);
      }

      if (
        vad.hasSpoken &&
        !vad.isSpeech &&
        vad.vadSilenceMs > 0 &&
        audioThroughMs - lastJudgeCheckAudioMs >= judgeCooldownMs
      ) {
        const gen = turnDetector.turnGeneration;
        const decision = await turnDetector.checkPause({
          vadSilenceMs: vad.vadSilenceMs,
          speechResumedDuringEval: speechResumed,
          expectedGeneration: gen,
        });
        if (decision.judgeCalled) {
          lastJudgeCheckAudioMs = audioThroughMs;
        }
        if (decision.shouldEnd) {
          const utteranceAudio = flushUtterance();
          events.push({
            type: 'turn_end',
            audioThroughMs,
            decision,
            audio: utteranceAudio,
          });
          reset();

          // 4. Optional Offline-on-Turn ASR plugin
          if (asr && utteranceAudio.length > 0) {
            const tr = await asr.transcribe(utteranceAudio);
            events.push({
              type: 'transcript',
              audioThroughMs,
              text: tr.text,
              latencyMs: tr.latencyMs,
              turnGeneration: gen,
            });
          }
        }
      }
    }

    return events;
  }

  async function dispose() {
    await turnDetector.dispose();
    if (vad) await vad.dispose();
    if (asr && typeof asr.dispose === 'function') await asr.dispose();
    if (kws && typeof kws.dispose === 'function') await kws.dispose();
    if (denoiser && typeof denoiser.dispose === 'function') await denoiser.dispose();
  }

  return {
    turnDetector,
    vad,
    get audioThroughMs() {
      return (audioThroughSamples / SAMPLE_RATE) * 1000;
    },
    feedPcm,
    reset,
    dispose,
  };
}
