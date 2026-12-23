import { assertOrtModule, createOrtSession, releaseOrtSession } from './ort-utils.mjs';

const DEFAULT_SAMPLE_RATE = 16000;
const DEFAULT_FRAME_SAMPLES = 512; // 32 ms @ 16 kHz
const DEFAULT_CONTEXT_SAMPLES = 64;
const STATE_SIZE = 2 * 1 * 128;

/**
 * Create a streaming Silero VAD v5 detector using a host-injected `onnxruntime-node`.
 */
export async function createSileroVad({
  ort,
  modelPath,
  threads = 1,
  provider = 'cpu',
  hysteresis = {},
}) {
  assertOrtModule(ort);
  const frameSamples = hysteresis.frameSamples ?? DEFAULT_FRAME_SAMPLES;
  const contextSamples = hysteresis.contextSamples ?? DEFAULT_CONTEXT_SAMPLES;
  const startThreshold = hysteresis.startThreshold ?? 0.5;
  const startMinFrames = hysteresis.startMinFrames ?? 2;
  const endThreshold = hysteresis.endThreshold ?? 0.35;
  const frameMs = (frameSamples / DEFAULT_SAMPLE_RATE) * 1000;

  const session = await createOrtSession(ort, modelPath, { threads, provider });
  const srTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(DEFAULT_SAMPLE_RATE)]), []);

  let state = new Float32Array(STATE_SIZE);
  let context = new Float32Array(contextSamples);
  let remainder = new Float32Array(0);

  let isSpeech = false;
  let hasSpoken = false;
  let consecutiveStartFrames = 0;
  let vadSilenceMs = 0;

  function reset() {
    state = new Float32Array(STATE_SIZE);
    context = new Float32Array(contextSamples);
    remainder = new Float32Array(0);
    isSpeech = false;
    hasSpoken = false;
    consecutiveStartFrames = 0;
    vadSilenceMs = 0;
  }

  async function step(frame512) {
    if (frame512.length !== frameSamples) {
      throw new RangeError(`Silero VAD expects ${frameSamples} samples, got ${frame512.length}`);
    }

    const inputBuf = new Float32Array(contextSamples + frameSamples);
    inputBuf.set(context, 0);
    inputBuf.set(frame512, contextSamples);
    context.set(frame512.subarray(frameSamples - contextSamples));

    const outputs = await session.run({
      input: new ort.Tensor('float32', inputBuf, [1, contextSamples + frameSamples]),
      state: new ort.Tensor('float32', state, [2, 1, 128]),
      sr: srTensor,
    });

    const outProbTensor = outputs.output ?? outputs[session.outputNames[0]];
    const outStateTensor = outputs.stateN ?? outputs[session.outputNames[1]];
    const prob = Number(outProbTensor.data[0]);
    state = new Float32Array(outStateTensor.data);

    let speechStarted = false;
    let speechEnded = false;

    if (!isSpeech) {
      if (prob >= startThreshold) {
        consecutiveStartFrames += 1;
        if (consecutiveStartFrames >= startMinFrames) {
          isSpeech = true;
          hasSpoken = true;
          vadSilenceMs = 0;
          speechStarted = true;
        } else if (hasSpoken) {
          vadSilenceMs += frameMs;
        }
      } else {
        consecutiveStartFrames = 0;
        if (hasSpoken) {
          vadSilenceMs += frameMs;
        }
      }
    } else {
      if (prob < endThreshold) {
        isSpeech = false;
        consecutiveStartFrames = 0;
        vadSilenceMs = frameMs;
        speechEnded = true;
      } else {
        vadSilenceMs = 0;
      }
    }

    return {
      prob,
      isSpeech,
      hasSpoken,
      vadSilenceMs,
      speechStarted,
      speechEnded,
    };
  }

  /**
   * Feed arbitrary-length 16 kHz Float32 PCM; buffers tail remainder strictly without future padding.
   */
  async function feedPcm(pcm16k) {
    if (!pcm16k || pcm16k.length === 0) {
      return [];
    }
    const combined = new Float32Array(remainder.length + pcm16k.length);
    combined.set(remainder, 0);
    combined.set(pcm16k, remainder.length);

    const nFrames = Math.floor(combined.length / frameSamples);
    const results = [];
    for (let i = 0; i < nFrames; i++) {
      const slice = combined.subarray(i * frameSamples, (i + 1) * frameSamples);
      results.push(await step(slice));
    }
    remainder = combined.slice(nFrames * frameSamples);
    return results;
  }

  async function dispose() {
    await releaseOrtSession(session);
  }

  return {
    get frameSamples() {
      return frameSamples;
    },
    get isSpeech() {
      return isSpeech;
    },
    get hasSpoken() {
      return hasSpoken;
    },
    get vadSilenceMs() {
      return vadSilenceMs;
    },
    step,
    feedPcm,
    reset,
    dispose,
  };
}
