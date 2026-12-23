import assert from 'node:assert/strict';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import {
  createSileroVad,
  createTurnDetector,
  createVoicePipeline,
  resolveExecutionProviders,
} from '../src/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..', '..');
const BUNDLE_DIR = path.join(
  REPO_ROOT,
  'experiments',
  'turn-detection',
  'models',
  'release',
  'kvoice-turn-hybrid-v2-clean',
);

const CMD14_WAV = path.join(
  REPO_ROOT,
  'experiments',
  'turn-detection',
  '.cache',
  'replay_bundle',
  'cmd14.wav',
);

function generateSine440WithTrailingSilence() {
  const sr = 16000;
  const sineSamples = 12800; // 0.8s
  const silSamples = 9600; // 0.6s
  const buf = new Float32Array(sineSamples + silSamples);
  const omega = Math.fround(2.0 * Math.PI * 440.0);
  const amp = Math.fround(0.2);
  for (let i = 0; i < sineSamples; i++) {
    // Match NumPy 2.0 NEP 50 float32 promotion: `t = np.arange(12800, dtype=np.float32) / 16000; 0.2 * np.sin(2*pi*440*t)`
    const t = Math.fround(i / sr);
    const phase = Math.fround(omega * t);
    buf[i] = Math.fround(amp * Math.fround(Math.sin(phase)));
  }
  return buf;
}

function readWavMonoFloat32(wavPath) {
  const raw = fs.readFileSync(wavPath);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let offset = 12; // skip RIFF header
  let channels = 1;
  let bitsPerSample = 16;
  let audioFormat = 1;
  while (offset + 8 <= raw.byteLength) {
    const id = raw.toString('ascii', offset, offset + 4);
    const size = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    if (id === 'fmt ') {
      audioFormat = view.getUint16(dataStart, true);
      channels = view.getUint16(dataStart + 2, true);
      bitsPerSample = view.getUint16(dataStart + 14, true);
    } else if (id === 'data') {
      const bytesPerSample = bitsPerSample / 8;
      const frameCount = Math.floor(size / (bytesPerSample * channels));
      const out = new Float32Array(frameCount);
      for (let i = 0; i < frameCount; i++) {
        let acc = 0;
        for (let c = 0; c < channels; c++) {
          const pos = dataStart + (i * channels + c) * bytesPerSample;
          if (audioFormat === 3 && bitsPerSample === 32) {
            acc += view.getFloat32(pos, true);
          } else {
            acc += view.getInt16(pos, true) / 32768.0;
          }
        }
        out[i] = acc / channels;
      }
      return out;
    }
    offset = dataStart + size + (size % 2);
  }
  throw new Error(`No data chunk found in WAV: ${wavPath}`);
}

test('resolveExecutionProviders always preserves cpu fallback', () => {
  assert.deepEqual(resolveExecutionProviders('cpu'), ['cpu']);
  assert.deepEqual(resolveExecutionProviders('dml'), ['dml', 'cpu']);
  assert.deepEqual(resolveExecutionProviders('coreml'), ['coreml', 'cpu']);
  assert.ok(resolveExecutionProviders('auto').includes('cpu'));
});

test(
  'kvoice-turn-hybrid-v2-clean matches golden test_vectors.json within 1e-4',
  { skip: !fs.existsSync(BUNDLE_DIR) },
  async () => {
    const vectorsDoc = JSON.parse(
      await fsp.readFile(path.join(BUNDLE_DIR, 'test_vectors.json'), 'utf8'),
    );
    const tol = Number(vectorsDoc.tolerance ?? 1e-4);

    const detector = await createTurnDetector({
      ort,
      bundleDir: BUNDLE_DIR,
      profile: 'balanced',
      threads: 1,
      verifySha256: true,
    });

    try {
      // Vector 1: pure_silence_1s
      const v1 = vectorsDoc.vectors.find((v) => v.name === 'pure_silence_1s');
      assert.ok(v1, 'pure_silence_1s vector must exist');
      detector.reset();
      await detector.feedPcm(new Float32Array(16000));
      const { pA1: v1A1 } = await detector.scoreJudgeNow();
      const dec1 = await detector.checkPause({ vadSilenceMs: v1.vad_silence_ms });

      assert.ok(
        Math.abs(dec1.pB1 - v1.expected_p_b1) <= tol,
        `pure_silence_1s p_b1 mismatch: got ${dec1.pB1}, expected ${v1.expected_p_b1}`,
      );
      assert.ok(
        Math.abs(v1A1 - v1.expected_p_a1) <= tol,
        `pure_silence_1s p_a1 mismatch: got ${v1A1}, expected ${v1.expected_p_a1}`,
      );
      assert.equal(dec1.shouldEnd, v1.expected_decision.should_end);
      assert.equal(dec1.reason, v1.expected_decision.reason);
      assert.equal(dec1.judgeCalled, false);

      // Vector 2: sine_440hz_0.8s_plus_0.6s_silence
      const v2 = vectorsDoc.vectors.find(
        (v) => v.name === 'sine_440hz_0.8s_plus_0.6s_silence',
      );
      assert.ok(v2, 'sine_440hz_0.8s_plus_0.6s_silence vector must exist');
      detector.reset();
      await detector.feedPcm(generateSine440WithTrailingSilence());
      const dec2 = await detector.checkPause({ vadSilenceMs: v2.vad_silence_ms });

      assert.ok(
        Math.abs(dec2.pB1 - v2.expected_p_b1) <= tol,
        `sine p_b1 mismatch: got ${dec2.pB1}, expected ${v2.expected_p_b1}`,
      );
      assert.ok(
        Math.abs(dec2.pA1 - v2.expected_p_a1) <= tol,
        `sine p_a1 mismatch: got ${dec2.pA1}, expected ${v2.expected_p_a1}`,
      );
      assert.ok(
        Math.abs(dec2.pFused - v2.expected_decision.p_fused) <= tol,
        `sine p_fused mismatch: got ${dec2.pFused}, expected ${v2.expected_decision.p_fused}`,
      );
      assert.equal(dec2.shouldEnd, v2.expected_decision.should_end);
      assert.equal(dec2.reason, v2.expected_decision.reason);
      assert.equal(dec2.judgeCalled, true);

      // Arbitrary chunking invariance (137-sample chunks must match full-buffer feed)
      detector.reset();
      const fullSine = generateSine440WithTrailingSilence();
      for (let off = 0; off < fullSine.length; off += 137) {
        await detector.feedPcm(fullSine.subarray(off, Math.min(off + 137, fullSine.length)));
      }
      assert.ok(
        Math.abs(detector.lastPB1 - dec2.pB1) <= 1e-6,
        `Chunking invariance failed: ${detector.lastPB1} vs ${dec2.pB1}`,
      );

      // Causal stale discard guard (generation mismatch & speech resumed)
      const staleBySpeech = await detector.checkPause({
        vadSilenceMs: 700,
        speechResumedDuringEval: true,
      });
      assert.equal(staleBySpeech.reason, 'stale_discarded');
      assert.equal(staleBySpeech.shouldEnd, false);

      const staleByGen = await detector.checkPause({
        vadSilenceMs: 700,
        expectedGeneration: detector.turnGeneration - 1,
      });
      assert.equal(staleByGen.reason, 'stale_discarded');
      assert.equal(staleByGen.shouldEnd, false);

      // Vector 3: real speech cmd14.wav + 0.6s silence (when cached locally)
      const v3 = vectorsDoc.vectors.find((v) => v.name === 'replay_cmd14_plus_0.6s_silence');
      if (v3 && fs.existsSync(CMD14_WAV)) {
        const cmdPcm = readWavMonoFloat32(CMD14_WAV);
        const padded = new Float32Array(cmdPcm.length + 9600);
        padded.set(cmdPcm, 0);
        detector.reset();
        await detector.feedPcm(padded);
        const dec3 = await detector.checkPause({ vadSilenceMs: v3.vad_silence_ms });

        assert.ok(
          Math.abs(dec3.pB1 - v3.expected_p_b1) <= tol,
          `cmd14 p_b1 mismatch: got ${dec3.pB1}, expected ${v3.expected_p_b1}`,
        );
        assert.ok(
          Math.abs(dec3.pA1 - v3.expected_p_a1) <= tol,
          `cmd14 p_a1 mismatch: got ${dec3.pA1}, expected ${v3.expected_p_a1}`,
        );
        assert.ok(
          Math.abs(dec3.pFused - v3.expected_decision.p_fused) <= tol,
          `cmd14 p_fused mismatch: got ${dec3.pFused}, expected ${v3.expected_decision.p_fused}`,
        );
        assert.equal(dec3.shouldEnd, true);
        assert.equal(dec3.reason, 'hybrid_confirm');
      }
    } finally {
      await detector.dispose();
    }
  },
);

test(
  'bundled Silero VAD v5 and pluggable voice pipeline run cleanly on silence and timeout',
  { skip: !fs.existsSync(BUNDLE_DIR) },
  async () => {
    const vad = await createSileroVad({
      ort,
      modelPath: path.join(BUNDLE_DIR, 'silero-vad.onnx'),
      threads: 1,
    });
    try {
      const steps = await vad.feedPcm(new Float32Array(512 * 5));
      assert.equal(steps.length, 5);
      for (const st of steps) {
        assert.ok(st.prob >= 0 && st.prob < 0.2, `Expected low prob on silence, got ${st.prob}`);
        assert.equal(st.isSpeech, false);
      }
      vad.reset();
      assert.equal(vad.hasSpoken, false);
      assert.equal(vad.vadSilenceMs, 0);
    } finally {
      await vad.dispose();
    }

    // Pluggable pipeline smoke test with mock ASR and customizable KWS adapter
    let kwsChunks = 0;
    const pipeline = await createVoicePipeline({
      ort,
      turn: { bundleDir: BUNDLE_DIR, profile: 'balanced', threads: 1, verifySha256: true },
      kws: {
        async feedPcm() {
          kwsChunks += 1;
          return [];
        },
        reset() {},
      },
      asr: {
        async transcribe() {
          return { text: 'mock ok', latencyMs: 12 };
        },
      },
    });
    try {
      const evs = await pipeline.feedPcm(new Float32Array(16000));
      assert.equal(kwsChunks, 1);
      assert.equal(evs.length, 0); // pure silence must produce zero false triggers
      assert.equal(pipeline.audioThroughMs, 1000);
      pipeline.reset();

      // End-to-end speech_start -> speech_end -> turn_end -> transcript on real speech cmd14.wav
      if (fs.existsSync(CMD14_WAV)) {
        const cmdPcm = readWavMonoFloat32(CMD14_WAV);
        const full = new Float32Array(cmdPcm.length + 16000); // +1.0s trailing silence
        full.set(cmdPcm, 0);
        const allEvents = [];
        for (let off = 0; off < full.length; off += 512) {
          const chunk = full.subarray(off, Math.min(off + 512, full.length));
          allEvents.push(...(await pipeline.feedPcm(chunk)));
        }
        const types = allEvents.map((e) => e.type);
        assert.ok(types.includes('speech_start'), `Expected speech_start in ${types}`);
        assert.ok(types.includes('turn_end'), `Expected turn_end in ${types}`);
        assert.ok(types.includes('transcript'), `Expected transcript in ${types}`);
      }
    } finally {
      await pipeline.dispose();
    }
  },
);
