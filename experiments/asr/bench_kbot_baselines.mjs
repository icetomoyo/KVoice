#!/usr/bin/env node
/**
 * Read-only apples-to-apples CPU (4T) benchmark of KBot's locally cached baseline ASR models
 * (`cohere-transcribe-2.0-nano-int8`, `fun-asr-nano-ctc-int8`, `sensevoice-small-int8`)
 * on KVoice's frozen 400-clip multi-environment eval suite.
 */
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EVAL_DIR = path.join(__dirname, 'data', 'eval_frozen');
const OUT_DIR = path.join(__dirname, 'artifacts', 'step2_1_baselines');
const KBOT_MODELS_DIR = path.join(process.env.APPDATA || '', 'KBot', 'voice-models');
const KBOT_WORKBENCH_DIR = 'C:\\Works\\GitProj\\KodaX-AI\\KBot\\product\\workbench';

const requireFromKbot = createRequire(path.join(KBOT_WORKBENCH_DIR, 'package.json'));
// Match KBot Windows DLL safety: preload onnxruntime-node before sherpa-onnx-node
requireFromKbot('onnxruntime-node');
const sherpa = requireFromKbot('sherpa-onnx-node');

function readWavMonoFloat32(wavPath) {
  const raw = fs.readFileSync(wavPath);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let off = 12;
  let channels = 1;
  let bitsPerSample = 16;
  let fmt = 1;
  while (off + 8 <= raw.byteLength) {
    const id = raw.toString('ascii', off, off + 4);
    const sz = view.getUint32(off + 4, true);
    const start = off + 8;
    if (id === 'fmt ') {
      fmt = view.getUint16(start, true);
      channels = view.getUint16(start + 2, true);
      bitsPerSample = view.getUint16(start + 14, true);
    } else if (id === 'data') {
      const bps = bitsPerSample / 8;
      const frames = Math.floor(sz / (bps * channels));
      const out = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        let acc = 0;
        for (let c = 0; c < channels; c++) {
          const p = start + (i * channels + c) * bps;
          acc += fmt === 3 && bitsPerSample === 32
            ? view.getFloat32(p, true)
            : view.getInt16(p, true) / 32768.0;
        }
        out[i] = acc / channels;
      }
      return out;
    }
    off = start + sz + (sz % 2);
  }
  throw new Error(`No data chunk in ${wavPath}`);
}

function makeRecognizer(modelId, threads = 4) {
  const dir = path.join(KBOT_MODELS_DIR, modelId);
  if (!fs.existsSync(dir)) return null;
  if (modelId === 'cohere-transcribe-2.0-nano-int8') {
    return new sherpa.OfflineRecognizer({
      featConfig: { sampleRate: 16000, featureDim: 128 },
      modelConfig: {
        cohereTranscribe: {
          encoder: path.join(dir, 'encoder.onnx'),
          decoder: path.join(dir, 'decoder.onnx'),
          language: 'zh',
          useItn: 0,
          usePunct: 1,
        },
        tokens: path.join(dir, 'tokens.txt'),
        numThreads: threads,
        provider: 'cpu',
        debug: 0,
      },
    });
  }
  return new sherpa.OfflineRecognizer({
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      senseVoice: {
        model: path.join(dir, 'model.int8.onnx'),
        language: '',
        useInverseTextNormalization: 0,
      },
      tokens: path.join(dir, 'tokens.txt'),
      numThreads: threads,
      provider: 'cpu',
      debug: 0,
    },
  });
}

function dirSizeMb(dir) {
  let bytes = 0;
  for (const name of fs.readdirSync(dir)) {
    const st = fs.statSync(path.join(dir, name));
    if (st.isFile()) bytes += st.size;
  }
  return Number((bytes / (1024 ** 2)).toFixed(2));
}

fs.mkdirSync(OUT_DIR, { recursive: true });
const evalRecords = fs
  .readFileSync(path.join(EVAL_DIR, 'eval.jsonl'), 'utf8')
  .split(/\r?\n/)
  .filter(Boolean)
  .map((l) => JSON.parse(l));

const targets = [
  'cohere-transcribe-2.0-nano-int8',
  'fun-asr-nano-ctc-int8',
  'sensevoice-small-int8',
];

for (const modelId of targets) {
  const dir = path.join(KBOT_MODELS_DIR, modelId);
  if (!fs.existsSync(dir)) {
    console.log(`[skip] ${modelId} not found in ${KBOT_MODELS_DIR}`);
    continue;
  }
  const sizeMb = dirSizeMb(dir);
  const tLoad = performance.now();
  const recognizer = makeRecognizer(modelId, 4);
  const loadMs = Number((performance.now() - tLoad).toFixed(1));
  console.log(`[baseline] Running ${modelId} (${sizeMb} MB, load=${loadMs}ms, 4T CPU) on ${evalRecords.length} clips...`);

  const rows = [];
  for (let i = 0; i < evalRecords.length; i++) {
    const rec = evalRecords[i];
    const wav = readWavMonoFloat32(path.join(EVAL_DIR, rec.audio_path));
    const t0 = performance.now();
    const stream = recognizer.createStream();
    stream.acceptWaveform({ samples: wav, sampleRate: 16000 });
    recognizer.decode(stream);
    const result = recognizer.getResult(stream);
    const inferMs = Number((performance.now() - t0).toFixed(2));
    rows.push({
      id: rec.id,
      category: rec.category,
      ref: rec.text,
      hyp: String(result?.text || '').trim(),
      audio_sec: rec.duration_sec,
      infer_ms: inferMs,
    });
  }

  const outPath = path.join(OUT_DIR, `${modelId}_preds.jsonl`);
  fs.writeFileSync(outPath, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
  console.log(`[baseline] Saved ${rows.length} predictions -> ${outPath}`);
}
