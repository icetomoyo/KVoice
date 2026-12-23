/**
 * Zero-dependency pure-JS Float64 replica of WhisperFeatureExtractor(chunk_length=8, do_normalize=True).
 *
 * Matches Python `PureNumpyWhisperMel` / HuggingFace `WhisperFeatureExtractor` to `< 1e-6` max abs diff:
 *   - 8s @ 16kHz = 128,000 samples (left-zero-padded if shorter, latest 128,000 if longer)
 *   - Zero-mean unit-variance waveform normalization: (x - mean) / sqrt(var + 1e-7)
 *   - Reflect padding of 200 samples on both ends
 *   - Periodic Hann window of length 400 (Float64), hop = 160, n_frames = 800
 *   - Exact 400-point real FFT via Cooley-Tukey 16 x 25 mixed-radix decomposition (Float64)
 *   - Power spectrum (800, 201) @ whisper_mel_filters (201, 80) -> log10 -> clamp max-8 -> (v+4)/4
 */

export const WHISPER_SR = 16000;
export const WHISPER_RING_SAMPLES = WHISPER_SR * 8; // 128,000
export const WHISPER_N_FFT = 400;
export const WHISPER_N_BINS = 201; // 400 / 2 + 1
export const WHISPER_N_MELS = 80;
export const WHISPER_HOP = 160;
export const WHISPER_N_FRAMES = 800;

const N1 = 16;
const N2 = 25;

// Precompute bit-reversal and twiddles for 16-pt radix-2 FFT
const BITREV_16 = new Uint8Array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]);
const TW16_COS = new Float64Array(8);
const TW16_SIN = new Float64Array(8);
for (let k = 0; k < 8; k++) {
  const angle = (-2 * Math.PI * k) / 16;
  TW16_COS[k] = Math.cos(angle);
  TW16_SIN[k] = Math.sin(angle);
}

// Precompute cross-stage twiddles W_400^(k1 * n2) for k1 in [0..15], n2 in [0..24]
const TW400_COS = new Float64Array(N1 * N2);
const TW400_SIN = new Float64Array(N1 * N2);
for (let k1 = 0; k1 < N1; k1++) {
  for (let n2 = 0; n2 < N2; n2++) {
    const angle = (-2 * Math.PI * k1 * n2) / WHISPER_N_FFT;
    TW400_COS[k1 * N2 + n2] = Math.cos(angle);
    TW400_SIN[k1 * N2 + n2] = Math.sin(angle);
  }
}

// Precompute 25-pt DFT matrix W_25^(k2 * n2) for k2 in [0..24], n2 in [0..24]
const DFT25_COS = new Float64Array(N2 * N2);
const DFT25_SIN = new Float64Array(N2 * N2);
for (let k2 = 0; k2 < N2; k2++) {
  for (let n2 = 0; n2 < N2; n2++) {
    const angle = (-2 * Math.PI * k2 * n2) / N2;
    DFT25_COS[k2 * N2 + n2] = Math.cos(angle);
    DFT25_SIN[k2 * N2 + n2] = Math.sin(angle);
  }
}

/**
 * Exact 400-point real-input FFT returning power spectrum |X[k]|^2 for k = 0..200.
 * Uses preallocated scratch buffers so zero allocations occur inside the 800-frame loop.
 */
export function rfft400Power(frame400, outPower201, scratch) {
  const tmpRe = scratch.tmpRe; // Float64Array(16)
  const tmpIm = scratch.tmpIm; // Float64Array(16)
  const midRe = scratch.midRe; // Float64Array(400) indexed [k1 * 25 + n2]
  const midIm = scratch.midIm; // Float64Array(400)

  // Stage 1: 25 independent 16-pt radix-2 FFTs over n1 = 0..15 of real x[25 * n1 + n2]
  for (let n2 = 0; n2 < N2; n2++) {
    for (let i = 0; i < N1; i++) {
      tmpRe[i] = frame400[N2 * BITREV_16[i] + n2];
      tmpIm[i] = 0.0;
    }

    // Radix-2 butterflies for len = 2, 4, 8, 16
    for (let size = 2; size <= N1; size <<= 1) {
      const half = size >> 1;
      const step = N1 / size;
      for (let base = 0; base < N1; base += size) {
        for (let j = 0; j < half; j++) {
          const wr = TW16_COS[j * step];
          const wi = TW16_SIN[j * step];
          const uIdx = base + j;
          const vIdx = uIdx + half;
          const vr = tmpRe[vIdx];
          const vi = tmpIm[vIdx];
          const tr = wr * vr - wi * vi;
          const ti = wr * vi + wi * vr;
          const ur = tmpRe[uIdx];
          const ui = tmpIm[uIdx];
          tmpRe[uIdx] = ur + tr;
          tmpIm[uIdx] = ui + ti;
          tmpRe[vIdx] = ur - tr;
          tmpIm[vIdx] = ui - ti;
        }
      }
    }

    // Stage 2: multiply by cross-twiddle W_400^(k1 * n2)
    for (let k1 = 0; k1 < N1; k1++) {
      const idx = k1 * N2 + n2;
      const wr = TW400_COS[idx];
      const wi = TW400_SIN[idx];
      const ar = tmpRe[k1];
      const ai = tmpIm[k1];
      midRe[idx] = ar * wr - ai * wi;
      midIm[idx] = ar * wi + ai * wr;
    }
  }

  // Stage 3: 16 independent 25-pt DFTs, only computing bins k = k1 + 16*k2 <= 200
  for (let k1 = 0; k1 < N1; k1++) {
    const rowOff = k1 * N2;
    const maxK2 = Math.floor((WHISPER_N_BINS - 1 - k1) / N1);
    for (let k2 = 0; k2 <= maxK2; k2++) {
      const dftOff = k2 * N2;
      let sumRe = 0.0;
      let sumIm = 0.0;
      for (let n2 = 0; n2 < N2; n2++) {
        const br = midRe[rowOff + n2];
        const bi = midIm[rowOff + n2];
        const wr = DFT25_COS[dftOff + n2];
        const wi = DFT25_SIN[dftOff + n2];
        sumRe += br * wr - bi * wi;
        sumIm += br * wi + bi * wr;
      }
      outPower201[k1 + N1 * k2] = sumRe * sumRe + sumIm * sumIm;
    }
  }
}

export function createFft400Scratch() {
  return {
    tmpRe: new Float64Array(N1),
    tmpIm: new Float64Array(N1),
    midRe: new Float64Array(WHISPER_N_FFT),
    midIm: new Float64Array(WHISPER_N_FFT),
  };
}

export class WhisperMelExtractor {
  /**
   * @param {Uint8Array | ArrayBuffer} melFiltersBytes Raw little-endian float32 [201, 80] matrix (`whisper_mel_filters.bin`)
   */
  constructor(melFiltersBytes) {
    const bytes =
      melFiltersBytes instanceof Uint8Array
        ? melFiltersBytes
        : new Uint8Array(melFiltersBytes);
    const expectedBytes = WHISPER_N_BINS * WHISPER_N_MELS * 4;
    if (bytes.byteLength !== expectedBytes) {
      throw new Error(
        `Expected ${expectedBytes} bytes for whisper_mel_filters.bin (201x80 float32), got ${bytes.byteLength}`,
      );
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    // Transpose to [80, 201] in Float64 for cache-friendly inner dot product per mel bin
    this.melFiltersT = new Float64Array(WHISPER_N_MELS * WHISPER_N_BINS);
    for (let b = 0; b < WHISPER_N_BINS; b++) {
      for (let m = 0; m < WHISPER_N_MELS; m++) {
        const val = view.getFloat32((b * WHISPER_N_MELS + m) * 4, true);
        this.melFiltersT[m * WHISPER_N_BINS + b] = val;
      }
    }

    // Periodic Hann window of length 400 in Float64
    this.window = new Float64Array(WHISPER_N_FFT);
    for (let n = 0; n < WHISPER_N_FFT; n++) {
      this.window[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / WHISPER_N_FFT));
    }

    // Preallocated scratch buffers (reused across calls)
    this._xPad = new Float64Array(WHISPER_RING_SAMPLES + WHISPER_N_FFT);
    this._frame = new Float64Array(WHISPER_N_FFT);
    this._power = new Float64Array(WHISPER_N_BINS);
    this._logMel = new Float64Array(WHISPER_N_MELS * WHISPER_N_FRAMES);
    this._fftScratch = createFft400Scratch();
  }

  /**
   * Convert mono 16 kHz Float32 audio (any length) -> Float32Array of shape [1, 80, 800] (64,000 floats).
   * @param {Float32Array} audio16k
   * @returns {Float32Array}
   */
  extract(audio16k) {
    const pad = WHISPER_N_FFT >> 1; // 200
    const xPad = this._xPad;

    // 1. Copy latest 128,000 samples with left zero-padding into xPad[pad .. pad + 128000)
    const srcLen = audio16k.length;
    const copyLen = Math.min(srcLen, WHISPER_RING_SAMPLES);
    const srcStart = srcLen > WHISPER_RING_SAMPLES ? srcLen - WHISPER_RING_SAMPLES : 0;
    const dstZeroEnd = pad + (WHISPER_RING_SAMPLES - copyLen);

    for (let i = pad; i < dstZeroEnd; i++) {
      xPad[i] = 0.0;
    }
    let sum = 0.0;
    for (let i = 0; i < copyLen; i++) {
      const v = audio16k[srcStart + i];
      xPad[dstZeroEnd + i] = v;
      sum += v;
    }

    // 2. Zero-mean unit-variance waveform normalization (Float64, matches numpy.mean / numpy.var)
    const mean = sum / WHISPER_RING_SAMPLES;
    let sqSum = 0.0;
    for (let i = 0; i < WHISPER_RING_SAMPLES; i++) {
      const d = xPad[pad + i] - mean;
      sqSum += d * d;
    }
    const invStd = 1.0 / Math.sqrt(sqSum / WHISPER_RING_SAMPLES + 1e-7);
    for (let i = 0; i < WHISPER_RING_SAMPLES; i++) {
      xPad[pad + i] = (xPad[pad + i] - mean) * invStd;
    }

    // 3. Reflect pad 200 samples on both ends (matches np.pad(..., mode='reflect'))
    for (let i = 0; i < pad; i++) {
      xPad[pad - 1 - i] = xPad[pad + 1 + i];
      xPad[pad + WHISPER_RING_SAMPLES + i] = xPad[pad + WHISPER_RING_SAMPLES - 2 - i];
    }

    // 4. STFT power spectrum + mel filterbank projection + log10
    const frame = this._frame;
    const window = this.window;
    const power = this._power;
    const melFiltersT = this.melFiltersT;
    const logMel = this._logMel;
    const fftScratch = this._fftScratch;

    let maxLogMel = -Infinity;

    for (let t = 0; t < WHISPER_N_FRAMES; t++) {
      const off = t * WHISPER_HOP;
      for (let n = 0; n < WHISPER_N_FFT; n++) {
        frame[n] = xPad[off + n] * window[n];
      }

      rfft400Power(frame, power, fftScratch);

      for (let m = 0; m < WHISPER_N_MELS; m++) {
        const fOff = m * WHISPER_N_BINS;
        let acc = 0.0;
        for (let b = 0; b < WHISPER_N_BINS; b++) {
          acc += power[b] * melFiltersT[fOff + b];
        }
        const lv = Math.log10(acc > 1e-10 ? acc : 1e-10);
        logMel[m * WHISPER_N_FRAMES + t] = lv;
        if (lv > maxLogMel) {
          maxLogMel = lv;
        }
      }
    }

    // 5. Dynamic range clamp [max - 8.0] and Whisper affine scaling (v + 4) / 4 -> Float32
    const floorVal = maxLogMel - 8.0;
    const out = new Float32Array(WHISPER_N_MELS * WHISPER_N_FRAMES);
    for (let i = 0; i < out.length; i++) {
      const clamped = logMel[i] > floorVal ? logMel[i] : floorVal;
      out[i] = (clamped + 4.0) * 0.25;
    }
    return out;
  }
}
