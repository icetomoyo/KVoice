import assert from 'node:assert/strict';
import test from 'node:test';
import {
  WHISPER_N_BINS,
  WHISPER_N_FFT,
  createFft400Scratch,
  rfft400Power,
} from '../src/whisper-mel.mjs';

test('rfft400Power matches exact naive 400-point DFT to < 1e-10', () => {
  const frame = new Float64Array(WHISPER_N_FFT);
  for (let n = 0; n < WHISPER_N_FFT; n++) {
    frame[n] =
      0.5 * Math.sin((2 * Math.PI * 13 * n) / WHISPER_N_FFT) +
      0.3 * Math.cos((2 * Math.PI * 77 * n) / WHISPER_N_FFT) +
      0.15 * Math.sin(0.37 * n);
  }

  const fastPower = new Float64Array(WHISPER_N_BINS);
  rfft400Power(frame, fastPower, createFft400Scratch());

  let maxDiff = 0;
  for (let k = 0; k < WHISPER_N_BINS; k++) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < WHISPER_N_FFT; n++) {
      const angle = (-2 * Math.PI * k * n) / WHISPER_N_FFT;
      re += frame[n] * Math.cos(angle);
      im += frame[n] * Math.sin(angle);
    }
    const exact = re * re + im * im;
    const diff = Math.abs(fastPower[k] - exact);
    if (diff > maxDiff) maxDiff = diff;
  }

  assert.ok(maxDiff < 1e-10, `Expected maxDiff < 1e-10, got ${maxDiff}`);
});
