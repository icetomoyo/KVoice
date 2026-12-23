import process from 'node:process';

/**
 * Validate a host-injected `onnxruntime-node` compatible module.
 */
export function assertOrtModule(ort) {
  if (
    !ort ||
    typeof ort.InferenceSession?.create !== 'function' ||
    typeof ort.Tensor !== 'function'
  ) {
    throw new TypeError(
      '@kvoice/runtime requires a host-injected onnxruntime-node module (`{ InferenceSession, Tensor }`) via options.ort',
    );
  }
  return ort;
}

/**
 * Resolve execution provider fallback chain.
 * CPU is always guaranteed as the terminal fallback for predictable desktop operation.
 */
export function resolveExecutionProviders(choice = 'cpu', platform = process.platform) {
  const normalized = String(choice || 'cpu').toLowerCase();
  if (normalized === 'cpu') {
    return ['cpu'];
  }
  if (normalized === 'dml') {
    return ['dml', 'cpu'];
  }
  if (normalized === 'coreml') {
    return ['coreml', 'cpu'];
  }
  if (normalized === 'cuda') {
    return ['cuda', 'cpu'];
  }
  if (normalized === 'auto') {
    // Small streaming audio models (Silero VAD, B2 GRU, selective INT8 A1) are fastest on CPU
    // with zero GPU transfer overhead; keep CPU first for small models unless caller requests EP.
    if (platform === 'darwin') {
      return ['cpu'];
    }
    return ['cpu'];
  }
  throw new Error(`Unsupported execution provider choice: "${choice}"`);
}

/**
 * Create an ONNX Runtime InferenceSession with safe provider fallback to CPU.
 */
export async function createOrtSession(
  ort,
  modelPath,
  { threads = 1, provider = 'cpu', graphOptimizationLevel = 'all' } = {},
) {
  assertOrtModule(ort);
  const providers = resolveExecutionProviders(provider);
  const baseOptions = {
    executionMode: 'sequential',
    intraOpNumThreads: Math.max(1, Math.trunc(threads)),
    interOpNumThreads: 1,
    graphOptimizationLevel,
  };

  let lastErr;
  for (const ep of providers) {
    try {
      return await ort.InferenceSession.create(modelPath, {
        ...baseOptions,
        executionProviders: [ep],
      });
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}

/**
 * Release an ORT session cleanly (important on Windows to avoid process exit hangs).
 */
export async function releaseOrtSession(session) {
  if (session && typeof session.release === 'function') {
    await session.release();
  }
}
