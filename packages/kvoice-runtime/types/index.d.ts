export interface OrtModuleLike {
  InferenceSession: {
    create(
      pathOrBuffer: string | Uint8Array,
      options?: Record<string, unknown>,
    ): Promise<OrtSessionLike>;
  };
  Tensor: new (
    type: string,
    data: Float32Array | BigInt64Array | Int32Array | Uint8Array,
    dims: readonly number[],
  ) => OrtTensorLike;
}

export interface OrtTensorLike {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: ArrayLike<number | bigint>;
}

export interface OrtSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OrtTensorLike>): Promise<Record<string, OrtTensorLike>>;
  release?(): Promise<void> | void;
}

export type ExecutionProviderChoice = 'cpu' | 'auto' | 'dml' | 'coreml' | 'cuda';

export interface VerifyBundleResult {
  ok: boolean;
  checked: Array<{ key: string; filename: string; sha256: string }>;
}

export interface SileroVadHysteresis {
  frameSamples?: number;
  contextSamples?: number;
  startThreshold?: number;
  startMinFrames?: number;
  endThreshold?: number;
}

export interface CreateSileroVadOptions {
  ort: OrtModuleLike;
  modelPath: string;
  threads?: number;
  provider?: ExecutionProviderChoice;
  hysteresis?: SileroVadHysteresis;
}

export interface VadStepResult {
  prob: number;
  isSpeech: boolean;
  hasSpoken: boolean;
  vadSilenceMs: number;
  speechStarted: boolean;
  speechEnded: boolean;
}

export interface SileroVadInstance {
  readonly frameSamples: number;
  readonly isSpeech: boolean;
  readonly hasSpoken: boolean;
  readonly vadSilenceMs: number;
  step(frame512: Float32Array): Promise<VadStepResult>;
  feedPcm(pcm16k: Float32Array): Promise<VadStepResult[]>;
  reset(): void;
  dispose(): Promise<void>;
}

export interface TurnDecision {
  shouldEnd: boolean;
  reason:
    | 'timeout'
    | 'min_silence_wait'
    | 'b1_veto'
    | 'hybrid_confirm'
    | 'judge_wait'
    | 'stale_discarded';
  pB1: number;
  pA1: number | null;
  pFused: number | null;
  judgeCalled: boolean;
  judgeLatencyMs: number;
  turnGeneration: number;
}

export interface CreateTurnDetectorOptions {
  ort: OrtModuleLike;
  bundleDir: string;
  profile?: 'balanced' | 'snappy_assistant' | string;
  threads?: number;
  provider?: ExecutionProviderChoice;
  verifySha256?: boolean;
}

export interface CheckPauseOptions {
  vadSilenceMs: number;
  speechResumedDuringEval?: boolean;
  expectedGeneration?: number;
}

export interface TurnDetectorInstance {
  readonly bundleId: string;
  readonly profileName: string;
  readonly turnGeneration: number;
  readonly lastPB1: number;
  readonly samplesSeen: number;
  readonly policy: Record<string, unknown>;
  feedPcm20ms(chunk320: Float32Array): Promise<number>;
  feedPcm(pcm16k: Float32Array): Promise<number>;
  getAudioWindow8s(): Float32Array;
  scoreJudgeNow(): Promise<{ pA1: number; latencyMs: number }>;
  checkPause(options: CheckPauseOptions): Promise<TurnDecision>;
  reset(): void;
  dispose(): Promise<void>;
}

export interface OfflineAsrAdapter {
  transcribe(pcm16k: Float32Array): Promise<{ text: string; latencyMs?: number }>;
  dispose?(): Promise<void> | void;
}

export interface CustomKwsAdapter {
  enroll?(samples: Float32Array[], keywordLabel?: string): Promise<void> | void;
  feedPcm(pcm16k: Float32Array): Promise<Array<{ keyword: string; score: number }>>;
  reset?(): void;
  dispose?(): Promise<void> | void;
}

export interface DenoiserAdapter {
  process(pcm16k: Float32Array): Promise<Float32Array> | Float32Array;
  reset?(): void;
  dispose?(): Promise<void> | void;
}

export interface CreateVoicePipelineOptions {
  ort: OrtModuleLike;
  turn: Omit<CreateTurnDetectorOptions, 'ort'> & {
    useBundledVad?: boolean;
    judgeCooldownMs?: number;
  };
  asr?: OfflineAsrAdapter;
  kws?: CustomKwsAdapter;
  denoiser?: DenoiserAdapter;
}

export type VoicePipelineEvent =
  | { type: 'wake'; keyword: string; score: number; audioThroughMs: number }
  | { type: 'speech_start'; audioThroughMs: number; vadProb: number }
  | { type: 'speech_end'; audioThroughMs: number; vadProb: number }
  | {
      type: 'turn_end';
      audioThroughMs: number;
      decision: TurnDecision;
      audio: Float32Array;
    }
  | {
      type: 'transcript';
      audioThroughMs: number;
      text: string;
      latencyMs?: number;
      turnGeneration: number;
    };

export interface VoicePipelineInstance {
  readonly turnDetector: TurnDetectorInstance;
  readonly vad: SileroVadInstance | null;
  readonly audioThroughMs: number;
  feedPcm(pcm16k: Float32Array): Promise<VoicePipelineEvent[]>;
  reset(): void;
  dispose(): Promise<void>;
}

export declare class WhisperMelExtractor {
  constructor(melFiltersBytes: Uint8Array | ArrayBuffer);
  extract(audio16k: Float32Array): Float32Array;
}

export declare function resolveExecutionProviders(
  choice?: ExecutionProviderChoice,
  platform?: NodeJS.Platform,
): string[];

export declare function verifyBundleFiles(
  bundleDir: string,
  policy: Record<string, unknown>,
  keys?: string[],
): Promise<VerifyBundleResult>;

export declare function createSileroVad(
  options: CreateSileroVadOptions,
): Promise<SileroVadInstance>;

export declare function createTurnDetector(
  options: CreateTurnDetectorOptions,
): Promise<TurnDetectorInstance>;

export declare function createVoicePipeline(
  options: CreateVoicePipelineOptions,
): Promise<VoicePipelineInstance>;
