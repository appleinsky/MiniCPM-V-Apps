// Engine for MiniCPM-o 4.5 full-modal (omni) inference: text / 16kHz WAV /
// image in, streaming text + optional streaming 24kHz PCM16 TTS out.
// First client implementation of MiniCPM-o 4.5 omni inference; no
// Android/iOS counterpart yet.
//
// Structure deliberately mirrors LlamaEngine.ets (singleton +
// string-discriminator state machine + serial Promise chain + listener
// broadcast + StreamImpl queue/waiters) so pages written against
// LlamaEngine can be re-pointed at this engine with minimal changes.
//
// Native calls go through minicpmo_napi.cpp (mcoInit / mcoPrefill /
// mcoStartDecode / mcoStop / mcoReset / mcoFree); the ggml backend is
// loaded once via the same nativeEngine.init() LlamaEngine uses (idempotent).

import nativeEngine from 'libentry.so';
import common from '@ohos.app.ability.common';
import fs from '@ohos.file.fs';
import hilog from '@ohos.hilog';
import { preferences } from '@kit.ArkData';

import { OmniState } from './OmniState';
import { LlamaEngine } from './LlamaEngine';
import { ModelInfo, omniModelPaths, checkOmniFiles } from './ModelInfo';

const TAG = 'OmniEngine';
const DOMAIN = 0xC0DE;

// Staged-loading preferences (memory diet): the full omni stack needs
// ~9-10 GB resident, more than the device can free up at once, so TTS and
// vision are opt-in and default OFF. LLM+audio alone is ~5.7 GB.
const OMNI_PREFS = 'omni_prefs';
const KEY_ENABLE_TTS = 'omni_enable_tts';
const KEY_ENABLE_VISION = 'omni_enable_vision';

// Id of the MiniCPM-o 4.5 entry in AVAILABLE_MODELS.
export const OMNI_MODEL_ID = 'minicpm-o-4_5';

// Bundled reference voice for TTS voice cloning, copied into the model
// directory on first load (mirrors the TtsPage preset-copy flow).
const REF_AUDIO_RAWFILE = 'ref_female.wav';
const REF_AUDIO_NAME = 'ref_audio.wav';

// On-disk layout of the omni model family lives in ModelInfo.ets
// (`omniFiles`, `omniModelPaths`, `checkOmniFiles`) and is shared with
// DownloadManager.ets.

export type OmniStateListener = (s: OmniState) => void;

// Streaming PCM sink registered by the page. Receives 24kHz PCM16 chunks;
// an empty ArrayBuffer marks the final chunk of the current reply.
export type OmniAudioSink = (pcm: ArrayBuffer) => void;

// Single chunk from a streaming reply: `done=true` means the stream has
// ended; `value` is a text fragment (never split mid-codepoint, same
// guarantee as LlamaEngine's TokenChunk).
export interface OmniTextChunk {
  value: string;
  done: boolean;
}

// Streaming text sequence returned by sendUserTurn. ArkTS strict mode
// disallows Symbol.asyncIterator, so we expose an explicit `nextText()`
// API (same pattern as LlamaEngine's TokenStream):
//
//     const s = engine.sendUserTurn('hello', '', '');
//     while (true) {
//       const c = await s.nextText();
//       if (c.done) break;
//       buf += c.value;
//     }
export interface OmniStream {
  cancel(): void;
  nextText(): Promise<OmniTextChunk>;
}

export class OmniEngine {
  private static instance: OmniEngine | null = null;

  private readonly context: common.Context;
  private readonly nativeLibDir: string;

  private state: OmniState = OmniState.Uninitialized;
  private listeners: OmniStateListener[] = [];

  getCurrentState(): OmniState {
    return this.state;
  }

  // Mirror of LlamaEngine's serial chain: every native invocation is
  // appended to this promise so we never have two omni calls in flight.
  private chain: Promise<void> = Promise.resolve();

  // Whether the loaded model was inited with useTts=true. Decides if
  // mcoStartDecode gets an onAudio callback or null.
  private ttsEnabled: boolean = false;
  // Streaming PCM sink owned by the page (audioSink setter below).
  private audioSink: OmniAudioSink | null = null;

  private constructor(context: common.Context) {
    this.context = context;
    this.nativeLibDir = `${context.bundleCodeDir}/libs/arm64`;
  }

  static getInstance(context: common.Context): OmniEngine {
    if (OmniEngine.instance == null) {
      OmniEngine.instance = new OmniEngine(context);
      OmniEngine.instance.initNative();
    }
    return OmniEngine.instance;
  }

  // ------------------------------------------------------------------
  // State machine plumbing (mirrors LlamaEngine.ets)
  // ------------------------------------------------------------------

  getState(): OmniState { return this.state; }

  addListener(l: OmniStateListener): void {
    this.listeners.push(l);
    l(this.state);
  }

  removeListener(l: OmniStateListener): void {
    const i = this.listeners.indexOf(l);
    if (i >= 0) this.listeners.splice(i, 1);
  }

  private setState(s: OmniState): void {
    this.state = s;
    for (const l of this.listeners) {
      try { l(s); } catch (e) {
        hilog.error(DOMAIN, TAG, 'state listener threw: %{public}s', `${e}`);
      }
    }
  }

  private serial<T>(fn: () => Promise<T>): Promise<T> {
    let resolveT: (v: T) => void;
    let rejectT:  (e: object) => void;
    const out = new Promise<T>((res, rej) => { resolveT = res; rejectT = rej; });
    this.chain = this.chain.then(async () => {
      try {
        resolveT(await fn());
      } catch (e) {
        rejectT(e as object);
      }
    });
    return out;
  }

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  private initNative(): void {
    this.chain = this.chain.then(() => {
      if (this.state.name !== 'Uninitialized') {
        throw new Error(`Cannot init in state ${this.state.name}`);
      }
      this.setState(OmniState.Initializing);
      hilog.info(DOMAIN, TAG, 'Loading native library...');
      try {
        // Idempotent: LlamaEngine may have loaded the ggml backend already.
        nativeEngine.init(this.nativeLibDir);
        this.setState(OmniState.Initialized);
        hilog.info(DOMAIN, TAG, 'Native library loaded (omni)!');
      } catch (e) {
        hilog.error(DOMAIN, TAG, 'Failed to load native library: %{public}s', `${e}`);
        this.setState(OmniState.error(`${e}`));
        throw new Error(`init native failed: ${e}`);
      }
    });
  }

  /**
   * Load the selected omni model (LLM + APM, plus VPM / TTS / Token2Wav
   * when the corresponding files are present on disk).
   *
   * useTts    = all tts/ + token2wav-gguf/ files present
   * mediaType = 2 when vision/ file is present, 1 otherwise
   *
   * `onProgress` receives short human-readable stage updates; the heavy
   * mcoInit call itself reports no intermediate progress (minute-scale,
   * runs on a native worker thread).
   */
  loadModel(onProgress: (msg: string) => void = (): void => {}): Promise<void> {
    return this.serial(async () => {
      // Auto-unload if an omni context is already loaded (mirrors
      // LlamaEngine.loadModel's auto-unload; the serial chain makes the
      // free+init pair atomic against other engine calls). Also cover
      // the Error state so a failed load can be retried without an
      // app restart — mcoFree on a half-inited context is best-effort.
      if (this.state.name === 'ModelReady' || this.state.name === 'Error') {
        hilog.info(DOMAIN, TAG, 'Freeing existing omni context before (re)load');
        this.ttsEnabled = false;
        nativeEngine.mcoFree();
        this.setState(OmniState.Initialized);
      }
      if (this.state.name !== 'Initialized') {
        throw new Error(`Cannot load model in state ${this.state.name}`);
      }

      const model = LlamaEngine.getSelectedModel(this.context);
      if (!OmniEngine.isOmniModel(model)) {
        throw new Error(`Selected model ${model.id} is not an omni model`);
      }

      onProgress(this.resString('omni_progress_checking'));
      const paths = omniModelPaths(this.context.filesDir, model.id);
      const status = checkOmniFiles(this.context.filesDir, model.id);
      hilog.info(DOMAIN, TAG,
                 'omni files: llm=%{public}s audio=%{public}s vision=%{public}s tts=%{public}s',
                 `${status.hasLlm}`, `${status.hasAudio}`, `${status.hasVision}`, `${status.hasTts}`);
      if (!status.hasLlm || !status.hasAudio) {
        const err = new Error(this.resString('omni_model_missing'));
        this.setState(OmniState.error(err.message));
        throw err;
      }
      LlamaEngine.requireRegularFile(paths.llm, 'omni llm');
      LlamaEngine.requireRegularFile(paths.audio, 'omni audio');

      // Staged loading: TTS / vision are opt-in (see OMNI_PREFS constants).
      const wantTts = OmniEngine.readFlag(this.context, KEY_ENABLE_TTS);
      const wantVision = OmniEngine.readFlag(this.context, KEY_ENABLE_VISION);
      this.ttsEnabled = wantTts && status.hasTts;
      const visionEnabled = wantVision && status.hasVision;
      const mediaType = visionEnabled ? 2 : 1;

      // Reference audio for TTS voice cloning: copy the bundled rawfile
      // into the model directory once (skip if already there).
      let refAudioPath = '';
      if (this.ttsEnabled) {
        refAudioPath = await this.ensureRefAudio(paths.baseDir);
      }

      // Native writes intermediate TTS artefacts here.
      const outputDir = `${this.context.cacheDir}/omni_output`;
      if (!fs.accessSync(outputDir)) {
        fs.mkdirSync(outputDir, true);
      }

      // Mutual exclusion with LlamaEngine: both engines share the same
      // native ggml backend, and MiniCPM-o 4.5 alone needs ~9-10 GB RAM
      // resident — the device cannot host a second LLM at the same time.
      // If LlamaEngine still holds a model, interrupt any in-flight
      // generation and unload it before mcoInit.
      await this.unloadLlamaEngineIfNeeded();

      onProgress(this.resString('omni_progress_loading'));
      this.setState(OmniState.LoadingModel);
      hilog.info(DOMAIN, TAG,
                 'mcoInit: llm=%{public}s useTts=%{public}s mediaType=%{public}d',
                 paths.llm, `${this.ttsEnabled}`, mediaType);
      try {
        const rc = await nativeEngine.mcoInit(
          paths.llm,
          visionEnabled ? paths.vision : '',
          paths.audio,
          this.ttsEnabled ? paths.tts : '',
          refAudioPath,
          outputDir,
          this.ttsEnabled,
          mediaType,
        );
        if (rc !== 0) {
          throw new Error(`mcoInit failed (code: ${rc})`);
        }
      } catch (e) {
        const err = e instanceof Error ? e : new Error(`mcoInit failed: ${e}`);
        this.setState(OmniState.error(err.message));
        throw err;
      }
      hilog.info(DOMAIN, TAG, 'Omni model loaded!');
      this.setState(OmniState.ModelReady);
    });
  }

  // ------------------------------------------------------------------
  // sendUserTurn: prefill one user input, then stream the reply.
  // ------------------------------------------------------------------

  sendUserTurn(text: string, wavPath: string, imgPath: string): OmniStream {
    if (text.length === 0 && wavPath.length === 0 && imgPath.length === 0) {
      throw new Error('User turn must carry text, audio or image');
    }

    const stream = new OmniStreamImpl();

    const onText = (t: string): void => stream.appendText(t);
    // Forward streaming PCM to the page-registered sink, including the
    // empty-buffer end marker. null when the model was inited without TTS.
    const onAudio: ((pcm: ArrayBuffer) => void) | null = this.ttsEnabled
      ? (pcm: ArrayBuffer): void => {
          if (this.audioSink) {
            try {
              this.audioSink(pcm);
            } catch (e) {
              hilog.error(DOMAIN, TAG, 'audioSink threw: %{public}s', `${e}`);
            }
          }
        }
      : null;
    const onDone = (wasCancelled: boolean): void => {
      this.setState(OmniState.ModelReady);
      hilog.info(DOMAIN, TAG, 'Omni generation done (cancelled=%{public}s)', `${wasCancelled}`);
      stream.finish(wasCancelled);
    };

    // Kick off serially so we don't race with another native call. The
    // state check is inside the serial queue so a turn submitted while a
    // previous one is still draining waits its turn (same pattern as
    // LlamaEngine.sendUserPrompt).
    this.serial(async () => {
      if (this.state.name !== 'ModelReady') {
        throw new Error(`User turn discarded due to: ${this.state.name}`);
      }
      hilog.info(DOMAIN, TAG,
                 'Prefilling user turn (text=%{public}dB wav=%{public}s img=%{public}s)...',
                 text.length, wavPath || '(none)', imgPath || '(none)');
      this.setState(OmniState.Prefilling);
      try {
        const rc = await nativeEngine.mcoPrefill(wavPath, imgPath, text);
        if (rc !== 0) {
          throw new Error(`mcoPrefill failed (code: ${rc})`);
        }
      } catch (e) {
        this.setState(OmniState.ModelReady);
        if (e instanceof Error) {
          throw e;
        }
        throw new Error(`mcoPrefill failed: ${e}`);
      }

      this.setState(OmniState.Generating);
      const rc = nativeEngine.mcoStartDecode(onText, onAudio, onDone);
      if (rc !== 0) {
        const err = new Error(`mcoStartDecode failed to start: ${rc}`);
        this.setState(OmniState.error(err.message));
        stream.fail(err);
      }
    }).catch((e: Error) => {
      stream.fail(e);
    });

    return stream;
  }

  // Best-effort interrupt of the current decode / TTS playback. Safe to
  // call at any time; native side no-ops when nothing is running.
  interrupt(): void {
    nativeEngine.mcoStop();
  }

  // Start a new conversation: wipe KV + session state and re-run the
  // system prompt, without reloading the (minute-scale) models.
  newChat(): Promise<void> {
    return this.serial(async () => {
      if (this.state.name !== 'ModelReady') {
        throw new Error(`Cannot reset chat in state ${this.state.name}`);
      }
      hilog.info(DOMAIN, TAG, 'Resetting omni session...');
      try {
        const rc = await nativeEngine.mcoReset();
        if (rc !== 0) {
          throw new Error(`mcoReset failed (code: ${rc})`);
        }
      } catch (e) {
        if (e instanceof Error) {
          throw e;
        }
        throw new Error(`mcoReset failed: ${e}`);
      }
      hilog.info(DOMAIN, TAG, 'Omni session reset - ready for new conversation');
    });
  }

  unload(): Promise<void> {
    return this.serial(async () => {
      if (this.state.name === 'ModelReady') {
        hilog.info(DOMAIN, TAG, 'Freeing omni context...');
        this.ttsEnabled = false;
        nativeEngine.mcoFree();
        this.setState(OmniState.Initialized);
        hilog.info(DOMAIN, TAG, 'Omni context freed');
      }
    });
  }

  destroy(): void {
    this.chain = this.chain.then(() => {
      this.ttsEnabled = false;
      if (this.state.name === 'ModelReady') {
        nativeEngine.mcoFree();
        this.setState(OmniState.Initialized);
      }
    });
  }

  // ------------------------------------------------------------------
  // Audio sink (page registers; engine forwards mcoStartDecode PCM)
  // ------------------------------------------------------------------

  setAudioSink(sink: OmniAudioSink | null): void {
    this.audioSink = sink;
  }

  isTtsEnabled(): boolean {
    return this.ttsEnabled;
  }

  // ------------------------------------------------------------------
  // Model selection helpers (reuse LlamaEngine's statics; no re-impl)
  // ------------------------------------------------------------------

  static isOmniModel(model: ModelInfo): boolean {
    return model.isOmni;
  }

  // Staged-loading flags (default off). Read synchronously from preferences.
  static readFlag(context: common.Context, key: string): boolean {
    try {
      const prefs = preferences.getPreferencesSync(context, { name: OMNI_PREFS });
      return prefs.getSync(key, false) as boolean;
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'readFlag %{public}s failed: %{public}s', key, `${e}`);
      return false;
    }
  }

  static writeFlag(context: common.Context, key: string, value: boolean): void {
    try {
      const prefs = preferences.getPreferencesSync(context, { name: OMNI_PREFS });
      prefs.putSync(key, value);
      prefs.flush();
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'writeFlag %{public}s failed: %{public}s', key, `${e}`);
    }
  }

  static isTtsPreferred(context: common.Context): boolean {
    return OmniEngine.readFlag(context, KEY_ENABLE_TTS);
  }

  static isVisionPreferred(context: common.Context): boolean {
    return OmniEngine.readFlag(context, KEY_ENABLE_VISION);
  }

  static setTtsPreferred(context: common.Context, v: boolean): void {
    OmniEngine.writeFlag(context, KEY_ENABLE_TTS, v);
  }

  static setVisionPreferred(context: common.Context, v: boolean): void {
    OmniEngine.writeFlag(context, KEY_ENABLE_VISION, v);
  }

  static getSelectedModel(context: common.Context): ModelInfo {
    return LlamaEngine.getSelectedModel(context);
  }

  // ------------------------------------------------------------------
  // Internal helpers
  // ------------------------------------------------------------------

  private resString(name: string): string {
    try {
      return this.context.resourceManager.getStringByNameSync(name);
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'getStringByNameSync(%{public}s) failed: %{public}s', name, `${e}`);
      return name;
    }
  }

  // Copy rawfile/ref_female.wav to <baseDir>/ref_audio.wav (skip when the
  // destination already exists). Returns the destination path, or '' when
  // the copy failed — voice cloning then runs without a reference voice.
  private async ensureRefAudio(baseDir: string): Promise<string> {
    const dst = `${baseDir}/${REF_AUDIO_NAME}`;
    try {
      if (!fs.accessSync(dst)) {
        if (!fs.accessSync(baseDir)) {
          fs.mkdirSync(baseDir, true);
        }
        const raw = await this.context.resourceManager.getRawFileContent(REF_AUDIO_RAWFILE);
        const bytes: ArrayBuffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
        const file = fs.openSync(dst, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
        fs.writeSync(file.fd, bytes);
        fs.closeSync(file);
        hilog.info(DOMAIN, TAG, 'Reference audio copied to %{public}s', dst);
      }
      return dst;
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'Failed to stage reference audio: %{public}s', `${e}`);
      return '';
    }
  }

  private async unloadLlamaEngineIfNeeded(): Promise<void> {
    const llama = LlamaEngine.getInstance(this.context);
    const busy = (): boolean => {
      const n = llama.getCurrentState().name;
      return n !== 'Uninitialized' && n !== 'Initializing' &&
             n !== 'Initialized' && n !== 'Error';
    };
    if (!busy()) {
      return;
    }
    hilog.info(DOMAIN, TAG, 'LlamaEngine holds a model; unloading before omni init');
    llama.cancelGeneration();
    await llama.unloadModel();
    // unloadModel() only frees when the state has already settled back to
    // ModelReady; if a generation was still winding down when it ran, the
    // first call is a no-op. Run it once more to cover that race.
    if (busy()) {
      await llama.unloadModel();
    }
  }
}

// Concrete OmniStream implementation. Same queue + waiters pattern as
// LlamaEngine's StreamImpl: native callbacks (onText / onDone / fail) push
// fragments into the queue and wake any pending nextText() waiter.
type OmniTextWaiter = (v: OmniTextChunk) => void;

class OmniStreamImpl implements OmniStream {
  private queue: string[] = [];
  private waiters: OmniTextWaiter[] = [];
  private finished: boolean = false;
  private cancelled: boolean = false;
  private error: Error | null = null;

  appendText(t: string): void {
    if (t.length > 0) {
      this.queue.push(t);
    }
    this.drain();
  }

  finish(wasCancelled: boolean): void {
    this.cancelled = wasCancelled;
    this.finished = true;
    this.drain();
  }

  fail(e: Error): void {
    this.error = e;
    this.finished = true;
    this.drain();
  }

  cancel(): void {
    if (!this.finished) {
      nativeEngine.mcoStop();
    }
  }

  nextText(): Promise<OmniTextChunk> {
    if (this.error !== null) {
      return Promise.reject(this.error);
    }
    if (this.queue.length > 0) {
      const chunk: OmniTextChunk = { value: this.queue.shift()!, done: false };
      return Promise.resolve(chunk);
    }
    if (this.finished) {
      const chunk: OmniTextChunk = { value: '', done: true };
      return Promise.resolve(chunk);
    }
    return new Promise<OmniTextChunk>((res: OmniTextWaiter): void => { this.waiters.push(res); });
  }

  private drain(): void {
    while (this.waiters.length > 0 && (this.queue.length > 0 || this.finished)) {
      const resolve: OmniTextWaiter = this.waiters.shift()!;
      if (this.queue.length > 0) {
        const chunk: OmniTextChunk = { value: this.queue.shift()!, done: false };
        resolve(chunk);
      } else {
        const chunk: OmniTextChunk = { value: '', done: true };
        resolve(chunk);
      }
    }
  }
}
