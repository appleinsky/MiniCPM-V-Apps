// Chat page. Mirrors MainActivity.kt + activity_main.xml from the Android demo.
//
// Layout (top → bottom):
//   * AppBar: title + 3 trailing icons (image / clear / model manager)
//   * List: LazyForEach over ChatMessageList, three ItemTemplates
//   * Input bar: TextArea + send button, keyboard-aware
//
// State observed:
//   * engine.state — drives input enabled, keeps title status-line in sync
//   * messageList  — drives the list

import promptAction from '@ohos.promptAction';
import router from '@ohos.router';
import hilog from '@ohos.hilog';
import fs from '@ohos.file.fs';
import resourceManager from '@ohos.resourceManager';

import { LlamaEngine, DEFAULT_PREDICT_LENGTH, TokenStream, KirinTelemetry } from '../engine/LlamaEngine';
import { LlamaState, LlamaStateName } from '../engine/LlamaState';
import { ChatMessage } from '../data/ChatMessage';
import { ChatMessageList } from '../components/ChatMessageList';
import { WelcomeCard } from '../components/WelcomeCard';
import { UserMessageItem } from '../components/UserMessageItem';
import { AiMessageItem } from '../components/AiMessageItem';
import { ImageSliceDialog } from '../components/ImageSliceDialog';
import {
  pickImageOrVideoUri,
  decodeImageFromUri,
  imageInfoString,
  PickedImage,
  PickedMediaUri,
} from '../utils/ImageCodec';
import {
  extractFromUri as extractVideoFromUri,
  videoInfoString,
  PickedVideo,
} from '../utils/VideoFrameExtractor';
import { LocaleManager } from '../manager/LocaleManager';

const DOMAIN = 0xC0DE;
const TAG = 'Index';

// Debug-only: list of test images bundled in `entry/src/main/resources/rawfile/`.
// They are surfaced through a long-press on the image button so QA can verify
// the vision path on a fresh device with no media permissions / gallery items.
class DebugImageChoice {
  readonly name: string;
  readonly file: string;
  readonly info: string;
  constructor(name: string, file: string, info: string) {
    this.name = name;
    this.file = file;
    this.info = info;
  }
}

const DEBUG_IMAGE_CHOICES: DebugImageChoice[] = [
  new DebugImageChoice('红方框 + 蓝圆 (几何)',         'test_image.png',        '480x320 PNG'),
  new DebugImageChoice('火车票 D705 北京→上海 (中文OCR)', 'test_ticket.jpg',       '1000x675 JPG'),
  new DebugImageChoice('中国南航 A380 飞机 (实拍)',      'test_airplane.jpg',     '1920x1440 JPG'),
];

@Entry
@Component
struct Index {
  @State stateName: LlamaStateName = 'Uninitialized';
  @State isModelReady: boolean = false;
  @State isVisionSupported: boolean = false;
  @State isKirinNpu: boolean = false;
  @State metrics: KirinTelemetry = new KirinTelemetry();
  @State sharedPrefix: boolean = true;
  @State qwenLes2: boolean = false;
  private metricsTimer: number = -1;
  private pageVisible: boolean = true;
  @State isTextOnly: boolean = false;
  @State supportsThinking: boolean = false;
  @State enableThinking: boolean = false;
  @State inputText: string = '';
  @State messageList: ChatMessageList = new ChatMessageList();

  private engine: LlamaEngine | null = null;
  private engineListener = (s: LlamaState) => this.onEngineState(s);
  private hasAutoLoaded: boolean = false;
  private messageIdCounter: number = 1;
  private currentStream: TokenStream | null = null;
  private isImagePrefilled: boolean = false;
  private listScroller: Scroller = new Scroller();

  // Slice cap currently shown by the dialog.  We pre-warm it from prefs
  // in aboutToAppear so the dialog opens to the right starting position
  // even if the user hasn't loaded a model yet.
  @State imageMaxSlice: number = 1;
  // Lazy: rebuilt each time the user taps the slider button so that
  // `initialValue` reflects the latest persisted choice.
  private imageSliceDialogController: CustomDialogController | null = null;
  // Tracks the locale tag at page creation time so onPageShow can
  // detect a locale change (e.g. user switched language in ModelManager)
  // and refresh non-$r() strings like statusText.
  private createdWithLocale: string = '';
  private resMgr: resourceManager.ResourceManager | null = null;

  private str(name: string): string {
    return this.resMgr!.getStringByNameSync(name);
  }

  aboutToAppear(): void {
    this.resMgr = getContext(this).resourceManager;
    this.createdWithLocale = LocaleManager.currentLanguageSync();
    this.engine = LlamaEngine.getInstance(getContext(this));
    this.messageList.push(ChatMessage.welcome());
    this.engine.addListener(this.engineListener);
    const selected = LlamaEngine.getSelectedModel(getContext(this));
    this.isTextOnly = selected.isTextOnly;
    this.supportsThinking = selected.supportsThinking;
    LlamaEngine.getImageMaxSliceNums(getContext(this)).then((v: number) => {
      this.imageMaxSlice = v;
    });
    LlamaEngine.getEnableThinking(getContext(this)).then((v: boolean) => {
      this.enableThinking = v;
    });
  }

  aboutToDisappear(): void {
    this.stopMetrics();
    if (this.engine) {
      this.engine.removeListener(this.engineListener);
    }
  }

  onPageHide(): void {
    this.pageVisible = false;
    this.stopMetrics();
  }

  onPageShow(): void {
    this.pageVisible = true;
    if (this.isKirinNpu) this.updateMetrics();
    // Detect locale change (e.g. user switched language in ModelManager)
    // and force statusText to re-resolve from resources.
    const currentLocale = LocaleManager.currentLanguageSync();
    if (this.createdWithLocale !== currentLocale) {
      this.createdWithLocale = currentLocale;
      // Trigger statusText refresh by re-evaluating from engine state.
      if (this.engine) {
        const state = this.engine.getCurrentState();
        this.onEngineState(state);
      }
      // $r() bindings auto-refresh via setAppPreferredLanguage; only
      // programmatically-resolved strings (statusText) need a manual nudge.
      // Force a stateName re-assignment to trigger build() re-evaluation.
      const tmp = this.stateName;
      this.stateName = 'Uninitialized';
      this.stateName = tmp;
    }
  }

  // ------------------------------------------------------------------
  // State machine wiring (mirrors MainActivity.observeEngineState)
  // ------------------------------------------------------------------

  private onEngineState(state: LlamaState): void {
    this.stateName = state.name;
    if (state.name === 'LoadingModel' || state.name === 'UnloadingModel' || state.name === 'Error') {
      this.isKirinNpu = false;
      this.metrics = new KirinTelemetry();
    }
    this.stopMetrics();
    if (state.name === 'Generating' && this.isKirinNpu) this.updateMetrics();
    switch (state.name) {
      case 'Initialized':
        this.isModelReady = false;
        if (!this.hasAutoLoaded) {
          this.hasAutoLoaded = true;
          this.loadDefaultModel();
        }
        break;
      case 'ModelReady':
        this.isModelReady = true;
        const wasVision = this.isVisionSupported;
        this.isVisionSupported = !!this.engine && this.engine.isVisionSupported();
        this.isKirinNpu = !!this.engine && this.engine.isKirinNpuActive();
        this.sharedPrefix = this.engine ? this.engine.sharedPrefixEnabled() : true;
        if (this.engine) this.qwenLes2 = this.engine.qwenLes2;
        if (this.isKirinNpu) this.updateMetrics();
        const selected = LlamaEngine.getSelectedModel(getContext(this));
        this.isTextOnly = selected.isTextOnly;
        this.supportsThinking = selected.supportsThinking;
        // When vision support state changes (model switch), clear the chat
        // and show a fresh welcome card. Use a unique id so LazyForEach's
        // key changes and it creates a brand-new WelcomeCard component
        // instead of reusing the cached one with stale props.
        if (wasVision !== this.isVisionSupported) {
          this.messageList.clear();
          const w = ChatMessage.welcome();
          w.id = this.messageIdCounter++;
          this.messageList.push(w);
          this.isImagePrefilled = false;
        }
        break;
      case 'PrefillingImage':
        this.isModelReady = true;
        break;
      case 'Error':
        this.isModelReady = false;
        if (state.errorMessage) {
          promptAction.showToast({ message: `${this.str('status_error')}: ${state.errorMessage}`, duration: 3000 });
        }
        break;
      default:
        this.isModelReady = false;
        break;
    }
  }

  private async loadDefaultModel(): Promise<void> {
    if (!this.engine) return;
    const ctx = getContext(this);
    const selectedModel = LlamaEngine.getSelectedModel(ctx);

    // Step 1: if the selected model is missing on disk, download it first.
    // The downloader is already serial-safe (LlamaEngine.serial chain) so we
    // can call it directly here.  This way users with a clean install don't
    // need to manually open the Model Manager page just to fetch a model.
    let modelPath = LlamaEngine.modelPath(ctx);
    let mmprojPath = LlamaEngine.mmprojPath(ctx);
    if (selectedModel.isKirinNpu) {
      if (!LlamaEngine.modelsExist(ctx)) modelPath = LlamaEngine.legacyMiniPath(ctx);
      if (modelPath.length === 0) {
        hilog.warn(DOMAIN, TAG, 'Kirin 9050 NPU weights missing in models/%{public}s', selectedModel.id);
        // Large OBS transfers require an explicit tap in Model Manager.
        setTimeout(() => {
          router.pushUrl({ url: 'pages/ModelManager' }).catch(() => {
            promptAction.showToast({ message: this.str('toast_model_not_found'), duration: 4000 });
          });
        }, 100);
        return;
      }
      try {
        await this.engine.loadModel(modelPath, mmprojPath, 0, false);
      } catch (e) {
        hilog.error(DOMAIN, TAG, 'loadDefaultModel (Kirin NPU) failed: %{public}s', `${e}`);
        this.engine.resetToInitialized();
        this.hasAutoLoaded = false;
        promptAction.showToast({ message: this.str('toast_model_load_failed').replace('%s', `${e}`), duration: 4000 });
      }
      return;
    }
    const needsDownload = !fs.accessSync(modelPath) ||
        (!selectedModel.isTextOnly && !!mmprojPath && !fs.accessSync(mmprojPath));
    if (needsDownload) {
      hilog.info(DOMAIN, TAG, 'Default model missing, auto-downloading...');
      promptAction.showToast({ message: this.str('toast_first_use_downloading'), duration: 3000 });
      try {
        await LlamaEngine.downloadModels(ctx, (msg: string) => {
          hilog.info(DOMAIN, TAG, 'download: %{public}s', msg);
        });
      } catch (e) {
        hilog.error(DOMAIN, TAG, 'auto download failed: %{public}s', `${e}`);
        this.engine.resetToInitialized();
        this.hasAutoLoaded = false;
        promptAction.showToast({ message: `${this.str('toast_download_failed').replace('%s', `${e}`)}`, duration: 5000 });
        return;
      }
      // Path strings may have been refreshed by legacy-name migrations.
      modelPath = LlamaEngine.modelPath(ctx);
      mmprojPath = LlamaEngine.mmprojPath(ctx);
    }

    if (!fs.accessSync(modelPath)) {
      promptAction.showToast({ message: this.str('toast_model_file_missing'), duration: 4000 });
      return;
    }
    try {
      const mm = (mmprojPath && fs.accessSync(mmprojPath)) ? mmprojPath : null;
      await this.engine.loadModel(modelPath, mm, selectedModel.moeSlotBank, selectedModel.noExtraBufts);
      // No default system prompt: aligned with iOS opt-r1 (see LlamaEngine.ets).
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'loadDefaultModel failed: %{public}s', `${e}`);
      this.engine.resetToInitialized();
      this.hasAutoLoaded = false;
      promptAction.showToast({ message: this.str('toast_model_load_failed').replace('%s', `${e}`), duration: 4000 });
    }
  }

  // ------------------------------------------------------------------
  // User actions
  // ------------------------------------------------------------------

  private onClickClear(): void {
    // ArkUI AlertDialog renders `primaryButton` on the left and `secondaryButton`
    // on the right. Most users (especially those coming from iOS / Material)
    // expect the confirm action on the right, so we put `取消` first (left)
    // and `确定` second (right), and tint `确定` with the primary color to
    // keep it visually emphasised.
    AlertDialog.show({
      title: this.str('clear_chat'),
      message: this.str('clear_chat_confirm'),
      autoCancel: true,
      primaryButton: {
        value: this.str('btn_cancel'),
        action: () => undefined,
      },
      secondaryButton: {
        value: this.str('btn_confirm'),
        fontColor: $r('app.color.primary'),
        action: () => this.doClear(),
      },
    });
  }

  private async doClear(): Promise<void> {
    if (!this.engine) return;
    try {
      await this.engine.clearContext();
      if (this.isKirinNpu) this.updateMetrics();
      // No default system prompt: aligned with iOS opt-r1.
      this.messageList.clear();
      this.messageList.push(ChatMessage.welcome());
      this.messageIdCounter = 1;
      this.isImagePrefilled = false;
      promptAction.showToast({ message: this.str('clear_chat_toast'), duration: 1500 });
    } catch (e) {
      promptAction.showToast({ message: this.str('toast_clear_chat_failed').replace('%s', `${e}`), duration: 3000 });
    }
  }

  // Debug-only: long-press the image button to cycle through the bundled
  // rawfile test images.  Each long-press picks the next image (wraps around)
  // and prefills it (after clearing context).  Useful on a fresh device with
  // no media permission / no gallery items.
  private debugChoiceCursor: number = 0;
  private onLongPressImageDebug(): void {
    if (!this.isModelReady || !this.isVisionSupported) {
      promptAction.showToast({ message: this.str('toast_model_not_ready'), duration: 1500 });
      return;
    }
    const c = DEBUG_IMAGE_CHOICES[this.debugChoiceCursor % DEBUG_IMAGE_CHOICES.length];
    this.debugChoiceCursor = (this.debugChoiceCursor + 1) % DEBUG_IMAGE_CHOICES.length;
    promptAction.showToast({ message: `调试图: ${c.name}`, duration: 1500 });
    this.prefillDebugImage(c);
  }

  private async prefillDebugImage(c: DebugImageChoice): Promise<void> {
    try {
      // Reset context first so each debug image starts in a clean state and
      // does not get confused with previously prefilled debug images.
      await this.engine!.clearContext();
      // No default system prompt: aligned with iOS opt-r1.
      this.messageList.clear();
      this.messageList.push(ChatMessage.welcome());
      this.messageIdCounter = 1;
      this.isImagePrefilled = false;

      const ctx = getContext(this);
      const rawBuf = await ctx.resourceManager.getRawFileContent(c.file);
      const bytes: ArrayBuffer = rawBuf.buffer.slice(
        rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength
      );
      hilog.info(DOMAIN, TAG, 'Debug: prefilling rawfile/%{public}s (%{public}d bytes)',
                 c.file, bytes.byteLength);
      const id = this.messageIdCounter++;
      const msg = ChatMessage.user(id, `[调试图: ${c.name}]`, null, c.info, true);
      this.messageList.push(msg);
      this.scrollToEnd();
      await this.engine!.prefillImage(bytes);
      this.isImagePrefilled = true;
      const idx = this.messageList.indexOfId(id);
      if (idx >= 0) {
        const m = this.messageList.getData(idx);
        m.isPrefilling = false;
        this.messageList.notifyChange(idx);
      }
      promptAction.showToast({ message: `${c.name} 已 prefill`, duration: 2000 });
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'prefillDebugImage failed: %{public}s', `${e}`);
      promptAction.showToast({ message: `调试图 prefill 失败: ${e}`, duration: 3000 });
    }
  }

  private async onClickPickImage(): Promise<void> {
    if (!this.isModelReady) {
      promptAction.showToast({ message: this.str('toast_load_model_first'), duration: 1500 });
      return;
    }
    if (!this.isVisionSupported) {
      promptAction.showToast({ message: this.str('toast_vision_not_supported'), duration: 1500 });
      return;
    }
    let pickedUri: PickedMediaUri | null = null;
    try {
      pickedUri = await pickImageOrVideoUri();
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'pickImageOrVideoUri failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_pick_media_failed').replace('%s', `${e}`), duration: 3000 });
      return;
    }
    if (!pickedUri) return;

    if (pickedUri.isVideo) {
      await this.handlePickedVideo(pickedUri.uri);
    } else {
      await this.handlePickedImage(pickedUri.uri);
    }
  }

  private async handlePickedImage(uri: string): Promise<void> {
    let picked: PickedImage;
    try {
      picked = await decodeImageFromUri(uri);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'decodeImageFromUri failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_image_decode_failed').replace('%s', `${e}`), duration: 3000 });
      return;
    }

    const id = this.messageIdCounter++;
    const message = ChatMessage.user(id, '', picked.pixelMap, imageInfoString(picked), true, false);
    this.messageList.push(message);
    this.scrollToEnd();

    try {
      await this.engine!.prefillImage(picked.pngBytes);
      this.isImagePrefilled = true;
      const idx = this.messageList.indexOfId(id);
      if (idx >= 0) {
        const m = this.messageList.getData(idx);
        m.isPrefilling = false;
        this.messageList.notifyChange(idx);
      }
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'prefillImage failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_image_process_failed').replace('%s', `${e}`), duration: 3000 });
    }
  }

  /**
   * Video-understanding pipeline (iOS-equivalent
   * MBHomeViewController+CaptureVideo.processVideoFrame):
   * extract up to 64 uniformly-sampled frames, append a single chat
   * cell with the first frame as thumbnail, then hand the frames to
   * LlamaEngine.prefillVideoFrames which loops `prefillImage(...)`
   * under a temporary slice=1 cap.
   *
   * Gated to MiniCPM-V-4.6 because that's where iOS enables the
   * feature and where the native nCtx bump to 8192 takes effect (see
   * Prepare() in llama_napi.cpp).
   */
  private async handlePickedVideo(uri: string): Promise<void> {
    if (!this.engine!.isVideoUnderstandingSupported()) {
      promptAction.showToast({
        message: this.str('video_only_v46'),
        duration: 4000,
      });
      return;
    }
    const id = this.messageIdCounter++;
    const startMs = Date.now();
    let video: PickedVideo | null = null;
    try {
      video = await extractVideoFromUri(uri);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'video extract failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_video_extract_failed').replace('%s', `${e}`), duration: 4000 });
      return;
    }
    if (!video) return;

    const baseInfo = videoInfoString(video, this.resMgr!);
    hilog.info(DOMAIN, TAG, 'Video info: %{public}s', baseInfo);

    const message = ChatMessage.user(id, '', video.thumbnail, baseInfo, true, true);
    this.messageList.push(message);
    this.scrollToEnd();

    try {
      await this.engine!.prefillVideoFrames(video.frames, (current: number, total: number): void => {
        const idx = this.messageList.indexOfId(id);
        if (idx >= 0) {
          const m = this.messageList.getData(idx);
          m.imageInfo = this.str('video_processing_progress').replace('%s', baseInfo).replace('%d', `${current}`).replace('%d', `${total}`);
          this.messageList.notifyChange(idx);
        }
      });
      this.isImagePrefilled = true;
      const elapsedSec = ((Date.now() - startMs) / 1000.0).toFixed(1);
      const idx = this.messageList.indexOfId(id);
      if (idx >= 0) {
        const m = this.messageList.getData(idx);
        m.imageInfo = this.str('video_preprocessing_done').replace('%s', baseInfo).replace('%s', elapsedSec);
        m.isPrefilling = false;
        this.messageList.notifyChange(idx);
      }
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'prefillVideoFrames failed: %{public}s', `${e}`);
      const idx = this.messageList.indexOfId(id);
      if (idx >= 0) {
        this.messageList.removeAt(idx);
      }
      promptAction.showToast({ message: this.str('toast_video_process_failed').replace('%s', `${e}`), duration: 4000 });
    }
  }

  private onClickModelManager(): void {
    router.pushUrl({ url: 'pages/ModelManager' }).catch((e: object) => {
      hilog.error(DOMAIN, TAG, 'pushUrl failed: %{public}s', `${e}`);
    });
  }

  // Open the slice-cap picker. Re-create the dialog controller every
  // time so `initialValue` reflects whatever the user picked last (or
  // the persisted-prefs value on a cold open).
  private async onClickImageSlice(): Promise<void> {
    const initial = await LlamaEngine.getImageMaxSliceNums(getContext(this));
    this.imageMaxSlice = initial;
    this.imageSliceDialogController = new CustomDialogController({
      builder: ImageSliceDialog({
        engine: this.engine,
        initialValue: initial,
      }),
      autoCancel: true,
      customStyle: true,
      alignment: DialogAlignment.Center,
    });
    this.imageSliceDialogController.open();
  }

  private onClickThinkToggle(): void {
    const next = !this.enableThinking;
    this.enableThinking = next;
    if (this.engine) {
      this.engine.setEnableThinking(next);
    }
  }

  private async onClickSend(): Promise<void> {
    if (!this.engine) return;
    const text = this.inputText.trim();
    if (text.length === 0) {
      promptAction.showToast({ message: this.str('toast_empty_input'), duration: 1500 });
      return;
    }
    this.inputText = '';

    const userId = this.messageIdCounter++;
    this.messageList.push(ChatMessage.user(userId, text));

    const aiId = this.messageIdCounter++;
    const aiMsg = ChatMessage.ai(aiId, '', true);
    this.messageList.push(aiMsg);
    const aiIdx = this.messageList.totalCount() - 1;
    this.scrollToEnd();
    this.isImagePrefilled = false;

    try {
      const stream = this.engine.sendUserPrompt(text, DEFAULT_PREDICT_LENGTH);
      this.currentStream = stream;
      let acc = '';
      while (true) {
        const chunk = await stream.next();
        if (chunk.done) break;
        acc += chunk.value;
        aiMsg.text = acc;
        this.messageList.notifyChange(aiIdx);
        this.scrollToEnd();
      }
      aiMsg.isGenerating = false;
      this.messageList.notifyChange(aiIdx);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'sendUserPrompt failed: %{public}s', `${e}`);
      aiMsg.text = `${aiMsg.text}\n\n[${this.str('generation_failed_inline').replace('%s', `${e}`)}]`;
      aiMsg.isGenerating = false;
      this.messageList.notifyChange(aiIdx);
    } finally {
      this.currentStream = null;
    }
  }

  private onClickStopGenerating(): void {
    if (this.currentStream) {
      this.currentStream.cancel();
    } else if (this.engine) {
      this.engine.cancelGeneration();
    }
  }

  private scrollToEnd(): void {
    // Defer one frame so the new item has been measured.
    setTimeout(() => {
      const idx = this.messageList.totalCount() - 1;
      if (idx >= 0) {
        this.listScroller.scrollToIndex(idx);
      }
    }, 16);
  }

  // ------------------------------------------------------------------
  // UI
  // ------------------------------------------------------------------

  build() {
    Column() {
      this.AppBar();
      if (this.isKirinNpu) {
        this.MetricStrip();
      }
      this.ChatList();
      this.InputBar();
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.surface'));
  }

  private stopMetrics(): void {
    if (this.metricsTimer !== -1) clearInterval(this.metricsTimer);
    this.metricsTimer = -1;
  }

  private updateMetrics(): void {
    if (!this.engine || !this.pageVisible || !this.isKirinNpu) return;
    this.metrics = this.engine.getTelemetry();
    // During a turn, sample counters independently of streamed text. At rest
    // mapped pages can still be reclaimed, so refresh only changed RSS values.
    if (this.metricsTimer !== -1) return;
    const running = this.stateName === 'Generating';
    if (!running && this.stateName !== 'ModelReady') return;
    this.metricsTimer = setInterval(() => {
      if (!this.engine) return;
      const next = this.engine.getTelemetry();
      if (running || next.rss !== this.metrics.rss) this.metrics = next;
    }, running ? 200 : 3000);
  }

  private metricStatus(): string {
    const m = this.metrics;
    if (this.stateName !== 'Generating' && this.stateName !== 'ModelReady') return this.statusText();
    if (m.phase === 'idle') return this.statusText() + ' · ' + this.str('prefix_settings');
    if (m.phase === 'prefill') {
      return 'Prefill · ' + (m.input > 0 ? (m.cached + m.computed) + '/' + m.input + ' tok · ' + m.mode : '…');
    }
    const label = this.stateName === 'Generating' ? 'Decode' : this.statusText();
    return label + ' · ' + m.output + ' tok · ' + m.mode +
      (m.acceptance > 0 ? ' · ' + m.acceptance.toFixed(2) + '×' : '');
  }

  private showPrefix(): void {
    if (!this.engine || this.stateName !== 'ModelReady') return;
    const m = this.metrics;
    const lines: string[] = [
      this.str(this.isTextOnly ? 'prefix_qwen' : 'prefix_mini'),
      'Prefix  ' + m.cached + '/' + m.input + ' tok · ' + m.mode,
      'Prefill  ' + m.computed + ' tok / ' + m.prefillMs.toFixed(1) + ' ms',
      this.str(this.isTextOnly ? 'hit_qwen' : 'hit_mini'),
      this.str('ram_metric')
    ];
    AlertDialog.show({
      title: this.str('prefix_title') + ' · ' + (this.sharedPrefix ? 'ON' : 'OFF'),
      message: lines.join('\n\n'),
      primaryButton: { value: this.str('btn_cancel'), action: () => undefined },
      secondaryButton: {
        value: this.str(this.sharedPrefix ? 'prefix_disable' : 'prefix_enable'),
        action: () => this.changePrefix()
      }
    });
  }

  private async changePrefix(): Promise<void> {
    if (!this.engine || this.stateName !== 'ModelReady') return;
    try {
      await this.engine.setSharedPrefix(!this.sharedPrefix);
      this.sharedPrefix = this.engine.sharedPrefixEnabled();
      promptAction.showToast({ message: this.str('prefix_title') + (this.sharedPrefix ? ' ON' : ' OFF') });
    } catch (err) {
      this.sharedPrefix = this.engine.sharedPrefixEnabled();
      promptAction.showToast({ message: this.str('prefix_save_failed') });
    }
  }

  private metricValue(label: string): string {
    const m = this.metrics;
    switch (label) {
      case 'Prefill': return m.prefillMs > 0 && m.computed > 0 ?
        (m.computed * 1000 / m.prefillMs).toFixed(1) : '—';
      case 'Decode': return m.output > 1 && m.decodeTps > 0 ? m.decodeTps.toFixed(1) : '—';
      case 'Prefix': return m.input > 0 ? (100 * m.cached / m.input).toFixed(1) + '%' : '—';
      case 'RAM': return m.rss > 0 ? (m.rss / 1024).toFixed(2) : '—';
      case 'Hit': return m.hit >= 0 ? m.hit.toFixed(1) + '%' : '—';
      default: return '—';
    }
  }

  private metricUnit(label: string): string {
    switch (label) {
      case 'Prefix': return this.metrics.input > 0 ? this.metrics.cached + '/' + this.metrics.input :
        (this.sharedPrefix ? 'ON' : 'OFF');
      case 'RAM': return 'GiB RSS';
      case 'Hit': return this.isTextOnly ? 'MoE' : 'DSpark';
      default: return 'tok/s';
    }
  }

  // Keep reads inside the Text builders. Computed arguments are passed by
  // value in ArkUI and otherwise freeze at the first frame of the strip.
  @Builder Metric(label: string) {
    Column({ space: 2 }) {
      Text(label)
        .fontSize(11).fontWeight(FontWeight.Medium)
        .fontColor($r('app.color.on_surface_variant'));
      Text(this.metricValue(label))
        .maxLines(1).minFontSize(11).maxFontSize(16).height(22)
        .fontWeight(FontWeight.Bold)
        .fontColor(label === 'Prefix' && this.metrics.cached > 0 ? $r('app.color.primary') : $r('app.color.on_surface'));
      Text(this.metricUnit(label))
        .maxLines(1).minFontSize(8).maxFontSize(10).height(14)
        .fontColor($r('app.color.on_surface_variant'));
    }
    .layoutWeight(1)
    .alignItems(HorizontalAlign.Center);
  }

  @Builder MetricStrip() {
    Row() {
      this.Metric('Prefill');
      this.Metric('Decode');
      this.Metric('Prefix');
      this.Metric('RAM');
      this.Metric('Hit');
    }
    .width('100%')
    .padding({ top: 8, bottom: 8, left: 6, right: 6 })
    .backgroundColor($r('app.color.surface_variant'))
    .onClick(() => this.showPrefix());
  }

  @Builder AppBar() {
    Row() {
      Column() {
        Text(this.isKirinNpu ? (this.isTextOnly ? 'Qwen4 35B-A3B · ' + (this.qwenLes2 ? 'LES2' : 'Top-8') : 'MiniCPM-V 4.7 NPU') : (this.isVisionSupported ? 'MiniCPM-V' : 'MiniCPM'))
          .fontSize(18)
          .fontWeight(FontWeight.Bold)
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .fontColor($r('app.color.on_surface'));
        Text(this.isKirinNpu ? this.metricStatus() : this.statusText())
          .fontSize(11)
          .maxLines(1)
          .textOverflow({ overflow: TextOverflow.Ellipsis })
          .fontColor($r('app.color.on_surface_variant'))
          .margin({ top: 2 })
          .onClick(() => {
            if (!this.isKirinNpu || this.stateName !== 'ModelReady' || !this.engine) return;
            const fields = this.engine.getNpuStats(true).split(' | ');
            if (this.isTextOnly) {
              const fresh = this.messageList.totalCount() <= 1;
              const info = this.str('qwen_router_info');
              if (!fresh) {
                fields.push(this.str('qwen_router_fresh'));
                promptAction.showDialog({ title: 'Qwen4 35B-A3B', message: fields.join('\n') + '\n\n' + info,
                  buttons: [{ text: 'OK', color: '#2468CB' }] }).catch(() => {});
                return;
              }
              AlertDialog.show({
                title: 'Qwen4 35B-A3B · ' + (this.qwenLes2 ? 'LES2' : 'Top-8'),
                message: info,
                primaryButton: { value: this.str('btn_cancel'), action: () => undefined },
                secondaryButton: {
                  value: this.str(this.qwenLes2 ? 'qwen_top8' : 'qwen_fast'),
                  action: () => {
                    if (!this.engine || this.stateName !== 'ModelReady' || this.messageList.totalCount() > 1) return;
                    this.qwenLes2 = !this.qwenLes2;
                    this.engine.qwenLes2 = this.qwenLes2;
                  }
                }
              });
              return;
            }
            if (fields.length !== 2) return;
            // Show only aggregate timings, never the prompt or generated text.
            const metrics = fields[1].split(' ');
            const lines: string[] = [];
            for (const field of metrics) {
              const kv = field.split('=');
              if (kv.length !== 2) continue;
              const v = kv[1].split('/');
              if (kv[0] === 'pp') lines.push(`Prefill  ${v[0]} tok / ${v[1]} ms`);
              if (kv[0] === 'cached') lines.push(`Cached  ${v[0]} tok`);
              if (kv[0] === 'pp_ops' && v.length === 4) {
                lines.push(`Backbone  ${(Number(v[0]) + Number(v[1])).toFixed(2)} ms`);
                lines.push(`Head  ${v[2]} ms · Append  ${v[3]} ms`);
              }
              if (kv[0] === 'embed') lines.push(`Prefill embedding  ${v[0]} ms`);
              if (kv[0] === 'cpu' && Number(v[0]) >= 0) lines.push(`Worker CPU  ${v[0]} ms`);
              if (kv[0] === 'loops' && Number(v[0]) > 0) lines.push(`Loop corrections  ${v[0]}`);
              if (kv[0] === 'gap') lines.push(`Turn gap  ${v[0]} ms`);
              if (kv[0] === 'tg') lines.push(`Decode  ${v[0]} tok / ${v[1]} ms`);
              if (kv[0] === 'err') lines.push(`NPU errors  ${v[0]}`);
              if (kv[0] === 'ds' && v.length === 3) {
                lines.push(`DSpark  ${v[0]}/${v[1]} accepted · ${v[2]} rounds`);
              }
            }
            if (lines.length > 0) {
              promptAction.showDialog({ title: 'MiniCPM-V 4.7 NPU', message: lines.join('\n'),
                buttons: [{ text: 'OK', color: '#2468CB' }] }).catch(() => {});
            }
          });
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
      .padding({ left: 16 });

      // Image slice button — hidden for text-only models and Kirin NPU fixed 336x336 ViT
      if (this.isVisionSupported && !this.isKirinNpu) {
        Button({ type: ButtonType.Circle, stateEffect: true }) {
          Image($r('app.media.ic_image_slice'))
            .width(22).height(22)
            .fillColor($r('app.color.on_surface_variant'));
        }
        .width(40).height(40).margin({ right: 4 })
        .backgroundColor(Color.Transparent)
        .onClick(() => { this.onClickImageSlice(); });
      }

      // One-tap entry into MiniCPM-o 5.5 Full-Duplex Streaming Voice UI
      Button('O5.5 全双工')
        .fontSize(11)
        .fontWeight(FontWeight.Bold)
        .fontColor('#042F2E')
        .backgroundColor('#34D399')
        .height(30)
        .padding({ left: 10, right: 10 })
        .borderRadius(15)
        .margin({ right: 6 })
        .onClick(() => {
          router.pushUrl({ url: 'pages/Omni55Page' }).catch((e: object) => {
            hilog.error(DOMAIN, TAG, 'push Omni55Page failed: %{public}s', `${e}`);
          });
        });

      Button({ type: ButtonType.Circle, stateEffect: true }) {
        Image($r('app.media.ic_delete'))
          .width(22).height(22)
          .fillColor($r('app.color.on_surface_variant'));
      }
      .width(40).height(40).margin({ right: 4 })
      .backgroundColor(Color.Transparent)
      .enabled(this.isModelReady)
      .onClick(() => this.onClickClear());

      Button({ type: ButtonType.Circle, stateEffect: true }) {
        Image($r('app.media.ic_settings'))
          .width(22).height(22)
          .fillColor($r('app.color.on_surface_variant'));
      }
      .width(40).height(40).margin({ right: 12 })
      .backgroundColor(Color.Transparent)
      .onClick(() => this.onClickModelManager());
    }
    .width('100%')
    .height(56)
    .alignItems(VerticalAlign.Center)
    .backgroundColor($r('app.color.surface'))
    .border({ width: { bottom: 0.5 }, color: $r('app.color.outline') });
  }

  @Builder ChatList() {
    List({ space: 0, scroller: this.listScroller }) {
      LazyForEach(this.messageList, (msg: ChatMessage) => {
        ListItem() {
          if (msg.kind === 'welcome') {
            WelcomeCard({
              isTextOnly: !this.isVisionSupported,
              onSuggestion: (s: string) => {
                this.inputText = s;
                this.onClickSend();
              },
            });
          } else if (msg.kind === 'user') {
            UserMessageItem({ message: msg });
          } else {
            AiMessageItem({
              message: msg,
              onStop: () => this.onClickStopGenerating(),
            });
          }
        }
      }, (msg: ChatMessage) => ChatMessageList.keyForMessage(msg))
    }
    .layoutWeight(1)
    .width('100%')
    .listDirection(Axis.Vertical)
    .scrollBar(BarState.Auto);
  }

  // Bottom input bar.  Layout (mirrors Android `activity_main.xml`):
  //   [ TextArea  |  image?  |  think?  |  send ]
  //
  // Long-press on the image button triggers the bundled rawfile test images
  // for QA without a media library.
  @Builder InputBar() {
    Row({ space: 4 }) {
      TextArea({ placeholder: $r('app.string.input_hint'), text: this.inputText })
        .layoutWeight(1)
        .height(48)
        .padding({ left: 16, right: 12 })
        .backgroundColor(Color.Transparent)
        .borderRadius(24)
        .enabled(this.isModelReady)
        .onChange((v: string) => { this.inputText = v; });

      // Image picker button — hidden for text-only models.
      // Single tap → system photo picker. Long-press → bundled debug images.
      if (this.isVisionSupported) {
        Button({ type: ButtonType.Circle, stateEffect: true }) {
          Image($r('app.media.ic_image'))
            .width(22).height(22)
            .fillColor($r('app.color.on_surface_variant'));
        }
        .width(40).height(40)
        .backgroundColor(Color.Transparent)
        .enabled(this.isModelReady)
        .onClick(() => this.onClickPickImage())
        .priorityGesture(
          LongPressGesture({ repeat: false, duration: 500 })
            .onAction(() => this.onLongPressImageDebug()),
        );
      }

      if (this.supportsThinking) {
        this.ThinkChip();
      }

      Button({ type: ButtonType.Circle, stateEffect: true }) {
        Image($r('app.media.ic_send'))
          .width(22).height(22)
          .fillColor(this.isModelReady && this.inputText.trim().length > 0
                       ? $r('app.color.primary')
                       : $r('app.color.on_surface_variant'));
      }
      .width(40).height(40)
      .backgroundColor(Color.Transparent)
      .enabled(this.isModelReady && this.inputText.trim().length > 0)
      .onClick(() => this.onClickSend());
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
    .padding({ left: 12, right: 8, top: 8, bottom: 8 })
    .margin({ left: 12, right: 12, top: 6, bottom: 12 })
    .backgroundColor($r('app.color.surface_variant'))
    .borderRadius(28);
  }

  @Builder ThinkChip() {
    Button({ type: ButtonType.Normal, stateEffect: true }) {
      Row({ space: 4 }) {
        Image($r('app.media.ic_lightbulb'))
          .width(16).height(16)
          .fillColor(this.enableThinking
            ? $r('app.color.primary')
            : $r('app.color.on_surface_variant'));
        Text($r('app.string.think_toggle'))
          .fontSize(12)
          .fontColor(this.enableThinking
            ? $r('app.color.primary')
            : $r('app.color.on_surface_variant'));
      }
    }
    .height(32)
    .padding({ left: 10, right: 10 })
    .borderRadius(16)
    .backgroundColor(this.enableThinking
      ? $r('app.color.primary_container')
      : Color.Transparent)
    .border({
      width: 1,
      color: this.enableThinking ? $r('app.color.primary') : $r('app.color.outline'),
    })
    .onClick(() => this.onClickThinkToggle());
  }

  // Translates the engine state into a one-line status under the title.
  private statusText(): string {
    switch (this.stateName) {
      case 'Uninitialized':           return this.str('status_uninitialized');
      case 'Initializing':            return this.str('status_initializing');
      case 'Initialized':             return this.str('status_initialized');
      case 'LoadingModel':            return this.str('status_loading');
      case 'ModelReady':              return this.str('status_ready');
      case 'ProcessingSystemPrompt':  return this.str('status_processing_system_prompt');
      case 'PrefillingImage':         return this.str('status_prefilling_image');
      case 'ProcessingUserPrompt':    return this.str('status_processing_user_prompt');
      case 'Generating':              return this.str('status_generating');
      case 'UnloadingModel':          return this.str('status_unloading');
      case 'Error':                   return this.str('status_error');
      default:                        return '';
    }
  }
}
