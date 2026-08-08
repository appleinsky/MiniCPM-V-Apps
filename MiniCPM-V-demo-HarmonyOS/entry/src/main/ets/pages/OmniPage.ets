// MiniCPM-o 4.5 omni voice-chat page (half-duplex): text or 16kHz WAV in,
// streaming text + optional streaming 24kHz TTS out.
// First client implementation of MiniCPM-o 4.5 omni inference; no
// Android/iOS counterpart yet.
//
// Layout mirrors Index.ets (top → bottom):
//   * AppBar: title + status line, new-chat / model-manager buttons
//   * List: LazyForEach over ChatMessageList (welcome / user / ai items)
//   * Input bar: TextArea + image button (tap to pick an image attachment,
//     long-press for bundled debug images) + mic button (tap to record, tap
//     again to stop and send) + send button
//
// Audio playback: the page registers an OmniAudioSink on the engine in
// aboutToAppear; the first non-empty PCM chunk starts a 24kHz stream
// renderer, subsequent chunks are written through, and the empty-chunk
// end marker drains and releases it.

import promptAction from '@ohos.promptAction';
import router from '@ohos.router';
import hilog from '@ohos.hilog';
import resourceManager from '@ohos.resourceManager';
import abilityAccessCtrl from '@ohos.abilityAccessCtrl';
import common from '@ohos.app.ability.common';
import fs from '@ohos.file.fs';

import { OmniEngine, OmniStream } from '../engine/OmniEngine';
import { OmniState, OmniStateName } from '../engine/OmniState';
import { ChatMessage } from '../data/ChatMessage';
import { ChatMessageList } from '../components/ChatMessageList';
import { WelcomeCard } from '../components/WelcomeCard';
import { UserMessageItem } from '../components/UserMessageItem';
import { AiMessageItem } from '../components/AiMessageItem';
import { AudioRecorder, RecorderError } from '../utils/AudioRecorder';
import { AudioPlayer } from '../utils/AudioPlayer';
import { PickedImage, pickAndDecodeImage, decodeImageFromUri, imageInfoString } from '../utils/ImageCodec';

const DOMAIN = 0xC0DE;
const TAG = 'OmniPage';

// Token2Wav synthesis rate (fixed by the model, see minicpmo_napi.cpp).
const OMNI_TTS_SAMPLE_RATE = 24000;
// Pre-roll before starting playback: ~2 s of 24 kHz PCM16. Smooths the
// bursty token2wav output (see onAudioChunk).
const OMNI_TTS_PREROLL_BYTES = 24000 * 2 * 2;

// 调试用：entry/src/main/resources/rawfile/ 下的内置测试图列表。
// 长按输入栏图片按钮轮播选择，方便在无相册内容/无媒体权限的新设备上
// 验证视觉链路（与 Index.ets 的 onLongPressImageDebug 同一思路）。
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
  new DebugImageChoice('红方框 + 蓝圆 (几何)',         'test_image.png',    '480x320 PNG'),
  new DebugImageChoice('火车票 D705 北京→上海 (中文OCR)', 'test_ticket.jpg',   '1000x675 JPG'),
  new DebugImageChoice('中国南航 A380 飞机 (实拍)',      'test_airplane.jpg', '1920x1440 JPG'),
];

@Entry
@Component
struct OmniPage {
  @State stateName: OmniStateName = 'Uninitialized';
  @State errorText: string = '';
  @State isModelReady: boolean = false;
  @State inputText: string = '';
  @State recording: boolean = false;
  @State loadProgress: string = '';
  @State messageList: ChatMessageList = new ChatMessageList();
  // 待发送图片附件：选图后先暂存，随下一次发送一起作为 imgPath 交给引擎。
  @State pendingImage: PickedImage | null = null;
  // pngBytes 落盘后的临时文件路径（cacheDir/omni_img_<ts>.png）。
  private pendingImagePath: string = '';
  // Staged-loading toggles (default off — full omni stack OOMs the device).
  @State prefTts: boolean = false;
  @State prefVision: boolean = false;

  private engine: OmniEngine | null = null;
  private engineListener = (s: OmniState) => this.onEngineState(s);
  private messageIdCounter: number = 1;
  private currentStream: OmniStream | null = null;
  private listScroller: Scroller = new Scroller();
  private recorder: AudioRecorder = new AudioRecorder();
  private player: AudioPlayer = new AudioPlayer();
  private resMgr: resourceManager.ResourceManager | null = null;

  // Streaming-playback bookkeeping for the engine audio sink.
  private streamPlaying: boolean = false;
  private audioStart: Promise<void> | null = null;

  private str(name: string): string {
    return this.resMgr ? this.resMgr.getStringByNameSync(name) : name;
  }

  aboutToAppear(): void {
    this.resMgr = getContext(this).resourceManager;
    this.engine = OmniEngine.getInstance(getContext(this));
    this.prefTts = OmniEngine.isTtsPreferred(getContext(this));
    this.prefVision = OmniEngine.isVisionPreferred(getContext(this));
    this.messageList.push(ChatMessage.welcome());
    this.engine.addListener(this.engineListener);
    this.engine.setAudioSink((pcm: ArrayBuffer) => this.onAudioChunk(pcm));
  }

  aboutToDisappear(): void {
    if (this.engine) {
      this.engine.setAudioSink(null);
      this.engine.removeListener(this.engineListener);
    }
    if (this.currentStream) {
      this.currentStream.cancel();
      this.currentStream = null;
    }
    if (this.recording) {
      this.recorder.stop().then(() => undefined);
      this.recording = false;
    }
    this.stopAudioPlayback();
  }

  onPageShow(): void {
    hilog.info(DOMAIN, TAG, 'onPageShow: state=%{public}s', this.stateName);
    // No auto-load: the omni stack is memory-heavy and the user picks the
    // TTS/vision toggles first, then taps "加载模型" explicitly.
  }

  // ------------------------------------------------------------------
  // State machine wiring (mirrors Index.observeEngineState)
  // ------------------------------------------------------------------

  private onEngineState(state: OmniState): void {
    this.stateName = state.name;
    this.errorText = state.errorMessage ?? '';
    switch (state.name) {
      case 'Initialized':
        this.isModelReady = false;
        break;
      case 'ModelReady':
        this.isModelReady = true;
        this.loadProgress = '';
        break;
      case 'Error':
        this.isModelReady = false;
        if (state.errorMessage) {
          promptAction.showToast({ message: `${this.str('status_error')}: ${state.errorMessage}`, duration: 4000 });
        }
        break;
      default:
        this.isModelReady = false;
        break;
    }
  }

  private async loadOmniModel(): Promise<void> {
    if (!this.engine) {
      return;
    }
    try {
      await this.engine.loadModel((msg: string) => {
        this.loadProgress = msg;
      });
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'loadOmniModel failed: %{public}s', `${e}`);
    }
  }

  // ------------------------------------------------------------------
  // Sending turns (text or recorded voice)
  // ------------------------------------------------------------------

  private async onClickSend(): Promise<void> {
    const text = this.inputText.trim();
    // 有图片附件时允许空文本发送（text 传 ''）。
    const img = this.pendingImage;
    if (text.length === 0 && img === null) {
      promptAction.showToast({ message: this.str('toast_empty_input'), duration: 1500 });
      return;
    }
    this.inputText = '';
    const imgPath = this.pendingImagePath;
    this.clearPendingImage(false);
    await this.sendTurn(text, '', img !== null ? imgPath : '', text, img);
  }

  private async sendTurn(text: string, wavPath: string, imgPath: string,
                         displayText: string, img: PickedImage | null = null): Promise<void> {
    if (!this.engine) {
      return;
    }
    if (!this.isModelReady) {
      promptAction.showToast({ message: this.str('toast_model_not_ready'), duration: 1500 });
      return;
    }
    // A new turn supersedes any TTS playback still draining.
    this.stopAudioPlayback();

    const userId = this.messageIdCounter++;
    // 带图消息把 PixelMap 与尺寸信息一并上屏（像素图所有权转交给消息）。
    this.messageList.push(img !== null
      ? ChatMessage.user(userId, displayText, img.pixelMap, imageInfoString(img))
      : ChatMessage.user(userId, displayText));

    const aiId = this.messageIdCounter++;
    const aiMsg = ChatMessage.ai(aiId, '', true);
    this.messageList.push(aiMsg);
    const aiIdx = this.messageList.totalCount() - 1;
    this.scrollToEnd();

    try {
      const stream = this.engine.sendUserTurn(text, wavPath, imgPath);
      this.currentStream = stream;
      let acc = '';
      while (true) {
        const chunk = await stream.nextText();
        if (chunk.done) break;
        acc += chunk.value;
        aiMsg.text = acc;
        this.messageList.notifyChange(aiIdx);
        this.scrollToEnd();
      }
      aiMsg.isGenerating = false;
      this.messageList.notifyChange(aiIdx);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'sendUserTurn failed: %{public}s', `${e}`);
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
    }
    if (this.engine) {
      this.engine.interrupt();
    }
    this.stopAudioPlayback();
  }

  // ------------------------------------------------------------------
  // Microphone (tap to start recording, tap again to stop and send)
  // ------------------------------------------------------------------

  private async onClickMic(): Promise<void> {
    if (this.recording) {
      const err = await this.recorder.stop();
      this.recording = false;
      if (err !== RecorderError.NONE) {
        promptAction.showToast({ message: this.str('toast_record_failed'), duration: 2000 });
        return;
      }
      const durationSec = this.recorder.getDurationSec();
      const label = this.str('omni_voice_message').replace('%s', durationSec.toFixed(1));
      await this.sendTurn('', this.recorder.getFilePath(), '', label);
      return;
    }

    if (!this.isModelReady) {
      promptAction.showToast({ message: this.str('toast_model_not_ready'), duration: 1500 });
      return;
    }

    // Runtime microphone permission — request once before first recording.
    // Same abilityAccessCtrl flow as TtsPage.
    const atManager = abilityAccessCtrl.createAtManager();
    try {
      const ctx = getContext(this) as common.UIAbilityContext;
      let grantStatus = atManager.checkAccessTokenSync(
        ctx.applicationInfo.accessTokenId, 'ohos.permission.MICROPHONE');
      if (grantStatus !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
        const result = await atManager.requestPermissionsFromUser(ctx, ['ohos.permission.MICROPHONE']);
        grantStatus = result.authResults[0];
      }
      if (grantStatus !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
        promptAction.showToast({ message: this.str('toast_mic_permission_denied'), duration: 2000 });
        return;
      }
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'Microphone permission check failed: %{public}s', `${e}`);
    }

    const outPath = `${getContext(this).cacheDir}/omni_input_${Date.now()}.wav`;
    const err = await this.recorder.start(outPath);
    if (err === RecorderError.NONE) {
      this.recording = true;
    } else {
      promptAction.showToast({ message: this.str('toast_record_failed'), duration: 2000 });
    }
  }

  // ------------------------------------------------------------------
  // 图片附件（点按选图，长按轮播内置调试图）
  // ------------------------------------------------------------------

  // 生成/Prefill 进行中禁止选图（native 侧一次只处理一个 turn）。
  private isBusy(): boolean {
    return this.stateName === 'Prefilling' || this.stateName === 'Generating';
  }

  // 清除待发送附件。release=true 时（用户主动取消）释放 PixelMap 并删除
  // 临时文件；发送成功后传 false——此时 PixelMap 所有权已转交给上屏消息。
  private clearPendingImage(release: boolean): void {
    if (release && this.pendingImage !== null) {
      const img = this.pendingImage;
      img.pixelMap.release().catch((e: object) => {
        hilog.warn(DOMAIN, TAG, 'pendingImage release failed: %{public}s', `${e}`);
      });
      if (this.pendingImagePath.length > 0) {
        try {
          fs.unlinkSync(this.pendingImagePath);
        } catch (e) {
          hilog.warn(DOMAIN, TAG, 'pendingImage unlink failed: %{public}s', `${e}`);
        }
      }
    }
    this.pendingImage = null;
    this.pendingImagePath = '';
  }

  // 把解码后的图片写入 cacheDir 并设为待发送附件。
  private stagePendingImage(img: PickedImage): void {
    try {
      const outPath = `${getContext(this).cacheDir}/omni_img_${Date.now()}.png`;
      const file = fs.openSync(outPath, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
      fs.writeSync(file.fd, img.pngBytes);
      fs.closeSync(file);
      this.clearPendingImage(true);  // 替换旧附件（若有）
      this.pendingImage = img;
      this.pendingImagePath = outPath;
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'stagePendingImage failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_image_decode_failed').replace('%s', `${e}`), duration: 3000 });
    }
  }

  private async onClickImage(): Promise<void> {
    if (!this.isModelReady) {
      promptAction.showToast({ message: this.str('toast_model_not_ready'), duration: 1500 });
      return;
    }
    // 生成中或录音中不打断（按钮此时也已禁用），静默忽略。
    if (this.isBusy() || this.recording) {
      return;
    }
    // 视觉开关未打开时模型未加载 VPM，选图没有意义——提示先去打开开关。
    if (!OmniEngine.isVisionPreferred(getContext(this))) {
      promptAction.showToast({ message: this.str('omni_need_vision'), duration: 2500 });
      return;
    }
    let picked: PickedImage | null = null;
    try {
      picked = await pickAndDecodeImage();
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'pickAndDecodeImage failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_image_decode_failed').replace('%s', `${e}`), duration: 3000 });
      return;
    }
    if (picked === null) {
      return;  // 用户取消选择
    }
    this.stagePendingImage(picked);
  }

  // 调试用：长按图片按钮轮播 rawfile 内置测试图（与 Index.ets 同款）。
  // 读出的字节先落盘成临时文件，再复用 decodeImageFromUri 解码出
  // PixelMap，这样缩略图与上屏消息的处理和相册选图完全一致。
  private debugChoiceCursor: number = 0;
  private onLongPressImageDebug(): void {
    if (!this.isModelReady || this.isBusy() || this.recording) {
      promptAction.showToast({ message: this.str('toast_model_not_ready'), duration: 1500 });
      return;
    }
    if (!OmniEngine.isVisionPreferred(getContext(this))) {
      promptAction.showToast({ message: this.str('omni_need_vision'), duration: 2500 });
      return;
    }
    const c = DEBUG_IMAGE_CHOICES[this.debugChoiceCursor % DEBUG_IMAGE_CHOICES.length];
    this.debugChoiceCursor = (this.debugChoiceCursor + 1) % DEBUG_IMAGE_CHOICES.length;
    promptAction.showToast({ message: `调试图: ${c.name}`, duration: 1500 });
    this.stageDebugImage(c);
  }

  private async stageDebugImage(c: DebugImageChoice): Promise<void> {
    try {
      const ctx = getContext(this);
      const rawBuf = await ctx.resourceManager.getRawFileContent(c.file);
      const tmpPath = `${ctx.cacheDir}/omni_debug_${c.file}`;
      const file = fs.openSync(tmpPath, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC);
      fs.writeSync(file.fd, rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength));
      fs.closeSync(file);
      const picked = await decodeImageFromUri(tmpPath);
      this.stagePendingImage(picked);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'stageDebugImage failed: %{public}s', `${e}`);
      promptAction.showToast({ message: `调试图加载失败: ${e}`, duration: 3000 });
    }
  }

  // ------------------------------------------------------------------
  // Streaming TTS playback (engine audio sink)
  // ------------------------------------------------------------------

  // Jitter buffer: token2wav emits ~1 s of audio per compute burst, and the
  // bursts arrive slower than real-time playback.  Starting the renderer
  // immediately produces audible gaps between bursts ("stutter"), so we
  // pre-roll until OMNI_TTS_PREROLL_BYTES of PCM are queued before starting.
  private audioQueue: ArrayBuffer[] = [];
  private audioQueuedBytes: number = 0;

  private onAudioChunk(pcm: ArrayBuffer): void {
    if (pcm.byteLength === 0) {
      // End-of-reply marker: flush whatever is still queued, then drain and
      // release the stream renderer.
      if (!this.streamPlaying && this.audioQueuedBytes > 0) {
        this.startStreamWithQueue();
      }
      this.stopAudioPlayback();
      return;
    }
    if (this.streamPlaying) {
      this.player.writeStream(pcm);
      return;
    }
    this.audioQueue.push(pcm);
    this.audioQueuedBytes += pcm.byteLength;
    if (this.audioQueuedBytes >= OMNI_TTS_PREROLL_BYTES) {
      this.startStreamWithQueue();
    }
  }

  private startStreamWithQueue(): void {
    const queued = this.audioQueue;
    this.audioQueue = [];
    this.audioQueuedBytes = 0;
    this.streamPlaying = true;
    this.audioStart = this.player.startStream(OMNI_TTS_SAMPLE_RATE)
      .then(() => {
        for (const chunk of queued) {
          this.player.writeStream(chunk);
        }
      })
      .catch((e: object) => {
        hilog.error(DOMAIN, TAG, 'startStream failed: %{public}s', `${e}`);
      });
  }

  private stopAudioPlayback(): void {
    this.streamPlaying = false;
    this.audioQueue = [];
    this.audioQueuedBytes = 0;
    const pending = this.audioStart;
    this.audioStart = null;
    const doStop = (): void => {
      this.player.stopStream().catch((e: object) => {
        hilog.warn(DOMAIN, TAG, 'stopStream failed: %{public}s', `${e}`);
      });
    };
    if (pending) {
      // Renderer still coming up — stop only after start settled so it
      // cannot leak a running renderer.
      pending.then(doStop);
    } else {
      doStop();
    }
  }

  // ------------------------------------------------------------------
  // New chat
  // ------------------------------------------------------------------

  private onClickNewChat(): void {
    AlertDialog.show({
      title: this.str('omni_new_chat'),
      message: this.str('omni_new_chat_confirm'),
      autoCancel: true,
      primaryButton: {
        value: this.str('btn_cancel'),
        action: () => undefined,
      },
      secondaryButton: {
        value: this.str('btn_confirm'),
        fontColor: $r('app.color.primary'),
        action: () => this.doNewChat(),
      },
    });
  }

  private async doNewChat(): Promise<void> {
    if (!this.engine) {
      return;
    }
    if (this.currentStream) {
      this.currentStream.cancel();
    }
    this.engine.interrupt();
    this.stopAudioPlayback();
    this.clearPendingImage(true);
    try {
      await this.engine.newChat();
      this.messageList.clear();
      this.messageList.push(ChatMessage.welcome());
      this.messageIdCounter = 1;
      promptAction.showToast({ message: this.str('omni_new_chat_toast'), duration: 1500 });
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'newChat failed: %{public}s', `${e}`);
      promptAction.showToast({ message: this.str('toast_clear_chat_failed').replace('%s', `${e}`), duration: 3000 });
    }
  }

  private onClickModelManager(): void {
    router.pushUrl({ url: 'pages/ModelManager' }).catch((e: object) => {
      hilog.error(DOMAIN, TAG, 'pushUrl failed: %{public}s', `${e}`);
    });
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
      this.LoadOptions();
      this.ChatList();
      this.InputBar();
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.surface'));
  }

  // Staged-loading toggles. Visible whenever no inference is running
  // (including LoadingModel, so a stalled load never traps the user:
  // flip a toggle, restart the app, load again). Flipping a toggle while
  // a model is loaded triggers an automatic unload + reload.
  @Builder LoadOptions() {
    if (this.stateName !== 'Prefilling' && this.stateName !== 'Generating') {
      Column() {
        Row() {
          Text(this.str('omni_opt_tts'))
            .fontSize(14).fontColor($r('app.color.on_surface')).layoutWeight(1);
          Toggle({ type: ToggleType.Switch, isOn: this.prefTts })
            .onChange((v: boolean) => {
              this.prefTts = v;
              OmniEngine.setTtsPreferred(getContext(this), v);
              this.reloadIfReady();
            });
        }
        .width('100%').padding({ left: 16, right: 16, top: 6 });

        Row() {
          Text(this.str('omni_opt_vision'))
            .fontSize(14).fontColor($r('app.color.on_surface')).layoutWeight(1);
          Toggle({ type: ToggleType.Switch, isOn: this.prefVision })
            .onChange((v: boolean) => {
              this.prefVision = v;
              OmniEngine.setVisionPreferred(getContext(this), v);
              this.reloadIfReady();
            });
        }
        .width('100%').padding({ left: 16, right: 16, top: 6 });

        Text(this.str('omni_opt_hint'))
          .fontSize(11)
          .fontColor($r('app.color.on_surface_variant'))
          .width('100%')
          .padding({ left: 16, right: 16, top: 4, bottom: 6 });

        // Manual load button: shown whenever the model is not loaded and not
        // currently loading. The omni stack is memory-heavy, so loading is an
        // explicit user action (after choosing the toggles above).
        if (!this.isModelReady) {
          Button(this.str('omni_load_btn'))
            .width('90%')
            .height(44)
            .margin({ top: 4, bottom: 8 })
            .onClick(() => {
              this.loadOmniModel();
            });
        }
      }
      .width('100%')
      .backgroundColor($r('app.color.surface'));
    }
  }

  private reloadIfReady(): void {
    if (!this.isModelReady) {
      return;  // not loaded yet: the next (auto) load picks up the new flags
    }
    (async () => {
      try {
        this.loadProgress = this.str('omni_progress_loading');
        await this.engine!.unload();
        await this.loadOmniModel();
      } catch (e) {
        hilog.error(DOMAIN, TAG, 'reloadIfReady failed: %{public}s', `${e}`);
      }
    })();
  }

  @Builder AppBar() {
    Row() {
      Column() {
        Text($r('app.string.page_title_omni'))
          .fontSize(20)
          .fontWeight(FontWeight.Bold)
          .fontColor($r('app.color.on_surface'));
        Text(this.statusText())
          .fontSize(12)
          .fontColor($r('app.color.on_surface_variant'))
          .margin({ top: 2 });
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
      .padding({ left: 16 });

      Button({ type: ButtonType.Circle, stateEffect: true }) {
        Image($r('app.media.ic_delete'))
          .width(22).height(22)
          .fillColor($r('app.color.on_surface_variant'));
      }
      .width(40).height(40).margin({ right: 4 })
      .backgroundColor(Color.Transparent)
      .enabled(this.isModelReady)
      .onClick(() => this.onClickNewChat());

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
              isOmni: true,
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

  // 底部输入区：有附件时输入栏上方先显示待发送图片缩略图（右上角小叉
  // 可取消），下方为 [ TextArea (flex 1) | 图片 | 语音 | 发送 ]。
  // 图片按钮点按打开系统相册，长按轮播内置调试图；语音按钮切换录音，
  // 录音中变红，再次点按停止并把 WAV 作为用户 turn 发送。
  @Builder InputBar() {
    Column() {
      if (this.pendingImage !== null) {
        Stack({ alignContent: Alignment.TopEnd }) {
          Image(this.pendingImage!.pixelMap)
            .height(80)
            .borderRadius(8)
            .objectFit(ImageFit.Contain);
          // 取消附件的小删除按钮
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            Image($r('app.media.ic_delete'))
              .width(12).height(12)
              .fillColor(Color.White);
          }
          .width(20).height(20)
          .backgroundColor('#99000000')
          .onClick(() => this.clearPendingImage(true));
        }
        .margin({ bottom: 8 })
        .alignSelf(ItemAlign.Start);
      }

      Row({ space: 4 }) {
        TextArea({ placeholder: $r('app.string.input_hint'), text: this.inputText })
          .layoutWeight(1)
          .height(48)
          .padding({ left: 16, right: 12 })
          .backgroundColor(Color.Transparent)
          .borderRadius(24)
          .enabled(this.isModelReady && !this.recording)
          .onChange((v: string) => { this.inputText = v; });

        // 图片按钮：点按 → 系统相册选图；长按 → 轮播内置调试图。
        Button({ type: ButtonType.Circle, stateEffect: true }) {
          Image($r('app.media.ic_image'))
            .width(22).height(22)
            .fillColor($r('app.color.on_surface_variant'));
        }
        .width(40).height(40)
        .backgroundColor(Color.Transparent)
        .enabled(this.isModelReady && !this.recording && !this.isBusy())
        .onClick(() => this.onClickImage())
        .gesture(
          LongPressGesture({ repeat: false, duration: 500 })
            .onAction(() => this.onLongPressImageDebug()),
        );

        Button(this.recording ? this.str('omni_recording') : this.str('omni_mic'))
          .height(40)
          .fontSize(13)
          .padding({ left: 12, right: 12 })
          .backgroundColor(this.recording ? '#FF4444' : Color.Transparent)
          .fontColor(this.recording ? Color.White : $r('app.color.on_surface_variant'))
          .enabled(this.isModelReady || this.recording)
          .onClick(() => this.onClickMic());

        Button({ type: ButtonType.Circle, stateEffect: true }) {
          Image($r('app.media.ic_send'))
            .width(22).height(22)
            .fillColor(this.isModelReady && !this.recording &&
                       (this.inputText.trim().length > 0 || this.pendingImage !== null)
                         ? $r('app.color.primary')
                         : $r('app.color.on_surface_variant'));
        }
        .width(40).height(40)
        .backgroundColor(Color.Transparent)
        .enabled(this.isModelReady && !this.recording &&
                 (this.inputText.trim().length > 0 || this.pendingImage !== null))
        .onClick(() => this.onClickSend());
      }
      .width('100%')
      .alignItems(VerticalAlign.Center);
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding({ left: 12, right: 8, top: 8, bottom: 8 })
    .margin({ left: 12, right: 12, top: 6, bottom: 12 })
    .backgroundColor($r('app.color.surface_variant'))
    .borderRadius(28);
  }

  // Translates the engine state into a one-line status under the title.
  private statusText(): string {
    switch (this.stateName) {
      case 'Uninitialized': return this.str('status_uninitialized');
      case 'Initializing':  return this.str('status_initializing');
      case 'Initialized':   return this.str('status_initialized');
      case 'LoadingModel':  return this.loadProgress.length > 0
                                ? this.loadProgress : this.str('status_loading');
      case 'ModelReady':    return this.str('status_ready');
      case 'Prefilling':    return this.str('omni_status_prefilling');
      case 'Generating':    return this.str('status_generating');
      case 'Error':         return `${this.str('status_error')}: ${this.errorText}`;
      default:              return '';
    }
  }
}
