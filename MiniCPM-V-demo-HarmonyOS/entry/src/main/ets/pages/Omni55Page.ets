// MiniCPM-o 5.5 Full-Duplex Streaming Voice Page (Kirin 9035 / Kirin X90 NPU)
//
// Inspired by:
//   - MobiInfer × MiniCPM-o5.5-35B full-duplex mobile call UI (dual symmetric
//     User/AI real-time waveforms + top call status badge + bottom 4-circle dock)
//   - OpenBMB CPM-o-Desktop full-duplex omni agent harness (live listen/speak/
//     barge-in timeline, streaming transcript, real-time RTF & prefix cache HUD)

import abilityAccessCtrl, { Permissions } from '@ohos.abilityAccessCtrl';
import common from '@ohos.app.ability.common';
import fs from '@ohos.file.fs';
import hilog from '@ohos.hilog';
import promptAction from '@ohos.promptAction';
import router from '@ohos.router';
import window from '@ohos.window';
import omni55Native from 'libomni55.so';

const DOMAIN = 0x3200;
const TAG = 'Omni55Page';

interface O55ChipInfo {
  chip: string;
  isX90: boolean;
  is9035: boolean;
  hasModel: boolean;
  hasOmc: boolean;
  hasW24: boolean;
  hasDemo: boolean;
}

interface O55UiMessage {
  id: number;
  role: string;
  text: string;
  meta: string;
  streaming: boolean;
  interrupted: boolean;
}

interface O55Telemetry {
  state: string;
  phase: string;
  statusMsg: string;
  packProgress: number;
  chip: string;
  gpu: string;
  dualNpu: boolean;
  gpuHift: boolean;
  prefixHit: boolean;
  prefixMs: number;
  micLevel: number;
  aiLevel: number;
  micWave: number[];
  aiWave: number[];
  rtf: number;
  prefillMs: number;
  decodeMs: number;
  ttsMs: number;
  encMs: number;
  rssMb: number;
  turnCount: number;
  elapsedSec: number;
  muted: boolean;
  earlyFlush: boolean;
  seq: number;
  messages: O55UiMessage[];
}

function emptyWave(): number[] {
  const arr: number[] = [];
  for (let i = 0; i < 24; i++) {
    arr.push(0);
  }
  return arr;
}

@Entry
@Component
struct Omni55Page {
  @State engineState: string = 'idle'; // idle | packing | loading | ready | live | demo | error
  @State phase: string = 'idle';       // idle | packing | loading | ready | listening | thinking | speaking | interrupted | error
  @State statusMsg: string = '正在检测麒麟 NPU 与 MiniCPM-o 5.5 权重…';
  @State packProgress: number = 0;
  @State chipName: string = 'Kirin NPU';
  @State gpuName: string = 'Maleoon GPU';
  @State dualNpu: boolean = false;
  @State gpuHift: boolean = false;
  @State prefixHit: boolean = false;
  @State prefixMs: number = 0;
  @State hasDemoAudio: boolean = false;

  @State micLevel: number = 0;
  @State aiLevel: number = 0;
  @State micWave: number[] = emptyWave();
  @State aiWave: number[] = emptyWave();

  @State rtf: number = 0;
  @State prefillMs: number = 0;
  @State decodeMs: number = 0;
  @State ttsMs: number = 0;
  @State encMs: number = 0;
  @State rssMb: number = 0;
  @State turnCount: number = 0;
  @State elapsedSec: number = 0;

  @State muted: boolean = false;
  @State earlyFlush: boolean = false;
  @State messages: O55UiMessage[] = [];
  @State pulsePhase: number = 0;

  private pollTimer: number = -1;
  private lastSeq: number = -1;
  private lastMsgCount: number = 0;
  private listScroller: Scroller = new Scroller();
  private o55Dir: string = '';
  private readonly barIndices: number[] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
  ];

  aboutToAppear(): void {
    const ctx = this.getUIContext().getHostContext() as common.UIAbilityContext;
    this.o55Dir = `${ctx.filesDir}/o55`;
    window.getLastWindow(ctx).then((win: window.Window) => {
      win.setWindowKeepScreenOn(true);
    }).catch(() => {});
    this.startPolling();
    this.prepareAndLoad(ctx);
  }

  aboutToDisappear(): void {
    this.stopPolling();
    try {
      omni55Native.o55StopCall();
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'stopCall on disappear: %{public}s', `${e}`);
    }
  }

  private startPolling(): void {
    if (this.pollTimer !== -1) return;
    this.pollTimer = setInterval(() => {
      this.pollOnce();
    }, 50);
  }

  private stopPolling(): void {
    if (this.pollTimer !== -1) {
      clearInterval(this.pollTimer);
      this.pollTimer = -1;
    }
  }

  private pollOnce(): void {
    this.pulsePhase = (this.pulsePhase + 1) % 40;
    try {
      const raw = omni55Native.o55GetTelemetry();
      if (!raw || raw.length < 2) return;
      const t: O55Telemetry = JSON.parse(raw) as O55Telemetry;
      this.engineState = t.state;
      this.phase = t.phase;
      this.statusMsg = t.statusMsg;
      this.packProgress = t.packProgress;
      this.chipName = t.chip;
      this.gpuName = t.gpu;
      this.dualNpu = t.dualNpu;
      this.gpuHift = t.gpuHift;
      this.prefixHit = t.prefixHit;
      this.prefixMs = t.prefixMs;
      this.micLevel = t.micLevel;
      this.aiLevel = t.aiLevel;
      if (t.micWave && t.micWave.length === 24) {
        this.micWave = t.micWave;
      }
      if (t.aiWave && t.aiWave.length === 24) {
        this.aiWave = t.aiWave;
      }
      this.rtf = t.rtf;
      this.prefillMs = t.prefillMs;
      this.decodeMs = t.decodeMs;
      this.ttsMs = t.ttsMs;
      this.encMs = t.encMs;
      this.rssMb = t.rssMb;
      this.turnCount = t.turnCount;
      this.elapsedSec = t.elapsedSec;
      this.muted = t.muted;
      if (t.seq !== this.lastSeq) {
        this.lastSeq = t.seq;
        this.messages = t.messages ? t.messages : [];
        if (this.messages.length !== this.lastMsgCount || (this.messages.length > 0 && this.messages[this.messages.length - 1].streaming)) {
          this.lastMsgCount = this.messages.length;
          setTimeout(() => {
            if (this.messages.length > 0) {
              this.listScroller.scrollToIndex(this.messages.length - 1);
            }
          }, 16);
        }
      }
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'poll error: %{public}s', `${e}`);
    }
  }

  private extractBundledOmcIfNeeded(ctx: common.UIAbilityContext, isX90: boolean): void {
    try {
      if (!fs.accessSync(this.o55Dir)) {
        fs.mkdirSync(this.o55Dir, true);
      }
      const dst = `${this.o55Dir}/moe-lut24.omc`;
      if (fs.accessSync(dst) && fs.statSync(dst).size > 10000) {
        return;
      }
      const rawName = isX90 ? 'o55/moe-lut24-x90.omc' : 'o55/moe-lut24-9035.omc';
      const bytes: Uint8Array = ctx.resourceManager.getRawFileContentSync(rawName);
      const file = fs.openSync(dst, fs.OpenMode.CREATE | fs.OpenMode.TRUNC | fs.OpenMode.WRITE_ONLY);
      fs.writeSync(file.fd, bytes.buffer);
      fs.closeSync(file);
      hilog.info(DOMAIN, TAG, 'Extracted %{public}s -> %{public}s (%{public}d B)', rawName, dst, bytes.byteLength);
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'extractBundledOmc skipped: %{public}s', `${e}`);
    }
  }

  private async prepareAndLoad(ctx: common.UIAbilityContext): Promise<void> {
    try {
      const infoRaw = omni55Native.o55GetChipInfo(this.o55Dir);
      const info: O55ChipInfo = JSON.parse(infoRaw) as O55ChipInfo;
      this.chipName = info.chip;
      this.hasDemoAudio = info.hasDemo;
      this.extractBundledOmcIfNeeded(ctx, info.isX90);

      const postInfo: O55ChipInfo = JSON.parse(omni55Native.o55GetChipInfo(this.o55Dir)) as O55ChipInfo;
      if (!postInfo.hasModel) {
        this.engineState = 'error';
        this.phase = 'error';
        this.statusMsg = '未检测到 files/o55/thinker.gguf 等 MiniCPM-o 5.5 权重文件';
        return;
      }
      await omni55Native.o55Init(this.o55Dir);
      this.pollOnce();
    } catch (e) {
      this.engineState = 'error';
      this.phase = 'error';
      this.statusMsg = `引擎初始化失败: ${e}`;
      promptAction.showToast({ message: `${e}`, duration: 3500 });
    }
  }

  private async ensureMicPermission(): Promise<boolean> {
    const ctx = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const atManager = abilityAccessCtrl.createAtManager();
    const perm: Permissions = 'ohos.permission.MICROPHONE';
    try {
      let grant = atManager.checkAccessTokenSync(ctx.applicationInfo.accessTokenId, perm);
      if (grant !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
        const res = await atManager.requestPermissionsFromUser(ctx, [perm]);
        grant = res.authResults[0];
      }
      return grant === abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED;
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'mic permission check failed: %{public}s', `${e}`);
      return false;
    }
  }

  private isCallActive(): boolean {
    return this.engineState === 'live' || this.engineState === 'demo';
  }

  private async onToggleCall(): Promise<void> {
    if (this.isCallActive()) {
      omni55Native.o55StopCall();
      promptAction.showToast({ message: '已结束全双工通话', duration: 1500 });
      return;
    }
    if (this.engineState !== 'ready') {
      promptAction.showToast({ message: '请等待模型加载完成', duration: 1500 });
      return;
    }
    const ok = await this.ensureMicPermission();
    if (!ok) {
      promptAction.showToast({ message: '需要麦克风权限才能开启全双工语音通话', duration: 2500 });
      return;
    }
    const rc = omni55Native.o55StartLive(this.earlyFlush);
    if (rc !== 0) {
      promptAction.showToast({ message: `启动通话失败 (rc=${rc})`, duration: 2000 });
    }
  }

  private onToggleMute(): void {
    const next = !this.muted;
    this.muted = next;
    omni55Native.o55SetMuted(next);
    promptAction.showToast({ message: next ? '麦克风已静音' : '麦克风已开启', duration: 1200 });
  }

  private onTapVadOrInterrupt(): void {
    if (this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking')) {
      omni55Native.o55Interrupt();
      promptAction.showToast({ message: '⚡ 已立即打断 AI 回复', duration: 1200 });
      return;
    }
    const next = !this.earlyFlush;
    this.earlyFlush = next;
    omni55Native.o55SetEarlyFlush(next);
    promptAction.showToast({
      message: next ? '⚡ 极速 VAD 抢答已开启 (160ms 尾静音即触发)' : '已切换为标准 1.0s 严格全双工分块',
      duration: 1800
    });
  }

  private onTapDemoOrReset(): void {
    if (this.isCallActive()) {
      omni55Native.o55ResetSession();
      promptAction.showToast({ message: '⚡ RAM 前缀已毫秒级重置', duration: 1500 });
      return;
    }
    if (this.engineState !== 'ready') {
      promptAction.showToast({ message: '请等待模型加载完成', duration: 1500 });
      return;
    }
    if (!this.hasDemoAudio) {
      promptAction.showToast({ message: '未检测到演示音频 duplex.pcm', duration: 2000 });
      return;
    }
    const rc = omni55Native.o55StartDemo();
    if (rc === 0) {
      promptAction.showToast({ message: '▶ 已启动 36s 全双工流式演示回放', duration: 1800 });
    }
  }

  private formatClock(sec: number): string {
    const s = Math.max(0, Math.floor(sec));
    const mm = Math.floor(s / 60);
    const ss = s % 60;
    return `${mm < 10 ? '0' : ''}${mm}:${ss < 10 ? '0' : ''}${ss}`;
  }

  private statusDotColor(): string {
    if (this.phase === 'speaking') return '#22D3EE';
    if (this.phase === 'thinking') return '#F59E0B';
    if (this.phase === 'interrupted') return '#FB7185';
    if (this.phase === 'listening' || this.engineState === 'live' || this.engineState === 'demo') return '#10E89A';
    if (this.engineState === 'ready') return '#34D399';
    if (this.engineState === 'error') return '#EF4444';
    return '#38BDF8';
  }

  private headerBadgeText(): string {
    if (this.engineState === 'live') {
      if (this.phase === 'speaking') return '全双工通话中 · AI 回复';
      if (this.phase === 'thinking') return '全双工通话中 · 思考中';
      if (this.phase === 'interrupted') return '全双工通话中 · 已打断';
      return '全双工语音通话中';
    }
    if (this.engineState === 'demo') return '全双工流式演示中';
    if (this.engineState === 'packing') return `首次打包 LUT24 (${this.packProgress}%)`;
    if (this.engineState === 'loading') return '加载 35B-A3B 引擎中';
    if (this.engineState === 'ready') return 'MiniCPM-o 5.5 · 已就绪';
    if (this.engineState === 'error') return '引擎未就绪';
    return 'MiniCPM-o 5.5';
  }

  // Reactive helper methods read @State directly inside @Builder so ArkUI
  // tracks every 20 Hz update (passing primitives to @Builder freezes them!).
  private hudValue(kind: string): string {
    if (kind === 'RTF') return this.rtf > 0 ? `${this.rtf.toFixed(2)}×` : '—';
    if (kind === 'Prefill') return this.prefillMs > 0 ? `${Math.round(this.prefillMs)}ms` : '—';
    if (kind === 'TTS') return this.ttsMs > 0 ? `${Math.round(this.ttsMs)}ms` : '—';
    if (this.prefixHit && this.prefixMs > 0) return `${Math.round(this.prefixMs)}ms`;
    return (this.engineState === 'ready' || this.isCallActive()) ? '已缓存' : '—';
  }

  private hudSub(kind: string): string {
    if (kind === 'RTF') return this.rtf > 0 && this.rtf < 1.0 ? '实时达标' : '全双工';
    if (kind === 'Prefill') return this.encMs > 0 ? `Enc ${Math.round(this.encMs)}ms` : '35B-A3B';
    if (kind === 'TTS') return this.decodeMs > 0 ? `AR ${Math.round(this.decodeMs)}ms` : 'Mel+HiFT';
    return this.rssMb > 0 ? `${(this.rssMb / 1024).toFixed(1)}G RSS` : this.chipName;
  }

  private hudHighlight(kind: string): boolean {
    if (kind === 'RTF') return this.rtf > 0 && this.rtf < 1.0;
    if (kind === 'TTS') return this.ttsMs > 0 && this.ttsMs < 1000;
    if (kind === 'Prefix') return this.prefixHit;
    return false;
  }

  // Symmetric vertical-bar waveform row matching the MobiInfer × MiniCPM-o5.5-35B poster.
  // Reads all @State properties directly inside builder so every bar animates at 20 FPS!
  @Builder WaveformRow(isUser: boolean) {
    Row({ space: 10 }) {
      // Left glowing role badge
      Row({ space: 6 }) {
        if (isUser) {
          SymbolGlyph(this.muted ? $r('sys.symbol.mic_slash_fill') : $r('sys.symbol.mic_fill'))
            .fontSize(16)
            .fontColor([this.muted ? '#FB7185' : '#10E89A'])
            .width(26)
            .height(26)
            .padding(5)
            .borderRadius(13)
            .backgroundColor(this.isCallActive() && !this.muted ? '#2410E89A' : '#10FFFFFF')
        } else {
          Text('✦')
            .fontSize(16)
            .fontColor('#22D3EE')
            .width(26)
            .height(26)
            .textAlign(TextAlign.Center)
            .borderRadius(13)
            .backgroundColor((this.phase === 'speaking' || this.phase === 'thinking') ? '#2822D3EE' : '#10FFFFFF')
        }
        Text(isUser ? '你' : 'AI')
          .fontSize(15)
          .fontWeight(FontWeight.Bold)
          .fontColor('#F1F5F9')
          .width(26)
      }
      .alignItems(VerticalAlign.Center)

      // Center 24-bar symmetric vertical audio waveform
      Row({ space: 3 }) {
        ForEach(this.barIndices, (idx: number) => {
          Column()
            .width(4)
            .height(this.barHeight(
              isUser ? (this.muted ? 0 : (this.micWave[idx] ?? 0)) : (this.aiWave[idx] ?? 0),
              idx,
              isUser ? (this.muted ? 0 : this.micLevel) : this.aiLevel,
              isUser ? (this.isCallActive() && !this.muted) : (this.phase === 'speaking' || this.phase === 'thinking')
            ))
            .borderRadius(2)
            .backgroundColor(this.barColor(isUser, idx))
            .opacity(this.barOpacity(isUser, idx))
        }, (idx: number) => `${isUser ? 'u' : 'a'}_${idx}`)
      }
      .layoutWeight(1)
      .height(50)
      .justifyContent(FlexAlign.SpaceEvenly)
      .alignItems(VerticalAlign.Center)

      // Right compact live channel tag
      Text(isUser
        ? (this.muted ? '已静音' : (this.micLevel > 0.12 ? '说话中' : (this.isCallActive() ? '监听中' : '待机')))
        : (this.phase === 'speaking' ? '播报中' :
            (this.phase === 'thinking' ? '思考中' :
              (this.phase === 'interrupted' ? '已打断' : (this.isCallActive() ? '就绪' : '待机')))))
        .fontSize(11)
        .fontWeight(FontWeight.Medium)
        .fontColor(isUser
          ? ((this.isCallActive() && !this.muted) ? '#10E89A' : '#64748B')
          : ((this.phase === 'speaking' || this.phase === 'thinking') ? '#22D3EE' : '#64748B'))
        .width(46)
        .textAlign(TextAlign.End)
    }
    .width('100%')
    .padding({ left: 12, right: 12, top: 8, bottom: 8 })
  }

  private barEnergy(isUser: boolean, idx: number): number {
    const val = isUser ? (this.muted ? 0 : (this.micWave[idx] ?? 0)) : (this.aiWave[idx] ?? 0);
    const lvl = isUser ? (this.muted ? 0 : this.micLevel) : this.aiLevel;
    const active = isUser ? (this.isCallActive() && !this.muted) : (this.phase === 'speaking' || this.phase === 'thinking');
    let energy = Math.max(val, lvl * 0.55);
    if (active && energy < 0.08) {
      // Gentle living idle breathing wave while listening/thinking
      const base = isUser ? 0.10 : (this.phase === 'thinking' ? 0.22 : 0.14);
      energy = base * (0.45 + 0.55 * Math.sin(this.pulsePhase * 0.35 + idx * 0.55));
    }
    return energy;
  }

  private barHeight(val: number, idx: number, level: number, active: boolean): number {
    // Symmetric bell envelope across 24 bars (center peaks taller like video waveform)
    const dist = Math.abs(idx - 11.5) / 11.5;
    const env = 1.0 - 0.52 * dist * dist;
    let energy = Math.max(val, level * 0.55);
    if (active && energy < 0.09) {
      const wave = 0.5 + 0.5 * Math.sin((this.pulsePhase * 0.4) + idx * 0.6);
      energy = Math.max(level, 0.14) * (0.45 + 0.55 * wave);
    }
    const h = 5 + energy * env * 41;
    return Math.max(5, Math.min(46, Math.round(h)));
  }

  private barColor(isUser: boolean, idx: number): string {
    const e = this.barEnergy(isUser, idx);
    if (isUser) return e > 0.07 ? '#10E89A' : '#14332C';
    return e > 0.07 ? '#22D3EE' : '#122A3A';
  }

  private barOpacity(isUser: boolean, idx: number): number {
    const e = this.barEnergy(isUser, idx);
    return e > 0.07 ? Math.min(1.0, 0.55 + e * 0.6) : 0.45;
  }

  @Builder TelemetryCell(kind: string, label: string) {
    Column({ space: 2 }) {
      Text(label)
        .fontSize(10)
        .fontColor('#7DD3FC')
        .opacity(0.78)
      Text(this.hudValue(kind))
        .fontSize(15)
        .fontWeight(FontWeight.Bold)
        .fontColor(this.hudHighlight(kind) ? '#10E89A' : '#F8FAFC')
        .maxLines(1)
      Text(this.hudSub(kind))
        .fontSize(9)
        .fontColor('#94A3B8')
        .maxLines(1)
    }
    .layoutWeight(1)
    .alignItems(HorizontalAlign.Center)
  }

  build() {
    Column() {
      // ------------------------------------------------------------------
      // 1. Top Status Bar (Live Pill + Chip + ModelManager / Back)
      // ------------------------------------------------------------------
      Row() {
        Row({ space: 8 }) {
          Circle({ width: 9, height: 9 })
            .fill(this.statusDotColor())
            .opacity(this.isCallActive() ? (0.55 + 0.45 * Math.sin(this.pulsePhase * 0.35)) : 1.0)
          Text(this.headerBadgeText())
            .fontSize(14)
            .fontWeight(FontWeight.Bold)
            .fontColor('#F8FAFC')
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
          if (this.isCallActive()) {
            Text(this.formatClock(this.elapsedSec))
              .fontSize(12)
              .fontColor('#10E89A')
              .fontWeight(FontWeight.Medium)
          }
        }
        .padding({ left: 12, right: 12, top: 7, bottom: 7 })
        .borderRadius(18)
        .backgroundColor('#1A0F2933')
        .border({ width: 1, color: '#2838BDF8' })
        .layoutWeight(1)

        Row({ space: 6 }) {
          Button('模型')
            .fontSize(12)
            .fontColor('#E2E8F0')
            .backgroundColor('#221E293B')
            .border({ width: 1, color: '#334155' })
            .height(32)
            .padding({ left: 10, right: 10 })
            .borderRadius(16)
            .onClick(() => {
              router.pushUrl({ url: 'pages/ModelManager' }).catch(() => {});
            })

          Button('对话')
            .fontSize(12)
            .fontColor('#E2E8F0')
            .backgroundColor('#221E293B')
            .border({ width: 1, color: '#334155' })
            .height(32)
            .padding({ left: 10, right: 10 })
            .borderRadius(16)
            .onClick(() => {
              router.replaceUrl({ url: 'pages/Index' }).catch(() => {});
            })
        }
        .margin({ left: 8 })
      }
      .width('100%')
      .padding({ left: 14, right: 14, top: 12, bottom: 8 })
      .alignItems(VerticalAlign.Center)

      // ------------------------------------------------------------------
      // 2. Real-Time Hetero Telemetry HUD Strip
      // ------------------------------------------------------------------
      Row() {
        this.TelemetryCell('RTF', 'RTF')
        this.TelemetryCell('Prefill', 'Prefill')
        this.TelemetryCell('TTS', 'TTS 合成')
        this.TelemetryCell('Prefix', 'Prefix')
      }
      .width('94%')
      .padding({ top: 9, bottom: 9, left: 6, right: 6 })
      .borderRadius(16)
      .backgroundColor('#AA091720')
      .border({ width: 1, color: '#2422D3EE' })
      .margin({ bottom: 10 })

      // ------------------------------------------------------------------
      // 3. Center Hero: Dual Real-Time Symmetric Audio Waveforms (你 & AI)
      // ------------------------------------------------------------------
      Column({ space: 4 }) {
        this.WaveformRow(true)

        Divider()
          .color('#1A38BDF8')
          .margin({ left: 14, right: 14 })

        this.WaveformRow(false)

        // Architecture & Acceleration Capabilities Row
        Row({ space: 6 }) {
          Text(this.chipName)
            .fontSize(10).fontColor('#10E89A')
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(10).backgroundColor('#1A10E89A')
          Text(this.dualNpu ? 'Dual-NPU' : 'NPU LUT24')
            .fontSize(10).fontColor('#38BDF8')
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(10).backgroundColor('#1A38BDF8')
          Text('HeadQ4 · TalkerQ4')
            .fontSize(10).fontColor('#CBD5E1')
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(10).backgroundColor('#18FFFFFF')
          Text(this.gpuHift ? 'GPU HiFT' : '8C NEON')
            .fontSize(10).fontColor('#A7F3D0')
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(10).backgroundColor('#1810B981')
        }
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .padding({ top: 4, bottom: 8 })
      }
      .width('94%')
      .borderRadius(20)
      .backgroundColor('#C807151E')
      .border({ width: 1, color: '#2E10E89A' })
      .margin({ bottom: 10 })

      // ------------------------------------------------------------------
      // 4. Packing Progress OR Streaming Full-Duplex Transcript Feed
      // ------------------------------------------------------------------
      if (this.engineState === 'packing' || this.engineState === 'loading') {
        Column({ space: 12 }) {
          LoadingProgress()
            .width(44)
            .height(44)
            .color('#22D3EE')
          Text(this.statusMsg)
            .fontSize(14)
            .fontColor('#E2E8F0')
            .textAlign(TextAlign.Center)
            .padding({ left: 20, right: 20 })
          if (this.engineState === 'packing') {
            Progress({ value: this.packProgress, total: 100, type: ProgressType.Linear })
              .width('76%')
              .height(6)
              .color('#10E89A')
              .backgroundColor('#1E293B')
          }
          Text('全双工引擎采用 Wave-7 定制优化：双流异步 NPU · LUT24 · 1周期移位 HeadQ4 · 磁盘前缀热恢复')
            .fontSize(11)
            .fontColor('#64748B')
            .textAlign(TextAlign.Center)
            .padding({ left: 28, right: 28 })
        }
        .layoutWeight(1)
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .alignItems(HorizontalAlign.Center)
      } else {
        Column() {
          // Compact status banner line
          Text(this.statusMsg)
            .fontSize(12)
            .fontColor(this.engineState === 'error' ? '#FCA5A5' : '#94A3B8')
            .width('100%')
            .textAlign(TextAlign.Center)
            .padding({ bottom: 6, left: 16, right: 16 })

          List({ space: 8, scroller: this.listScroller }) {
            ForEach(this.messages, (msg: O55UiMessage) => {
              ListItem() {
                if (msg.role === 'system') {
                  Row() {
                    Text(msg.text)
                      .fontSize(11)
                      .fontColor('#7DD3FC')
                      .textAlign(TextAlign.Center)
                      .padding({ left: 12, right: 12, top: 5, bottom: 5 })
                      .borderRadius(12)
                      .backgroundColor('#1A0EA5E9')
                  }
                  .width('100%')
                  .justifyContent(FlexAlign.Center)
                } else if (msg.role === 'user') {
                  Row() {
                    Column({ space: 3 }) {
                      Text(msg.text)
                        .fontSize(14)
                        .fontColor('#ECFDF5')
                      if (msg.meta.length > 0) {
                        Text(msg.meta)
                          .fontSize(10)
                          .fontColor('#6EE7B7')
                      }
                    }
                    .alignItems(HorizontalAlign.End)
                    .padding({ left: 14, right: 14, top: 9, bottom: 9 })
                    .borderRadius({ topLeft: 16, topRight: 4, bottomLeft: 16, bottomRight: 16 })
                    .backgroundColor('#2810B981')
                    .border({ width: 1, color: '#4410E89A' })
                  }
                  .width('100%')
                  .justifyContent(FlexAlign.End)
                } else {
                  Row() {
                    Column({ space: 4 }) {
                      Row({ space: 6 }) {
                        Text('✦ MiniCPM-o 5.5')
                          .fontSize(11)
                          .fontWeight(FontWeight.Medium)
                          .fontColor('#22D3EE')
                        if (msg.interrupted) {
                          Text('⚡ 已打断')
                            .fontSize(10)
                            .fontColor('#FB7185')
                            .padding({ left: 5, right: 5, top: 1, bottom: 1 })
                            .borderRadius(6)
                            .backgroundColor('#26FB7185')
                        } else if (msg.streaming) {
                          Text('流式生成中')
                            .fontSize(10)
                            .fontColor('#10E89A')
                        }
                      }
                      Text(msg.streaming ? `${msg.text} ▍` : msg.text)
                        .fontSize(15)
                        .lineHeight(22)
                        .fontColor('#F8FAFC')
                      if (msg.meta.length > 0) {
                        Text(msg.meta)
                          .fontSize(10)
                          .fontColor('#7DD3FC')
                          .opacity(0.85)
                      }
                    }
                    .alignItems(HorizontalAlign.Start)
                    .constraintSize({ maxWidth: '88%' })
                    .padding({ left: 14, right: 14, top: 10, bottom: 10 })
                    .borderRadius({ topLeft: 4, topRight: 16, bottomLeft: 16, bottomRight: 16 })
                    .backgroundColor('#CC0B1E2B')
                    .border({ width: 1, color: '#3822D3EE' })
                  }
                  .width('100%')
                  .justifyContent(FlexAlign.Start)
                }
              }
            }, (msg: O55UiMessage) => `${msg.id}_${msg.text.length}_${msg.streaming ? 1 : 0}_${msg.interrupted ? 1 : 0}`)
          }
          .layoutWeight(1)
          .width('100%')
          .padding({ left: 14, right: 14, top: 4, bottom: 4 })
          .clip(true)
          .scrollBar(BarState.Auto)
        }
        .layoutWeight(1)
        .width('100%')
      }

      // ------------------------------------------------------------------
      // 5. Bottom 4-Circle Full-Duplex Call Dock (Video Poster Style)
      // ------------------------------------------------------------------
      Row() {
        // 1) Mic Mute / Unmute
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.muted ? $r('sys.symbol.mic_slash_fill') : $r('sys.symbol.mic_fill'))
              .fontSize(22)
              .fontColor([this.muted ? '#FCA5A5' : '#F8FAFC'])
          }
          .width(54)
          .height(54)
          .backgroundColor(this.muted ? '#40EF4444' : '#261E293B')
          .border({ width: 1, color: this.muted ? '#88EF4444' : '#44334155' })
          .onClick(() => this.onToggleMute())
          Text(this.muted ? '取消静音' : '静音')
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 2) VAD Early-Flush / Instant Barge-In Interrupt
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph($r('sys.symbol.bolt_fill'))
              .fontSize(22)
              .fontColor([
                (this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking'))
                  ? '#FB7185'
                  : (this.earlyFlush ? '#38BDF8' : '#CBD5E1')
              ])
          }
          .width(54)
          .height(54)
          .backgroundColor(
            (this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking'))
              ? '#38FB7185'
              : (this.earlyFlush ? '#2B0EA5E9' : '#261E293B')
          )
          .border({
            width: 1,
            color: (this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking'))
              ? '#88FB7185'
              : (this.earlyFlush ? '#6638BDF8' : '#44334155')
          })
          .onClick(() => this.onTapVadOrInterrupt())
          Text((this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking'))
            ? '打断 AI' : (this.earlyFlush ? '极速 VAD' : '标准 1s'))
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 3) Demo Replay (when idle) / Instant RAM Prefix Reset (when active)
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.isCallActive() ? $r('sys.symbol.arrow_clockwise') : $r('sys.symbol.play_fill'))
              .fontSize(21)
              .fontColor(['#A7F3D0'])
          }
          .width(54)
          .height(54)
          .backgroundColor('#261E293B')
          .border({ width: 1, color: '#4410E89A' })
          .onClick(() => this.onTapDemoOrReset())
          Text(this.isCallActive() ? '重置会话' : '演示回放')
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 4) Start Call (Emerald) / Hang Up (Crimson Red)
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.isCallActive() ? $r('sys.symbol.phone_down_fill') : $r('sys.symbol.phone_fill'))
              .fontSize(24)
              .fontColor(['#FFFFFF'])
          }
          .width(62)
          .height(62)
          .backgroundColor(this.isCallActive() ? '#EF4444' : (this.engineState === 'ready' ? '#10B981' : '#334155'))
          .border({ width: 1, color: this.isCallActive() ? '#FCA5A5' : '#6EE7B7' })
          .onClick(() => { this.onToggleCall(); })
          Text(this.isCallActive() ? (this.engineState === 'demo' ? '结束演示' : '结束通话') : '开始通话')
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)
      }
      .width('100%')
      .justifyContent(FlexAlign.SpaceEvenly)
      .alignItems(VerticalAlign.Center)
      .padding({ top: 12, bottom: 20, left: 8, right: 8 })
      .backgroundColor('#DD050D14')
      .border({ width: { top: 0.5 }, color: '#2422D3EE' })
    }
    .width('100%')
    .height('100%')
    .linearGradient({
      direction: GradientDirection.Bottom,
      colors: [['#040A0F', 0.0], ['#071A24', 0.45], ['#040C14', 1.0]]
    })
  }
}
