// MiniCPM-o 5.5 Full-Duplex Streaming Voice Page (Kirin 9050 / Kirin 9035 / Kirin X90 NPU)
//
// Inspired by:
//   - MobiInfer × MiniCPM-o5.5-35B full-duplex mobile call UI (dual symmetric
//     User/AI real-time waveforms + top call status badge + bottom 4-circle dock)
//   - OpenBMB CPM-o-Desktop full-duplex omni agent harness (live listen/speak/
//     barge-in timeline, streaming transcript, real-time RTF & prefix cache HUD)

import abilityAccessCtrl, { Permissions } from '@ohos.abilityAccessCtrl';
import common from '@ohos.app.ability.common';
import display from '@ohos.display';
import fs from '@ohos.file.fs';
import hilog from '@ohos.hilog';
import camera from '@ohos.multimedia.camera';
import image from '@ohos.multimedia.image';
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
  is9050?: boolean;
  hasModel: boolean;
  hasOmc: boolean;
  hasW24: boolean;
  hasDemo: boolean;
  hasVision?: boolean;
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
  visionReady?: boolean;
  visionEnabled?: boolean;
  visionMs?: number;
  visionCos?: number;
  visionFrames?: number;
  visionInjected?: number;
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
  @State visionReady: boolean = false;
  @State visionEnabled: boolean = false;
  @State visionMs: number = 0;
  @State visionFrames: number = 0;
  @State visionInjected: number = 0;
  @State cameraActive: boolean = false;
  @State useFrontCamera: boolean = false;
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
  @State snapPixelMap: image.PixelMap | null = null;
  @State camLivePreview: boolean = false;
  @State camIsLandscape: boolean = false;

  private pollTimer: number = -1;
  private lastSeq: number = -1;
  private lastMsgCount: number = 0;
  private listScroller: Scroller = new Scroller();
  private o55Dir: string = '';
  private xCompController: XComponentController = new XComponentController();
  private camSurfaceId: string = '';
  private camSession: camera.Session | null = null;
  private camInput: camera.CameraInput | null = null;
  private camPreviewOut: camera.PreviewOutput | null = null;
  private camAnalysisOut: camera.PreviewOutput | null = null;
  private camReceiver: image.ImageReceiver | null = null;
  private camRotCode: number = 0;
  private camSensorOrient: number = 90;
  private camDisplayCb: ((id: number) => void) | null = null;
  private lastCamPushMs: number = 0;
  private camStarting: boolean = false;
  private imgBusy: boolean = false;
  private camStreamRunning: boolean = false;
  private camBurstBusy: boolean = false;
  private camBurstWantFrame: boolean = false;
  private camBurstTimer: number = -1;
  private camBurstStartMs: number = 0;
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
    this.stopCameraSession();
    try {
      omni55Native.o55SetVisionEnabled(false);
      omni55Native.o55StopCall();
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'stopCall on disappear: %{public}s', `${e}`);
    }
  }

  private startPolling(): void {
    if (this.pollTimer !== -1) return;
    // 8 Hz (125 ms) keeps waveforms & streaming captions silky while cutting RT-10 UI thread
    // and render_service overhead by ~65% so Thinker + Talker keep all Kirin fast cores!
    this.pollTimer = setInterval(() => {
      this.pollOnce();
    }, 125);
  }

  private stopPolling(): void {
    if (this.pollTimer !== -1) {
      clearInterval(this.pollTimer);
      this.pollTimer = -1;
    }
  }

  private pollOnce(): void {
    try {
      const raw = omni55Native.o55GetTelemetry();
      if (!raw || raw.length < 2) return;
      const t: O55Telemetry = JSON.parse(raw) as O55Telemetry;
      const active = (t.state === 'live' || t.state === 'demo');
      if (active) {
        this.pulsePhase = (this.pulsePhase + 1) % 40;
      }
      if (this.engineState !== t.state) this.engineState = t.state;
      const prevPhase = this.phase;
      if (this.phase !== t.phase) {
        this.phase = t.phase;
        // Immediately push a fresh camera frame as soon as AI finishes speaking/thinking!
        if (this.cameraActive &&
            (prevPhase === 'speaking' || prevPhase === 'thinking') &&
            (t.phase === 'listening' || t.phase === 'interrupted')) {
          this.lastCamPushMs = 0;
        }
      }
      if (this.statusMsg !== t.statusMsg) this.statusMsg = t.statusMsg;
      if (this.packProgress !== t.packProgress) this.packProgress = t.packProgress;
      if (this.chipName !== t.chip) this.chipName = t.chip;
      if (this.gpuName !== t.gpu) this.gpuName = t.gpu;
      if (this.dualNpu !== t.dualNpu) this.dualNpu = t.dualNpu;
      if (this.gpuHift !== t.gpuHift) this.gpuHift = t.gpuHift;
      if (t.visionReady !== undefined && this.visionReady !== t.visionReady) this.visionReady = t.visionReady;
      if (t.visionEnabled !== undefined && this.visionEnabled !== t.visionEnabled) this.visionEnabled = t.visionEnabled;
      if (t.visionMs !== undefined && Math.abs(this.visionMs - t.visionMs) >= 1) this.visionMs = t.visionMs;
      if (t.visionFrames !== undefined && this.visionFrames !== t.visionFrames) this.visionFrames = t.visionFrames;
      if (t.visionInjected !== undefined && this.visionInjected !== t.visionInjected) this.visionInjected = t.visionInjected;
      if (this.prefixHit !== t.prefixHit) this.prefixHit = t.prefixHit;
      if (Math.abs(this.prefixMs - t.prefixMs) >= 1) this.prefixMs = t.prefixMs;
      if (active || this.micLevel > 0.005 || t.micLevel > 0.005) {
        this.micLevel = t.micLevel;
        if (t.micWave && t.micWave.length === 24) {
          this.micWave = t.micWave;
        }
      }
      if (active || this.aiLevel > 0.005 || t.aiLevel > 0.005) {
        this.aiLevel = t.aiLevel;
        if (t.aiWave && t.aiWave.length === 24) {
          this.aiWave = t.aiWave;
        }
      }
      if (Math.abs(this.rtf - t.rtf) >= 0.005) this.rtf = t.rtf;
      if (Math.abs(this.prefillMs - t.prefillMs) >= 1) this.prefillMs = t.prefillMs;
      if (Math.abs(this.decodeMs - t.decodeMs) >= 1) this.decodeMs = t.decodeMs;
      if (Math.abs(this.ttsMs - t.ttsMs) >= 1) this.ttsMs = t.ttsMs;
      if (Math.abs(this.encMs - t.encMs) >= 1) this.encMs = t.encMs;
      if (Math.abs(this.rssMb - t.rssMb) >= 16) this.rssMb = t.rssMb;
      if (this.turnCount !== t.turnCount) this.turnCount = t.turnCount;
      const wholeSec = Math.floor(t.elapsedSec);
      if (Math.floor(this.elapsedSec) !== wholeSec) this.elapsedSec = wholeSec;
      if (this.muted !== t.muted) this.muted = t.muted;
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
      this.manageCameraDutyCycle();
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'poll error: %{public}s', `${e}`);
    }
  }

  private extractBundledOmcIfNeeded(ctx: common.UIAbilityContext, isX90: boolean, is9050: boolean): void {
    const pairs: Array<[string, string]> = is9050 ? [
      ['o55/moe-lut24-9050.omc', `${this.o55Dir}/moe-lut24.omc`],
      ['o55/moe-lut24-bank-9050.omc', `${this.o55Dir}/moe-lut24-bank.omc`],
      ['o55/dense-bank-m16-9050.omc', `${this.o55Dir}/dense-bank-m16.omc`],
      ['o55/dense-bank-m48-9050.omc', `${this.o55Dir}/dense-bank-m48.omc`],
      ['o55/hift-conv-9050.omc', `${this.o55Dir}/hift-resblock.omc`],
      ['o55/dit-block4x-9050.omc', `${this.o55Dir}/dit-block4x.omc`],
      ['o55/audio-9050.omc', `${this.o55Dir}/audio.omc`],
      ['o55/whisper-block4x-9050.omc', `${this.o55Dir}/whisper-block4x.omc`],
      ['o55/vision-s8s8-9050.omc', `${this.o55Dir}/vision-s8s8.omc`],
      ['o55/vision-block4x-9050.omc', `${this.o55Dir}/vision-block4x.omc`],
      ['o55/ffn-s8s8-9050.omc', `${this.o55Dir}/ffn-s8s8.omc`],
    ] : [
      [isX90 ? 'o55/moe-lut24-x90.omc' : 'o55/moe-lut24-9035.omc', `${this.o55Dir}/moe-lut24.omc`],
      [isX90 ? 'o55/moe-lut24-bank-x90.omc' : 'o55/moe-lut24-bank-9035.omc', `${this.o55Dir}/moe-lut24-bank.omc`],
      [isX90 ? 'o55/hift-resblock-x90.omc' : 'o55/hift-resblock-9035.omc', `${this.o55Dir}/hift-resblock.omc`],
      [isX90 ? 'o55/dit-mega-x90.omc' : 'o55/dit-mega-9035.omc', `${this.o55Dir}/dit-mega.omc`],
      [isX90 ? 'o55/vision-s8s8-x90.omc' : 'o55/vision-s8s8-9035.omc', `${this.o55Dir}/vision-s8s8.omc`],
      [isX90 ? 'o55/ffn-s8s8-x90.omc' : 'o55/ffn-s8s8-9035.omc', `${this.o55Dir}/ffn-s8s8.omc`],
    ];
    try {
      if (!fs.accessSync(this.o55Dir)) {
        fs.mkdirSync(this.o55Dir, true);
      }
      for (const pair of pairs) {
        const rawName = pair[0];
        const dst = pair[1];
        try {
          const bytes: Uint8Array = ctx.resourceManager.getRawFileContentSync(rawName);
          if (fs.accessSync(dst) && fs.statSync(dst).size === bytes.byteLength) {
            continue;
          }
          const file = fs.openSync(dst, fs.OpenMode.CREATE | fs.OpenMode.TRUNC | fs.OpenMode.WRITE_ONLY);
          fs.writeSync(file.fd, bytes.buffer);
          fs.closeSync(file);
          hilog.info(DOMAIN, TAG, 'Extracted %{public}s -> %{public}s (%{public}d B)', rawName, dst, bytes.byteLength);
        } catch (e) {
          hilog.warn(DOMAIN, TAG, 'extractBundledOmc skipped %{public}s: %{public}s', rawName, `${e}`);
        }
      }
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
      this.extractBundledOmcIfNeeded(ctx, info.isX90, info.is9050 === true);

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

  private async ensureCameraPermission(): Promise<boolean> {
    const ctx = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const atManager = abilityAccessCtrl.createAtManager();
    const perm: Permissions = 'ohos.permission.CAMERA';
    try {
      let grant = atManager.checkAccessTokenSync(ctx.applicationInfo.accessTokenId, perm);
      if (grant !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
        const res = await atManager.requestPermissionsFromUser(ctx, [perm]);
        grant = res.authResults[0];
      }
      return grant === abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED;
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'camera permission check failed: %{public}s', `${e}`);
      return false;
    }
  }

  private async stopCameraSession(): Promise<void> {
    if (this.camBurstTimer !== -1) {
      clearTimeout(this.camBurstTimer);
      this.camBurstTimer = -1;
    }
    if (this.camDisplayCb) {
      try {
        display.off('change', this.camDisplayCb);
      } catch (_) {}
      this.camDisplayCb = null;
    }
    this.camStreamRunning = false;
    this.camLivePreview = false;
    this.camBurstBusy = false;
    this.camBurstWantFrame = false;
    try {
      if (this.camSession) {
        await this.camSession.stop();
        await this.camSession.release();
        this.camSession = null;
      }
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'stop camSession: %{public}s', `${e}`);
      this.camSession = null;
    }
    try {
      if (this.camInput) {
        await this.camInput.close();
        this.camInput = null;
      }
    } catch (e) {
      this.camInput = null;
    }
    try {
      if (this.camPreviewOut) {
        await this.camPreviewOut.release();
        this.camPreviewOut = null;
      }
    } catch (e) {
      this.camPreviewOut = null;
    }
    try {
      if (this.camAnalysisOut) {
        await this.camAnalysisOut.release();
        this.camAnalysisOut = null;
      }
    } catch (e) {
      this.camAnalysisOut = null;
    }
    try {
      if (this.camReceiver) {
        await this.camReceiver.release();
        this.camReceiver = null;
      }
    } catch (e) {
      this.camReceiver = null;
    }
  }

  private pickLightYuvProfile(profiles: Array<camera.Profile>, targetArea: number = 480 * 360): camera.Profile | null {
    const yuv = profiles.filter((p: camera.Profile) =>
      p.format === camera.CameraFormat.CAMERA_FORMAT_YUV_420_SP &&
      p.size.width >= 240 && p.size.height >= 240);
    const pool = yuv.length > 0 ? yuv : profiles;
    if (pool.length === 0) return null;
    let best: camera.Profile = pool[0];
    let bestScore: number = 1e12;
    for (const p of pool) {
      const areaDiff = Math.abs(p.size.width * p.size.height - targetArea);
      const alignPenalty = (p.size.width % 64 === 0) ? 0 : 80000;
      const score = areaDiff + alignPenalty;
      if (score < bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  private applySmoothPreviewFps(out: camera.PreviewOutput | null, wantFps: number): void {
    if (!out) return;
    try {
      const ranges = out.getSupportedFrameRates();
      if (!ranges || ranges.length === 0) return;
      // Pick the range whose max is closest to wantFps (e.g. 15fps for low-power smooth PiP)
      // while avoiding high 30-60fps ISP/CameraDaemon/hilogd overhead!
      let bestMin = ranges[0].min;
      let bestMax = ranges[0].max;
      let bestScore = 1e9;
      for (const r of ranges) {
        const hi = Math.min(r.max, Math.max(r.min, wantFps));
        const lo = Math.min(r.min, hi);
        const smoothPenalty = (hi < 12) ? 500 : 0;
        const score = smoothPenalty + Math.abs(hi - wantFps) * 10 + lo;
        if (score < bestScore) {
          bestScore = score;
          bestMin = lo;
          bestMax = hi;
        }
      }
      out.setFrameRate(bestMin, bestMax);
      hilog.info(DOMAIN, TAG, 'Camera XComponent smooth preview FPS=%{public}d..%{public}d', bestMin, bestMax);
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'setPreviewFps skipped: %{public}s', `${e}`);
    }
  }

  private applyLowPowerFrameRate(out: camera.PreviewOutput | null, targetMaxFps: number): void {
    if (!out) return;
    try {
      const ranges = out.getSupportedFrameRates();
      if (!ranges || ranges.length === 0) return;
      let bestMin = ranges[0].min;
      let bestMax = ranges[0].max;
      let bestScore = 1e9;
      for (const r of ranges) {
        // Prefer lowest max <= targetMaxFps, else lowest min available
        const lo = r.min;
        const hi = Math.min(r.max, Math.max(r.min, targetMaxFps));
        const score = (hi <= targetMaxFps ? 0 : 1000) + hi * 10 + lo;
        if (score < bestScore) {
          bestScore = score;
          bestMin = lo;
          bestMax = hi;
        }
      }
      out.setFrameRate(bestMin, bestMax);
      hilog.info(DOMAIN, TAG, 'Camera PreviewOutput FPS capped to %{public}d..%{public}d', bestMin, bestMax);
    } catch (e) {
      hilog.warn(DOMAIN, TAG, 'setFrameRate skipped: %{public}s', `${e}`);
    }
  }

  private compactNv21IfNeeded(buf: ArrayBuffer, w: number, h: number, rowStride: number): Uint8Array | null {
    if (w < 32 || h < 32 || (w & 1) !== 0 || (h & 1) !== 0) return null;
    const src = new Uint8Array(buf);
    const need = (w * h * 3) >> 1;
    if (src.byteLength < need) return null;
    if (rowStride <= w || buf.byteLength === need) {
      return src;
    }
    const stride = rowStride;
    if (stride * ((h * 3) >> 1) > src.byteLength) {
      return src;
    }
    const dst = new Uint8Array(need);
    // Compact Y plane
    for (let y = 0; y < h; y++) {
      const sOff = y * stride;
      if (sOff + w <= src.byteLength) {
        dst.set(src.subarray(sOff, sOff + w), y * w);
      }
    }
    // Compact interleaved UV plane
    const uvSrcBase = h * stride;
    const uvDstBase = w * h;
    const uvH = h >> 1;
    for (let y = 0; y < uvH; y++) {
      const sOff = uvSrcBase + y * stride;
      if (sOff + w <= src.byteLength) {
        dst.set(src.subarray(sOff, sOff + w), uvDstBase + y * w);
      }
    }
    return dst;
  }

  private updateSnapThumbnail(nv21: Uint8Array, srcW: number, srcH: number, rotCode: number): void {
    try {
      const dstW = 96;
      const dstH = 128;
      const rgba = new Uint8Array(dstW * dstH * 4);
      const uvBase = srcW * srcH;
      for (let dy = 0; dy < dstH; dy++) {
        for (let dx = 0; dx < dstW; dx++) {
          // Map portrait PiP (dx, dy) into rotated sensor coordinates
          let rx = dx / dstW;
          let ry = dy / dstH;
          if (rotCode === 1) {
            const tmp = rx; rx = ry; ry = 1.0 - tmp;
          } else if (rotCode === 2) {
            rx = 1.0 - rx; ry = 1.0 - ry;
          } else if (rotCode === 3) {
            const tmp = rx; rx = 1.0 - ry; ry = tmp;
          }
          const sx = Math.max(0, Math.min(srcW - 1, Math.floor(rx * srcW)));
          const sy = Math.max(0, Math.min(srcH - 1, Math.floor(ry * srcH)));
          const Y = nv21[sy * srcW + sx];
          const uvOff = uvBase + (sy >> 1) * srcW + (sx & ~1);
          const V = nv21[uvOff] - 128;
          const U = nv21[uvOff + 1] - 128;
          let r = Y + ((359 * V) >> 8);
          let g = Y - ((88 * U + 183 * V) >> 8);
          let b = Y + ((454 * U) >> 8);
          if (r < 0) r = 0; else if (r > 255) r = 255;
          if (g < 0) g = 0; else if (g > 255) g = 255;
          if (b < 0) b = 0; else if (b > 255) b = 255;
          const o = (dy * dstW + dx) * 4;
          rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
        }
      }
      const opts: image.InitializationOptions = {
        size: { width: dstW, height: dstH },
        pixelFormat: image.PixelMapFormat.RGBA_8888,
        editable: false
      };
      image.createPixelMap(rgba.buffer, opts).then((pm: image.PixelMap) => {
        const prev = this.snapPixelMap;
        this.snapPixelMap = pm;
        if (prev) {
          prev.release().catch(() => {});
        }
      }).catch(() => {});
    } catch (_) {}
  }

  private finishCameraBurst(): void {
    if (this.camBurstTimer !== -1) {
      clearTimeout(this.camBurstTimer);
      this.camBurstTimer = -1;
    }
    if (this.camDisplayCb) {
      try {
        display.off('change', this.camDisplayCb);
      } catch (_) {}
      this.camDisplayCb = null;
    }
    this.camBurstWantFrame = false;
    const inCall = (this.engineState === 'live' || this.engineState === 'demo');
    if (!inCall) {
      this.camBurstBusy = false;
      return;
    }
    // FULL hardware close (camInput.close()!) releases CameraDaemon (100%->0%),
    // isplogcat (82%->0%), and HarmonyOS SCENE_CAMERA -40% CPU clock clamp!
    this.stopCameraSession().then(() => {
      this.camBurstBusy = false;
    }).catch(() => {
      this.camBurstBusy = false;
    });
  }

  private triggerImmediateBurst(): void {
    // Preview stays continuously smooth on native XComponent; tapping PiP simply triggers an
    // immediate subsampled NPU compute frame extraction on the next ImageReceiver callback!
    this.lastCamPushMs = 0;
  }

  // Keep native XComponent camera preview continuously smooth (24-30fps hardware surface)
  // while ImageReceiver subsamples frames asynchronously for NPU ViT compute.
  private manageCameraDutyCycle(): void {
    if (!this.cameraActive || this.camStarting) {
      return;
    }
    if (!this.camStreamRunning && this.camSurfaceId && this.camSurfaceId.length > 0) {
      this.startCameraSession(this.camSurfaceId, false);
    }
  }

  private async startCameraSession(previewSurfaceId: string, _isBurst: boolean = false): Promise<void> {
    if (this.camStarting || !this.cameraActive) return;
    this.camStarting = true;
    try {
      await this.stopCameraSession();
      const ctx = this.getUIContext().getHostContext() as common.UIAbilityContext;
      const mgr = camera.getCameraManager(ctx);
      const cams = mgr.getSupportedCameras();
      if (!cams || cams.length === 0) {
        promptAction.showToast({ message: '未检测到可用摄像头', duration: 2000 });
        this.cameraActive = false;
        omni55Native.o55SetVisionEnabled(false);
        return;
      }
      const wantPos = this.useFrontCamera
        ? camera.CameraPosition.CAMERA_POSITION_FRONT
        : camera.CameraPosition.CAMERA_POSITION_BACK;
      let dev: camera.CameraDevice = cams[0];
      for (const c of cams) {
        if (c.cameraPosition === wantPos) {
          dev = c;
          break;
        }
      }
      // Use HarmonyOS Camera Kit getPreviewRotation/setPreviewRotation AFTER commitConfig()
      // so BOTH XComponent live preview display AND ImageReceiver ViT reading orientation stay
      // 100% upright on MatePad Edge (Kirin X90 landscape 2-in-1) AND portrait phones (9050/9035)!
      const orient = dev.cameraOrientation;
      this.camSensorOrient = orient;
      let displayDeg = 0;
      try {
        displayDeg = (display.getDefaultDisplaySync().rotation % 4) * 90;
      } catch (_) {}
      const initNetDeg = this.useFrontCamera
        ? (orient + displayDeg) % 360
        : (orient - displayDeg + 360) % 360;
      this.camRotCode = Math.floor(((initNetDeg + 45) % 360) / 90) % 4;
      this.camIsLandscape = (initNetDeg % 180 === 0);

      // Prefer NORMAL_PHOTO over NORMAL_VIDEO so Huawei CameraDaemon does NOT spawn heavy
      // HGCompute.EIS_TNR + DYTONE + video_processing_service (~450 MB DMA-BUF + NPU contention
      // that triggers LowMemoryKill on 12 GB Kirin 9035 phones!).
      const modes = mgr.getSupportedSceneModes(dev);
      const mode = (modes && modes.indexOf(camera.SceneMode.NORMAL_PHOTO) >= 0)
        ? camera.SceneMode.NORMAL_PHOTO
        : camera.SceneMode.NORMAL_VIDEO;
      const cap = mgr.getSupportedOutputCapability(dev, mode);
      const profile = this.pickLightYuvProfile(cap.previewProfiles);
      if (!profile) {
        throw new Error('No preview profile available');
      }

      const camIn = mgr.createCameraInput(dev);
      await camIn.open();
      this.camInput = camIn;

      // Use the SAME validated 480x360 profile for ImageReceiver analysis & XComponent preview
      // (mixed 480x360 + 320x240 profiles caused alternating grey/dark stride frames on Kirin 9050!),
      // while single-flight imgBusy lock + capacity=4 guarantees 0 BufferQueue leaks & <4% UI CPU!
      const recv = image.createImageReceiver(
        { width: profile.size.width, height: profile.size.height },
        image.ImageFormat.JPEG,
        4
      );
      this.camReceiver = recv;
      const recvSurfaceId = await recv.getReceivingSurfaceId();
      this.imgBusy = false;
      // Strict 1-to-1 readNextImage() drain: EVERY imageArrival callback acquires and releases
      // its buffer immediately (preventing HarmonyOS BufferQueue Acquired: 7/8 stalls over long calls!),
      // while imgBusy skips duplicate NV21->RGB extraction during active sampling.
      recv.on('imageArrival', () => {
        const curRecv = this.camReceiver;
        if (!curRecv) return;
        curRecv.readNextImage().then(async (img: image.Image) => {
          let tookSample = false;
          try {
            const nowMs = Date.now();
            const isLive = (this.engineState === 'live');
            const isDemo = (this.engineState === 'demo');
            const aiBusy = (this.phase === 'speaking' || this.phase === 'thinking');
            const minGapMs = isDemo ? 3000 : (isLive ? (this.micLevel > 0.05 ? 500 : 800) : 1500);
            const wantSample = (this.lastCamPushMs === 0) || (nowMs - this.lastCamPushMs >= minGapMs);
            if (this.cameraActive && !aiBusy && !this.imgBusy && wantSample) {
              this.imgBusy = true;
              tookSample = true;
              this.lastCamPushMs = nowMs;
              const comp = await img.getComponent(image.ComponentType.JPEG);
              if (comp && comp.byteBuffer && comp.byteBuffer.byteLength > 0) {
                const w = img.size.width;
                const h = img.size.height;
                const payload = this.compactNv21IfNeeded(comp.byteBuffer, w, h, comp.rowStride);
                if (payload) {
                  // Read live this.camRotCode dynamically so post-commitConfig() & screen-rotation
                  // updates take effect immediately on the very next frame!
                  const fmtWithRot = 2 | ((this.camRotCode & 0x03) << 4);
                  omni55Native.o55PushCameraFrame(payload, w, h, fmtWithRot);
                }
              }
            }
          } catch (err) {
            hilog.warn(DOMAIN, TAG, 'vision frame callback: %{public}s', `${err}`);
          } finally {
            try {
              await img.release();
            } catch (_) {}
            if (tookSample) {
              this.imgBusy = false;
            }
          }
        }).catch(() => {});
      });

      const sess = mgr.createSession(mode);
      this.camSession = sess;
      sess.beginConfig();
      sess.addInput(camIn);

      if (previewSurfaceId && previewSurfaceId.length > 0) {
        const pOut = mgr.createPreviewOutput(profile, previewSurfaceId);
        this.camPreviewOut = pOut;
        if (sess.canAddOutput(pOut)) {
          sess.addOutput(pOut);
        }
      }
      const aOut = mgr.createPreviewOutput(profile, recvSurfaceId);
      this.camAnalysisOut = aOut;
      if (sess.canAddOutput(aOut)) {
        sess.addOutput(aOut);
      }

      await sess.commitConfig();
      // Apply HarmonyOS hardware-calibrated preview & analysis rotation AFTER commitConfig()!
      this.applyCameraOrientation();
      // Keep preview & ViT rotation locked when user rotates tablet/phone (e.g. MatePad Edge X90)
      this.camDisplayCb = () => {
        this.applyCameraOrientation();
      };
      try {
        display.on('change', this.camDisplayCb);
      } catch (_) {}
      // Smooth 15fps hardware preview on the small PiP XComponent cuts CameraDaemon/ISP/hilogd
      // overhead by ~40% while remaining visually smooth & continuous!
      this.applySmoothPreviewFps(this.camPreviewOut, 15);
      await sess.start();
      this.camStreamRunning = true;
      this.camLivePreview = true;
      this.lastCamPushMs = 0;
      omni55Native.o55SetVisionEnabled(true);
      hilog.info(DOMAIN, TAG, 'Camera vision started %{public}dx%{public}d orient=%{public}d disp=%{public}d rot=%{public}d land=%{public}d',
        profile.size.width, profile.size.height, orient, displayDeg, this.camRotCode * 90, this.camIsLandscape ? 1 : 0);
    } catch (e) {
      hilog.error(DOMAIN, TAG, 'startCameraSession failed: %{public}s', `${e}`);
      promptAction.showToast({ message: `开启摄像头失败: ${e}`, duration: 2500 });
      await this.stopCameraSession();
      this.cameraActive = false;
      omni55Native.o55SetVisionEnabled(false);
    } finally {
      this.camStarting = false;
    }
  }

  private async onToggleVision(): Promise<void> {
    if (!this.visionReady) {
      promptAction.showToast({ message: '未加载视觉权重 vision.s8，当前仅支持语音对话', duration: 2200 });
      return;
    }
    if (this.cameraActive) {
      this.cameraActive = false;
      omni55Native.o55SetVisionEnabled(false);
      await this.stopCameraSession();
      promptAction.showToast({ message: '已关闭实时视觉感知', duration: 1400 });
      return;
    }
    const ok = await this.ensureCameraPermission();
    if (!ok) {
      promptAction.showToast({ message: '需要摄像头权限才能开启实时视觉感知', duration: 2500 });
      return;
    }
    this.cameraActive = true;
    this.lastCamPushMs = 0;
    omni55Native.o55SetVisionEnabled(true);
    if (this.camSurfaceId.length > 0) {
      await this.startCameraSession(this.camSurfaceId);
    }
    promptAction.showToast({ message: '👁 已开启实时 NPU 视觉感知', duration: 1600 });
  }

  private applyCameraOrientation(): void {
    let displayDeg = 0;
    try {
      displayDeg = (display.getDefaultDisplaySync().rotation % 4) * 90;
    } catch (_) {}
    let rotDeg: number = this.useFrontCamera
      ? (this.camSensorOrient + displayDeg) % 360
      : (this.camSensorOrient - displayDeg + 360) % 360;
    try {
      const refOut = this.camPreviewOut ? this.camPreviewOut : this.camAnalysisOut;
      if (refOut) {
        const hwRot: camera.ImageRotation = refOut.getPreviewRotation(displayDeg);
        if (hwRot !== undefined) {
          rotDeg = (hwRot as number) % 360;
          if (this.camPreviewOut) {
            this.camPreviewOut.setPreviewRotation(hwRot, false);
          }
        }
      }
    } catch (rotErr) {
      hilog.warn(DOMAIN, TAG, 'applyCameraOrientation fallback: %{public}s', `${rotErr}`);
    }
    this.camRotCode = Math.floor(((rotDeg + 45) % 360) / 90) % 4;
    this.camIsLandscape = (rotDeg % 180 === 0);
    this.lastCamPushMs = 0;
    hilog.info(DOMAIN, TAG, 'Camera orientation applied disp=%{public}d hwRot=%{public}d rotCode=%{public}d land=%{public}d front=%{public}d',
      displayDeg, rotDeg, this.camRotCode, this.camIsLandscape ? 1 : 0, this.useFrontCamera ? 1 : 0);
  }

  private async onFlipCamera(): Promise<void> {
    this.useFrontCamera = !this.useFrontCamera;
    this.lastCamPushMs = 0;
    if (this.cameraActive) {
      await this.startCameraSession(this.camSurfaceId);
    }
  }

  private isCallActive(): boolean {
    return this.engineState === 'live' || this.engineState === 'demo';
  }

  private async onToggleCall(): Promise<void> {
    if (this.isCallActive()) {
      omni55Native.o55StopCall();
      if (this.cameraActive) {
        this.cameraActive = false;
        omni55Native.o55SetVisionEnabled(false);
        await this.stopCameraSession();
      }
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
    // Keep smooth hardware camera preview running continuously; trigger fresh frame sample on call start
    if (this.cameraActive) {
      this.lastCamPushMs = 0;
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

  private canInterruptAi(): boolean {
    return this.isCallActive() && (this.phase === 'speaking' || this.phase === 'thinking' || this.aiLevel > 0.04);
  }

  private onTapVadOrInterrupt(): void {
    if (this.canInterruptAi()) {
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

  private async onTapDemoOrReset(): Promise<void> {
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
    if (this.cameraActive) {
      this.lastCamPushMs = 0;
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
    if (kind === 'Prefill') {
      if (this.visionEnabled && this.visionMs > 0) {
        return `ViT ${Math.round(this.visionMs)}ms · ${this.visionInjected}帧`;
      }
      return this.encMs > 0 ? `Enc ${Math.round(this.encMs)}ms` : '35B-A3B';
    }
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
    Stack({ alignContent: Alignment.TopEnd }) {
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
          if (this.visionReady) {
            Text(this.visionEnabled && this.visionMs > 0
              ? `ViT ${Math.round(this.visionMs)}ms`
              : (this.visionEnabled ? 'NPU 视觉中' : 'NPU Vision'))
              .fontSize(10)
              .fontColor(this.visionEnabled ? '#E879F9' : '#67E8F9')
              .padding({ left: 7, right: 7, top: 3, bottom: 3 })
              .borderRadius(10)
              .backgroundColor(this.visionEnabled ? '#28D946EF' : '#1806B6D4')
          }
          Text('TalkerQ4')
            .fontSize(10).fontColor('#CBD5E1')
            .padding({ left: 7, right: 7, top: 3, bottom: 3 })
            .borderRadius(10).backgroundColor('#18FFFFFF')
          Text(this.gpuHift ? 'GPU HiFT' : 'NPU HiFT')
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
      // 5. Bottom 5-Circle Full-Duplex Omni Call Dock (Mic + Vision + VAD + Demo + Call)
      // ------------------------------------------------------------------
      Row() {
        // 1) Mic Mute / Unmute
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.muted ? $r('sys.symbol.mic_slash_fill') : $r('sys.symbol.mic_fill'))
              .fontSize(20)
              .fontColor([this.muted ? '#FCA5A5' : '#F8FAFC'])
          }
          .width(50)
          .height(50)
          .backgroundColor(this.muted ? '#40EF4444' : '#261E293B')
          .border({ width: 1, color: this.muted ? '#88EF4444' : '#44334155' })
          .onClick(() => this.onToggleMute())
          Text(this.muted ? '取消静音' : '静音')
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 2) Real-Time NPU Visual Perception Toggle (Camera ON / OFF)
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.cameraActive ? $r('sys.symbol.video_fill') : $r('sys.symbol.camera_fill'))
              .fontSize(20)
              .fontColor([
                this.cameraActive ? '#E879F9' : (this.visionReady ? '#67E8F9' : '#64748B')
              ])
          }
          .width(50)
          .height(50)
          .backgroundColor(this.cameraActive ? '#38C026D3' : '#261E293B')
          .border({ width: 1, color: this.cameraActive ? '#AAEA80FC' : (this.visionReady ? '#4406B6D4' : '#334155') })
          .onClick(() => { this.onToggleVision(); })
          Text(this.cameraActive ? '关闭视觉' : '视觉感知')
            .fontSize(11)
            .fontColor(this.cameraActive ? '#F0ABFC' : '#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 3) VAD Early-Flush / Instant Barge-In Interrupt
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph($r('sys.symbol.bolt_fill'))
              .fontSize(20)
              .fontColor([
                this.canInterruptAi()
                  ? '#FB7185'
                  : (this.earlyFlush ? '#38BDF8' : '#CBD5E1')
              ])
          }
          .width(50)
          .height(50)
          .backgroundColor(
            this.canInterruptAi()
              ? '#38FB7185'
              : (this.earlyFlush ? '#2B0EA5E9' : '#261E293B')
          )
          .border({
            width: 1,
            color: this.canInterruptAi()
              ? '#88FB7185'
              : (this.earlyFlush ? '#6638BDF8' : '#44334155')
          })
          .onClick(() => this.onTapVadOrInterrupt())
          Text(this.canInterruptAi()
            ? '打断 AI' : (this.earlyFlush ? '极速 VAD' : '标准 1s'))
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 4) Demo Replay (when idle) / Instant RAM Prefix Reset (when active)
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.isCallActive() ? $r('sys.symbol.arrow_clockwise') : $r('sys.symbol.play_fill'))
              .fontSize(19)
              .fontColor(['#A7F3D0'])
          }
          .width(50)
          .height(50)
          .backgroundColor('#261E293B')
          .border({ width: 1, color: '#4410E89A' })
          .onClick(() => this.onTapDemoOrReset())
          Text(this.isCallActive() ? '重置会话' : '演示回放')
            .fontSize(11)
            .fontColor('#CBD5E1')
        }
        .alignItems(HorizontalAlign.Center)

        // 5) Start Call (Emerald) / Hang Up (Crimson Red)
        Column({ space: 6 }) {
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph(this.isCallActive() ? $r('sys.symbol.phone_down_fill') : $r('sys.symbol.phone_fill'))
              .fontSize(22)
              .fontColor(['#FFFFFF'])
          }
          .width(58)
          .height(58)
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
      .padding({ top: 12, bottom: 20, left: 6, right: 6 })
      .backgroundColor('#DD050D14')
      .border({ width: { top: 0.5 }, color: '#2422D3EE' })
    }
    .width('100%')
    .height('100%')
    .linearGradient({
      direction: GradientDirection.Bottom,
      colors: [['#040A0F', 0.0], ['#071A24', 0.45], ['#040C14', 1.0]]
    })

    // ------------------------------------------------------------------
    // 6. Floating Picture-in-Picture Live Camera Overlay (when Vision ON)
    // ------------------------------------------------------------------
    if (this.cameraActive) {
      Stack({ alignContent: Alignment.Bottom }) {
        XComponent({
          id: 'o55CamPreview',
          type: XComponentType.SURFACE,
          controller: this.xCompController
        })
          .width('100%')
          .height('100%')
          .onLoad(() => {
            this.camSurfaceId = this.xCompController.getXComponentSurfaceId();
            this.startCameraSession(this.camSurfaceId, false);
          })
          .onDestroy(() => {
            this.camSurfaceId = '';
            this.stopCameraSession();
          })
          .onClick(() => { this.triggerImmediateBurst(); })

        // Top-right lens flip button
        Row() {
          Blank()
          Button({ type: ButtonType.Circle, stateEffect: true }) {
            SymbolGlyph($r('sys.symbol.switch_camera_fill'))
              .fontSize(14)
              .fontColor(['#F8FAFC'])
          }
          .width(28)
          .height(28)
          .backgroundColor('#88091720')
          .onClick(() => { this.onFlipCamera(); })
        }
        .width('100%')
        .padding({ top: 6, right: 6 })
        .position({ x: 0, y: 0 })

        // Bottom live NPU Vision telemetry strip
        Row({ space: 4 }) {
          Circle({ width: 6, height: 6 }).fill('#E879F9')
          Text(this.visionMs > 0 ? `ViT ${Math.round(this.visionMs)}ms` : 'NPU 视觉')
            .fontSize(10)
            .fontWeight(FontWeight.Medium)
            .fontColor('#F8FAFC')
        }
        .width('100%')
        .justifyContent(FlexAlign.Center)
        .alignItems(VerticalAlign.Center)
        .padding({ top: 4, bottom: 5 })
        .backgroundColor('#AA050D14')
      }
      .width(this.camIsLandscape ? 156 : 104)
      .height(this.camIsLandscape ? 117 : 138)
      .borderRadius(16)
      .clip(true)
      .border({ width: 1.5, color: '#AAEA80FC' })
      .shadow({ radius: 14, color: '#66C026D3', offsetX: 0, offsetY: 4 })
      .margin({ top: 60, right: 14 })
    }
    }
    .width('100%')
    .height('100%')
  }
}
