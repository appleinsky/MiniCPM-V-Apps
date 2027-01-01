// Type declarations for `libomni55.so` (MiniCPM-o 5.5 Kirin NPU full-duplex engine).

export const o55GetChipInfo: (o55Dir: string) => string;
export const o55Init: (o55Dir: string) => Promise<string>;
export const o55StartLive: (earlyFlush: boolean) => number;
export const o55StartDemo: () => number;
export const o55StopCall: () => void;
export const o55SetMuted: (muted: boolean) => void;
export const o55SetEarlyFlush: (enable: boolean) => void;
export const o55SetVisionEnabled: (enable: boolean) => void;
export const o55PushCameraFrame: (data: ArrayBuffer | Uint8Array, width: number, height: number, format: number) => void;
export const o55Interrupt: () => void;
export const o55ResetSession: () => void;
export const o55GetTelemetry: () => string;
export const o55Shutdown: () => void;
