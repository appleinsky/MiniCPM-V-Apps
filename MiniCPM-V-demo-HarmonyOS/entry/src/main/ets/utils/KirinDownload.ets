import fs from '@ohos.file.fs';
import fileHash from '@ohos.file.hash';
import http from '@ohos.net.http';
import hilog from '@ohos.hilog';
import { ModelInfo } from '../engine/ModelInfo';

const OBS = 'https://kirin.obs.cn-north-305.tjaicc.com/';
const PART = 8 * 1024 * 1024;
const PARALLEL = 8;
const TAG = 'KirinDownload';
let active = false;
let paused = false;

export function pauseKirin(): void {
  if (active) paused = true;
}

async function readRange(url: string, offset: number, bytes: number): Promise<ArrayBuffer> {
  for (let attempt = 0; attempt < 5; attempt++) {
    const req = http.createHttp();
    try {
      const res = await req.request(url, {
        method: http.RequestMethod.GET,
        header: { 'Range': 'bytes=' + offset + '-' + (offset + bytes - 1), 'Accept-Encoding': 'identity' },
        usingCache: false,
        maxLimit: PART * 2,
        connectTimeout: 20000, readTimeout: 90000,
        expectDataType: http.HttpDataType.ARRAY_BUFFER
      });
      const body = res.result as ArrayBuffer;
      if (res.responseCode !== 206 || !body || body.byteLength !== bytes) {
        throw new Error('HTTP ' + res.responseCode + ', expected ' + bytes + ' bytes');
      }
      return body;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      hilog.warn(0xc0de, TAG, 'Range %{public}d attempt %{public}d: %{public}s', offset, attempt, message);
      if (attempt === 4) throw new Error(message);
      await new Promise<void>((resolve) => { setTimeout(resolve, 1000 * (attempt + 1)); });
    } finally {
      req.destroy();
    }
  }
  throw new Error('OBS download failed');
}

export async function downloadKirin(model: ModelInfo, dir: string, progress: (text: string) => void): Promise<void> {
  if (active) throw new Error('Download in progress');
  active = true;
  paused = false;
  try {
    const url = OBS + (model.isQwen4 ? 'Qwen4-35B-A3B' : 'MiniCPM') + '/kirin-model-gguf/' + model.ggufFileName;
    const expected = model.isQwen4 ? '2195f5146142c9c183968098e33d010a30434adaa40e70147a48af6604b6dd2b' :
      'f1e75262dc38ac61d0ab6ee3e90ed118e682f95f2164617626bc4667243e4fd3';
    const size = model.kirinBytes;
    const dest = dir + '/' + model.ggufFileName;
    const partial = dest + '.part';
    let pos = fs.accessSync(partial) ? fs.statSync(partial).size : 0;
    if (pos > size) throw new Error('Invalid partial file');
    const file = fs.openSync(partial, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.APPEND);
    const initial = pos;
    const start = Date.now();
    hilog.info(0xc0de, TAG, 'GET %{public}s from %{public}s', url, String(pos));
    try {
      while (pos < size) {
        if (paused) return;
        const jobs: Promise<ArrayBuffer>[] = [];
        for (let i = 0; i < PARALLEL; i++) {
          const offset = pos + i * PART;
          if (offset >= size) break;
          jobs.push(readRange(url, offset, Math.min(PART, size - offset)));
        }
        const chunks = await Promise.all(jobs);
        for (const chunk of chunks) {
          const written = await fs.write(file.fd, chunk);
          if (written !== chunk.byteLength) throw new Error('Incomplete disk write');
          pos += written;
        }
        const mbps = ((pos - initial) * 1000 / (Date.now() - start + 1) / 1048576).toFixed(1);
        const status = Math.floor(pos * 100 / size) + '% · ' + (pos / 1073741824).toFixed(2) +
          '/' + (size / 1073741824).toFixed(2) + ' GiB · ' + mbps + ' MiB/s';
        progress(status);
        hilog.info(0xc0de, TAG, '%{public}s', status);
      }
      await fs.fsync(file.fd);
    } finally {
      fs.closeSync(file);
    }
    progress('100% · SHA-256 …');
    const sha = (await fileHash.hash(partial, 'sha256')).toLowerCase();
    if (sha !== expected || fs.statSync(partial).size !== size) {
      fs.renameSync(partial, partial + '.bad-' + Date.now());
      throw new Error('SHA-256 mismatch: ' + sha);
    }
    fs.renameSync(partial, dest);
    hilog.info(0xc0de, TAG, 'Verified %{public}s %{public}s SHA256=%{public}s', model.id, String(size), sha);
  } finally {
    active = false;
  }
}
