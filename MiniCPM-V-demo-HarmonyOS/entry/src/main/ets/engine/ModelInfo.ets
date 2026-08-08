// Mirror of Android ModelInfo.kt (opt-r1): HF + ModelScope are both
// registered for every model and the downloader runs them in a race.
//
// `directGgufUrl` / `directMmprojUrl` remain as an optional escape hatch for
// temporary mirrors during a TestFlight period; for the current release
// lineup they stay null and the V-4.6 release is fetched from openbmb/* on
// HF and OpenBMB/* on ModelScope, just like the iOS opt-r1 demo.
//
// `ggufRemoteName` / `mmprojRemoteName` decouple the on-disk filename from
// the path segment served by HF/MS. For instance MiniCPM-V-4.6 keeps mmproj
// locally as `mmproj-model-merger-f16.gguf` (to avoid colliding with stale
// pre-release files in the per-model directory) but the upstream object is
// `mmproj-model-f16.gguf`.
//
// MiniCPM-o 4.5（全模态）是一种"目录式多文件模型"：同一个 HF/ModelScope
// 仓库下按子目录组织 10 个 gguf（LLM / audio / vision / tts / token2wav），
// 用 `isOmni` + `omniFiles` 描述，下载与完备性检查走 DownloadManager 的
// downloadOmniModelFiles 与本文件底部的 checkOmniFiles，与既有单文件
// 模型完全解耦。

import fs from '@ohos.file.fs';

/** omni 模型文件所属功能分组，用于分阶段下载 / 完备性检查。 */
export type OmniFileGroup = 'llm' | 'audio' | 'vision' | 'tts' | 'token2wav';

/** omni（目录式多文件）模型的单个文件描述。 */
export interface OmniFileSpec {
  remotePath: string;    // 相对仓库根的路径（同时是 URL 路径段）
  localRelPath: string;  // 相对模型目录的落地路径（与 remotePath 相同）
  md5: string | null;    // null = 跳过校验（与 minicpm-v-4 条目一致）
  sizeBytes: number;     // 约值，用于总体进度的字节加权
  group: OmniFileGroup;
}

/** omniModelPaths() 的返回结构：omni 模型各组件的绝对路径。 */
export interface OmniModelPaths {
  baseDir: string;
  llm: string;
  vision: string;
  audio: string;
  tts: string;
  ttsBinDir: string;
  token2wavDir: string;
}

/** checkOmniFiles() 的返回结构：各功能组的文件完备性。 */
export interface OmniFilesStatus {
  hasLlm: boolean;
  hasAudio: boolean;
  hasVision: boolean;
  hasTts: boolean;      // tts/* 与 token2wav-gguf/* 全部齐备才算 true
}

export class ModelInfo {
  readonly id: string;
  readonly displayName: string;
  readonly descriptionResName: string;
  readonly ggufFileName: string;
  readonly mmprojFileName: string;
  readonly acousticFileName: string;
  readonly hfRepo: string | null;
  readonly msRepo: string | null;
  readonly hfBranch: string;
  readonly msBranch: string;
  readonly ggufRemoteName: string | null;
  readonly mmprojRemoteName: string | null;
  readonly acousticRemoteName: string | null;
  readonly directGgufUrl: string | null;
  readonly directMmprojUrl: string | null;
  readonly directAcousticUrl: string | null;
  readonly ggufMd5: string | null;
  readonly mmprojMd5: string | null;
  readonly acousticMd5: string | null;
  // 目录式多文件（全模态）模型标记与文件清单；非 omni 模型恒为 false / []。
  readonly isOmni: boolean;
  readonly omniFiles: OmniFileSpec[];

  get isTextOnly(): boolean {
    return !this.mmprojFileName && !this.acousticFileName;
  }

  /** True for TTS (text-to-speech) models with an acoustic component. */
  get isTts(): boolean {
    return !!this.acousticFileName;
  }

  constructor(
    id: string,
    displayName: string,
    descriptionResName: string,
    ggufFileName: string,
    mmprojFileName: string = '',
    acousticFileName: string = '',
    hfRepo: string | null = null,
    msRepo: string | null = null,
    hfBranch: string = 'main',
    msBranch: string = 'master',
    ggufRemoteName: string | null = null,
    mmprojRemoteName: string | null = null,
    acousticRemoteName: string | null = null,
    directGgufUrl: string | null = null,
    directMmprojUrl: string | null = null,
    directAcousticUrl: string | null = null,
    ggufMd5: string | null = null,
    mmprojMd5: string | null = null,
    acousticMd5: string | null = null,
    isOmni: boolean = false,
    omniFiles: OmniFileSpec[] = []
  ) {
    this.id = id;
    this.displayName = displayName;
    this.descriptionResName = descriptionResName;
    this.ggufFileName = ggufFileName;
    this.mmprojFileName = mmprojFileName;
    this.acousticFileName = acousticFileName;
    this.hfRepo = hfRepo;
    this.msRepo = msRepo;
    this.hfBranch = hfBranch;
    this.msBranch = msBranch;
    this.ggufRemoteName = ggufRemoteName;
    this.mmprojRemoteName = mmprojRemoteName;
    this.acousticRemoteName = acousticRemoteName;
    this.directGgufUrl = directGgufUrl;
    this.directMmprojUrl = directMmprojUrl;
    this.directAcousticUrl = directAcousticUrl;
    this.ggufMd5 = ggufMd5;
    this.mmprojMd5 = mmprojMd5;
    this.acousticMd5 = acousticMd5;
    this.isOmni = isOmni;
    this.omniFiles = omniFiles;
  }

  /** Path segment to request on HF/MS for the gguf, falling back to local name. */
  ggufRemotePath(): string {
    return this.ggufRemoteName ?? this.ggufFileName;
  }

  /** Path segment to request on HF/MS for the mmproj, falling back to local name. */
  mmprojRemotePath(): string {
    return this.mmprojRemoteName ?? this.mmprojFileName;
  }

  /** Path segment to request on HF/MS for the acoustic GGUF, falling back to local name. */
  acousticRemotePath(): string {
    return this.acousticRemoteName ?? this.acousticFileName;
  }

  hasDirectUrls(): boolean {
    if (this.isTts) return !!this.directGgufUrl && !!this.directAcousticUrl;
    if (this.isTextOnly) return !!this.directGgufUrl;
    return !!this.directGgufUrl && !!this.directMmprojUrl;
  }

  hasHfMsSources(): boolean {
    return !!this.hfRepo && !!this.msRepo;
  }

  /**
   * omni 模型的分阶段下载过滤：LLM + audio 为 M1 最小集（必选）；
   * vision 与 tts/token2wav 按需后补。非 omni 模型返回空数组。
   */
  omniRequiredFiles(useTts: boolean, withVision: boolean): OmniFileSpec[] {
    if (!this.isOmni) {
      return [];
    }
    const wanted: string[] = ['llm', 'audio'];
    if (withVision) {
      wanted.push('vision');
    }
    if (useTts) {
      wanted.push('tts');
      wanted.push('token2wav');
    }
    return this.omniFiles.filter((f: OmniFileSpec) => wanted.indexOf(f.group) >= 0);
  }
}

// MiniCPM-o 4.5（全模态）目录式文件清单，仓库：
//   ModelScope  OpenBMB/MiniCPM-o-4_5-gguf   (branch master)
//   HuggingFace openbmb/MiniCPM-o-4_5-gguf   (branch main)
// URL 规则：<base>/resolve/<branch>/<remotePath>。
// MD5 暂缺 → 全部置 null（跳过校验，与 minicpm-v-4 条目一致）；
// sizeBytes 为约值，仅用于下载总体进度的字节加权。
const OMNI_4_5_FILES: OmniFileSpec[] = [
  { remotePath: 'MiniCPM-o-4_5-Q4_K_M.gguf',              localRelPath: 'MiniCPM-o-4_5-Q4_K_M.gguf',              md5: '98914382f688660501fbf7c4773ae6e4', sizeBytes: 5026700000, group: 'llm' },
  { remotePath: 'audio/MiniCPM-o-4_5-audio-F16.gguf',     localRelPath: 'audio/MiniCPM-o-4_5-audio-F16.gguf',     md5: 'ee7c158a2bdfdd0c5af6a6b27565eaed', sizeBytes: 660200000,  group: 'audio' },
  { remotePath: 'vision/MiniCPM-o-4_5-vision-F16.gguf',   localRelPath: 'vision/MiniCPM-o-4_5-vision-F16.gguf',   md5: '671063a81b6e7bfee43f7ef2813d4bfe', sizeBytes: 1095100000, group: 'vision' },
  { remotePath: 'tts/MiniCPM-o-4_5-tts-F16.gguf',         localRelPath: 'tts/MiniCPM-o-4_5-tts-F16.gguf',         md5: '2b12e55a99c2265fdffed752369b52c5', sizeBytes: 1157200000, group: 'tts' },
  { remotePath: 'tts/MiniCPM-o-4_5-projector-F16.gguf',   localRelPath: 'tts/MiniCPM-o-4_5-projector-F16.gguf',   md5: 'c54ae9f4cd2825d09fc4b1b585042517', sizeBytes: 14900000,   group: 'tts' },
  { remotePath: 'token2wav-gguf/encoder.gguf',            localRelPath: 'token2wav-gguf/encoder.gguf',            md5: 'df32123270ea3078a0b239e595044ed0', sizeBytes: 151300000,  group: 'token2wav' },
  { remotePath: 'token2wav-gguf/flow_matching.gguf',      localRelPath: 'token2wav-gguf/flow_matching.gguf',      md5: 'c45d3f55980c78613e0349ab4ad47b6d', sizeBytes: 458300000,  group: 'token2wav' },
  { remotePath: 'token2wav-gguf/flow_extra.gguf',         localRelPath: 'token2wav-gguf/flow_extra.gguf',         md5: '6386b2fa51e27016a1ae60548f5c3821', sizeBytes: 13700000,   group: 'token2wav' },
  { remotePath: 'token2wav-gguf/hifigan2.gguf',           localRelPath: 'token2wav-gguf/hifigan2.gguf',           md5: 'ff5dc68220ffe80bc4873a8fb2b10f2f', sizeBytes: 83200000,   group: 'token2wav' },
  { remotePath: 'token2wav-gguf/prompt_cache.gguf',       localRelPath: 'token2wav-gguf/prompt_cache.gguf',       md5: 'b5d3db67ad9c4552649538261ca79100', sizeBytes: 211600000,  group: 'token2wav' },
];

export const AVAILABLE_MODELS: ModelInfo[] = [
  new ModelInfo(
    'minicpm-v-4',
    'MiniCPM-V-4 (Q4_K_M)',
    'model_desc_v4',
    'ggml-model-Q4_K_M.gguf',
    'mmproj-model-f16.gguf',
    '',
    'openbmb/MiniCPM-V-4-gguf',
    'OpenBMB/MiniCPM-V-4-gguf'
  ),
  new ModelInfo(
    'minicpm-v-4_6-instruct',
    'MiniCPM-V-4.6 (Q4_K_M)',
    'model_desc_v46',
    'MiniCPM-V-4_6-Q4_K_M.gguf',
    'mmproj-model-f16.gguf',
    '',
    'openbmb/MiniCPM-V-4.6-gguf',
    'OpenBMB/MiniCPM-V-4.6-gguf',
    'main',
    'master',
    null,
    null,
    null,
    null,
    null,
    null,
    'fd778481dd56b6036dd8f9cf7c1519cf',
    '54aea6e04d752f47309a48f12795a1a3'
  ),
  new ModelInfo(
    'minicpm5-0.9b',
    'MiniCPM5-1B (Q4_K_M)',
    'model_desc_minicpm5',
    'MiniCPM5-1B-Q4_K_M.gguf',
    '',
    '',
    'openbmb/MiniCPM5-1B-GGUF',
    'OpenBMB/MiniCPM5-1B-GGUF',
    'main',
    'master',
    null,
    null,
    null,
    null,
    null,
    null
  ),
  new ModelInfo(
    'voxcpm2',
    'VoxCPM2',
    'model_desc_voxcpm2',
    'VoxCPM2-BaseLM-Q4_K_M.gguf',
    '',                                                          // no mmproj
    'VoxCPM2-Acoustic-F16.gguf',                                 // acousticFileName
    null,                                                        // hfRepo (pending GGUF release)
    null,                                                        // msRepo (pending GGUF release)
    'main',
    'master',
    null,                                                        // ggufRemoteName
    null,                                                        // mmprojRemoteName
    null,                                                        // acousticRemoteName
    'https://data-transfer-huawei.obs.cn-north-4.myhuaweicloud.com/VoxCPM2-BaseLM-Q4_K_M.gguf',
    null,                                                        // directMmprojUrl
    'https://data-transfer-huawei.obs.cn-north-4.myhuaweicloud.com/VoxCPM2-Acoustic-F16.gguf',
    'd8cd571526464d225187d326caa289be',
    null,                                                        // mmprojMd5
    '0f16229cfffe935102d21433f6969f8b'
  ),
  new ModelInfo(
    'minicpm-o-4_5',
    'MiniCPM-o 4.5（全模态）',
    'model_desc_omni45',
    'MiniCPM-o-4_5-Q4_K_M.gguf',                                 // ggufFileName（LLM 主文件，供列表展示/兼容）
    '',                                                          // mmprojFileName（omni 走 vision/ 子目录）
    '',                                                          // acousticFileName（omni 走 tts/ 子目录）
    'openbmb/MiniCPM-o-4_5-gguf',                                // hfRepo
    'OpenBMB/MiniCPM-o-4_5-gguf',                                // msRepo
    'main',                                                      // hfBranch
    'master',                                                    // msBranch
    null,                                                        // ggufRemoteName
    null,                                                        // mmprojRemoteName
    null,                                                        // acousticRemoteName
    null,                                                        // directGgufUrl
    null,                                                        // directMmprojUrl
    null,                                                        // directAcousticUrl
    null,                                                        // ggufMd5（omni 逐文件 md5 见 omniFiles）
    null,                                                        // mmprojMd5
    null,                                                        // acousticMd5
    true,                                                        // isOmni
    OMNI_4_5_FILES
  ),
];

export const DEFAULT_MODEL: ModelInfo = AVAILABLE_MODELS[0];

// Maps any historical filename (left) to the current canonical name (right)
// for files that may already exist in a user's per-model subdirectory.
// Each entry is consulted on app start; if a left-hand file is found it is
// renamed to the right-hand one. MD5 checks then either accept it or trigger
// a re-download. Keep in sync with ModelInfo.kt LEGACY_FILE_RENAMES.
export interface LegacyRename {
  oldName: string;
  newName: string;
}

export const LEGACY_FILE_RENAMES: Record<string, LegacyRename[]> = {
  'minicpm-v-4_6-instruct': [
    { oldName: 'MiniCPM-V4.6-instruct-Q4_K_M.gguf', newName: 'MiniCPM-V-4_6-Q4_K_M.gguf' },
    { oldName: 'minicpmv46-llm-Q4_K_M.gguf',         newName: 'MiniCPM-V-4_6-Q4_K_M.gguf' },
  ],
  'minicpm5-0.9b': [
    // Pre-release name (`0.9B`) → post-release HF/MS name (`1B`).
    // If the bytes match the HF/MS variant the downstream LFS hash check
    // accepts the file; otherwise the file is quietly re-downloaded.
    { oldName: 'MiniCPM5-0.9B-Q4_K_M.gguf', newName: 'MiniCPM5-1B-Q4_K_M.gguf' },
  ],
};

// Files that may exist on disk from earlier demo builds but whose bytes are
// NOT compatible with the current master-mtmd loader (different projector
// type / a sealed pre-release revision / OBS-converted "merger" variant).
// Renaming them would silently feed bad bytes into native and break with a
// load-time error 2; we therefore delete them outright on app start so
// modelsExist() reports "missing" and the user is funnelled into the new
// HF + ModelScope race download. Mirrors Android's STALE_MMPROJ_NAMES.
export const STALE_MMPROJ_NAMES: Record<string, string[]> = {
  'minicpm-v-4_6-instruct': [
    // v1.0-v1.1 pre-release: clip.projector_type bound to the demo's
    // private clip.cpp, not loadable by master mtmd.
    'mmproj-v46-model-f16.gguf',
    // v1.3 demo: bytes converted on the Support-iOS-Demo branch (projector
    // type `merger`). Master mtmd accepts upstream OpenBMB's
    // `minicpmv4_6` projector natively, but does NOT recognise the
    // demo-private `merger` variant; the file would also fail the new
    // MD5 verification anyway.
    'mmproj-model-merger-f16.gguf',
    // Intentionally NOT listing 'mmproj-model-f16.gguf' here: that IS the
    // canonical name from v1.4 / v2.0 onwards. If a user has a stale copy
    // of an earlier OBS revision sitting under that name, the MD5 check
    // inside downloadFile will delete it and re-download cleanly.
  ],
};

export function findModelById(id: string): ModelInfo {
  for (const m of AVAILABLE_MODELS) {
    if (m.id === id) {
      return m;
    }
  }
  return DEFAULT_MODEL;
}

/**
 * omni 模型（MiniCPM-o 4.5）各组件的绝对路径组装。
 * baseDir = filesDir/models/<modelId>，其余路径按固定子目录布局拼接，
 * 供引擎加载（OmniEngine）与下载器共用。
 */
export function omniModelPaths(filesDir: string, modelId: string): OmniModelPaths {
  const baseDir = `${filesDir}/models/${modelId}`;
  return {
    baseDir: baseDir,
    llm: `${baseDir}/MiniCPM-o-4_5-Q4_K_M.gguf`,
    vision: `${baseDir}/vision/MiniCPM-o-4_5-vision-F16.gguf`,
    audio: `${baseDir}/audio/MiniCPM-o-4_5-audio-F16.gguf`,
    tts: `${baseDir}/tts/MiniCPM-o-4_5-tts-F16.gguf`,
    ttsBinDir: `${baseDir}/tts`,
    token2wavDir: `${baseDir}/token2wav-gguf`,
  };
}

/**
 * omni 文件完备性检查，供 LlamaEngine（modelsExist）与 OmniEngine 共用。
 * LLM + audio 为运行必需；vision / tts / token2wav 缺失时由调用方降级
 * （useTts=false / 纯文本模式），不视为模型缺失。
 */
export function checkOmniFiles(filesDir: string, modelId: string): OmniFilesStatus {
  const model = findModelById(modelId);
  const baseDir = `${filesDir}/models/${modelId}`;
  const allPresent = (groups: string[]): boolean => {
    for (const f of model.omniFiles) {
      if (groups.indexOf(f.group) >= 0 && !fs.accessSync(`${baseDir}/${f.localRelPath}`)) {
        return false;
      }
    }
    return true;
  };
  return {
    hasLlm: allPresent(['llm']),
    hasAudio: allPresent(['audio']),
    hasVision: allPresent(['vision']),
    hasTts: allPresent(['tts', 'token2wav']),
  };
}
