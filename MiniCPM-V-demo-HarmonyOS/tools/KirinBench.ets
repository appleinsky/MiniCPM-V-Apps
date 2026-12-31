// Install only in a local benchmark build. Never expose a benchmark via a Want.
import fs from '@ohos.file.fs';
import window from '@ohos.window';
import { common } from '@kit.AbilityKit';
import { LlamaEngine } from '../engine/LlamaEngine';
import { findModelById } from '../engine/ModelInfo';

// Set only for a second, fresh-process run after the model has been staged.
const RECHECK: boolean = false;
const DOCUMENTS_ONLY: boolean = false;

class Trial {
  name: string;
  prompt: string;
  limit: number;
  follow: boolean;

  constructor(name: string, prompt: string, limit: number, follow: boolean = false) {
    this.name = name;
    this.prompt = prompt;
    this.limit = limit;
    this.follow = follow;
  }
}

function documentPrompt(n: number): string {
  let text = '请只根据下列巡检日志回答最后的问题。\n';
  for (let i = 1; i <= n; i++) {
    const code = 260001 + i * 317;
    const note = i === n - 3 ? '温控器故障，必须更换探头。' :
      (i % 2 === 0 ? '电源和网络正常，设备继续运行。' : '完成日常维护，传感器工作正常。');
    text += '第' + i + '站，工单编号' + code + '，' + note + '\n';
  }
  return text + '哪张工单要求更换探头？只输出六位工单编号。';
}

function trials(): Trial[] {
  if (DOCUMENTS_ONLY) {
    return [
      new Trial('doc24', documentPrompt(24), 32),
      new Trial('doc24live', '有故障的是第几站？只回答阿拉伯数字。', 24, true),
      new Trial('doc64', documentPrompt(64), 32),
      new Trial('doc64live', '有故障的是第几站？只回答阿拉伯数字。', 24, true)
    ];
  }
  if (RECHECK) {
    return [
      new Trial('short', '用两句话解释天空为什么是蓝色的。', 96),
      new Trial('live', '那为什么傍晚太阳看起来偏红？请简短回答。', 96, true),
      new Trial('python', '写一个Python函数stable_unique(xs)，给整数列表保序去重。只给代码，附一个包含重复值的assert。', 320),
      new Trial('explain', '用一句话解释上面算法的时间复杂度。', 160, true)
    ];
  }
  return [
    new Trial('short', '用两句话解释天空为什么是蓝色的。', 96),
    new Trial('live', '那为什么傍晚太阳看起来偏红？请简短回答。', 96, true),
    new Trial('copy', '只原样输出下面这六位数字，不要加标点：830516', 24),
    new Trial('update', '数字已改为 294067，只输出新数字。', 24, true),
    new Trial('recall', '修改前的六位数字是什么？只回答数字。', 24, true),
    new Trial('python', '写一个Python函数stable_unique(xs)，给整数列表保序去重。只给代码，附一个包含重复值的assert。', 144),
    new Trial('explain', '用一句话解释上面算法的时间复杂度。', 72, true),
    new Trial('writing', '给第一次坐高铁的老人写一份出行指南，从准备证件到到站换乘，分五点，总共约180个汉字。', 320),
    new Trial('doc24', documentPrompt(24), 32),
    new Trial('doc24live', '有故障的是第几站？只回答阿拉伯数字。', 24, true),
    new Trial('doc64', documentPrompt(64), 32),
    new Trial('doc64live', '有故障的是第几站？只回答阿拉伯数字。', 24, true),
    new Trial('summary', '用两句话概括日志中正常站点和故障站点各自的处理方式。', 112, true),
    new Trial('repeat', '用两句话解释天空为什么是蓝色的。', 96)
  ];
}

@Entry
@Component
struct KirinBench {
  @State status: string = 'Preparing Kirin chat test';
  @State answer: string = '';
  private logPath: string = '';
  private started: boolean = false;

  private log(line: string): void {
    const file = fs.openSync(this.logPath, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.APPEND);
    try {
      fs.writeSync(file.fd, line + '\n');
    } finally {
      fs.closeSync(file);
    }
  }

  aboutToAppear(): void {
    if (this.started) return;
    this.started = true;
    this.run().catch((e: Error) => {
      this.status = 'Error ' + e.message;
      this.log(JSON.stringify({ error: this.status }));
    });
  }

  private async run(): Promise<void> {
    const context = getContext(this) as common.UIAbilityContext;
    this.logPath = context.filesDir + (DOCUMENTS_ONLY ? '/kirin-chat-doc.jsonl' : RECHECK ? '/kirin-chat-recheck.jsonl' : '/kirin-chat-test.jsonl');
    this.log(JSON.stringify({ start: Date.now() }));
    const win = await window.getLastWindow(context);
    await win.setWindowKeepScreenOn(true);
    try {
      const model = findModelById('qwen4-35b-a3b-npu');
      await LlamaEngine.setSelectedModel(context, model.id);
      const engine = LlamaEngine.getInstance(context);
      const path = LlamaEngine.modelPath(context);
      const src = context.filesDir + '/' + model.ggufFileName;
      if (!fs.accessSync(path) && fs.accessSync(src)) {
        this.status = 'Copying local model';
        const dir = LlamaEngine.modelDirFor(context, model);
        if (!fs.accessSync(dir)) fs.mkdirSync(dir, true);
        await fs.copyFile(src, path + '.bench-part');
        if (fs.statSync(path + '.bench-part').size !== fs.statSync(src).size) throw new Error('Incomplete model');
        fs.renameSync(path + '.bench-part', path);
      }
      this.status = 'Loading Qwen4';
      this.log(JSON.stringify({ loading: Date.now() }));
      const start = Date.now();
      await engine.loadModel(path);
      this.log(JSON.stringify({ initMs: Date.now() - start, soc: engine.getNpuStats(true) }));
      engine.setEnableThinking(false);
      await engine.setSharedPrefix(!RECHECK);
      for (let pass = 0; pass < (RECHECK ? 1 : 2); pass++) {
        engine.qwenLes2 = DOCUMENTS_ONLY ? pass === 0 : pass === 1;
        for (const trial of trials()) {
          if (!trial.follow) await engine.clearContext();
          this.status = (engine.qwenLes2 ? 'LES2 ' : 'Top-8 ') + trial.name;
          this.answer = '';
          const t0 = Date.now();
          let first = -1;
          const stream = engine.sendUserPrompt(trial.prompt, trial.limit);
          while (true) {
            const part = await stream.next();
            if (part.done) break;
            if (first < 0 && part.value.trim().length > 0) first = Date.now() - t0;
            this.answer += part.value;
          }
          const ms = Date.now() - t0;
          const metrics = engine.getTelemetry();
          this.log(JSON.stringify({ name: trial.name, les2: engine.qwenLes2, limit: trial.limit,
            first: first, ms: ms, metrics: metrics, answer: this.answer }));
          if (first < 0 || metrics.phase !== 'done') throw new Error('Incomplete ' + trial.name);
        }
      }
      this.status = 'Completed';
      this.log(JSON.stringify({ completed: Date.now() }));
    } finally {
      await win.setWindowKeepScreenOn(false);
    }
  }

  build() {
    Column({ space: 16 }) {
      Text('Qwen4 · DFlash2').fontSize(24)
      Text(this.status).fontSize(20)
      Text(this.answer).fontSize(16)
    }.width('100%').height('100%').padding(28).justifyContent(FlexAlign.Center)
  }
}
