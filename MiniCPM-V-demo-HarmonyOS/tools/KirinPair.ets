// Install only in a local benchmark build. Never expose a benchmark via a Want.
import fs from '@ohos.file.fs';
import bgTask from '@ohos.resourceschedule.backgroundTaskManager';
import window from '@ohos.window';
import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { LlamaEngine } from '../engine/LlamaEngine';
import { findModelById } from '../engine/ModelInfo';

const FIRST_LES: boolean = false;
// Separate LES2 stress log. Keep the standard fixed suite unchanged.
// Explicit local test only. A single bounded OS request covers the
// current generation. Do not renew it or change scheduling policy.
const NAP_PROBE: boolean = false;
// Use turn5 for a targeted screen-off transition after four live exchanges.
const NAP_TURN: string = 'turn2';
const REPEAT_LES: boolean = false;
const ARITHMETIC: boolean = false;
// Run the full order twice on one engine, with no unload or idle break.
const SUSTAINED: boolean = false;
const AUDIT: boolean = true;
const TRANSFER: boolean = true;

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

// Held-out rows are excluded from the fixed 32-turn performance suite.
function auditPrompt(): string {
  let text = '下面是设备巡检记录。请按原文查找，不要计算编号。\n';
  for (let i = 1; i <= 48; i++) {
    const id = 100000 + ((i * 73817 + 52719) % 870000);
    const note = i === 17 ? '管道漏水，已关闭阀门。' : i % 3 === 0 ?
      '常规清洁，运行正常。' : '压力正常，无需维护。';
    text += '第' + i + '站，编号' + id + '，' + note + '\n';
  }
  return text + '关闭阀门的站点对应哪条记录？只输出6位编号。';
}

function transferPrompt(): string {
  let text = '阅读各个仓库的收货单，按记录原样回答。\n';
  for (let i = 1; i <= 36; i++) {
    const id = 100000 + ((i * 15197 + 53073) % 840000);
    const note = i === 9 ? '外箱损坏，申请退货。' : i % 2 === 0 ?
      '清点完毕，已入库。' : '暂存于货架，等待抽检。';
    text += '第' + i + '仓，编号' + id + '，' + note + '\n';
  }
  return text + '申请退货的是哪一单？只返回六位编号。';
}

// Independent requests. Score the visible output on the host only.
function arithmeticTrials(): Trial[] {
  return [
    new Trial('books', '一共有七本书，借走两本，还剩几本？只回答阿拉伯数字。', 16),
    new Trial('coins', '盒里有十二枚硬币，拿走五枚，还剩多少枚？只回答阿拉伯数字。', 16),
    new Trial('add', '四加八等于多少？只回答阿拉伯数字。', 16),
    new Trial('multiply', '七乘以六是多少？只回答阿拉伯数字。', 16),
    new Trial('oranges', '有二十三个橘子，吃了九个，还剩几个？只回答阿拉伯数字。', 16),
    new Trial('zero', '三颗糖送出三颗，还剩几颗？只回答阿拉伯数字。', 16),
    new Trial('sum', '18+27 等于多少？只回答阿拉伯数字。', 16),
    new Trial('take', '一共有19张票，送出6张，还剩几张？只回答阿拉伯数字。', 16),
    new Trial('pairs', '每包四支笔，六包一共几支？只回答阿拉伯数字。', 16),
    new Trial('change', '有二十元，先花六元再花三元，剩多少元？只回答阿拉伯数字。', 16),
    new Trial('divide', '三十六除以四等于多少？只回答阿拉伯数字。', 16),
    new Trial('return', '书架上有八本书，归还三本后共有几本？只回答阿拉伯数字。', 16)
  ];
}

function trials(): Trial[] {
  return [
    new Trial('turn1', '请用生活中的例子解释什么是大语言模型的上下文窗口，并列举三个容易产生误解的地方。', 80),
    new Trial('turn2', '换成面向小学生的说法，给出一段有趣的课堂对话。', 80, true),
    new Trial('turn3', '再换一个图书馆里的例子，解释三个常见误解。', 80, true),
    new Trial('turn4', '把这三个误解编成一段老师和同学之间的问答。', 80, true),
    new Trial('turn5', '总结一下上面的讨论，分三点给家长提建议。', 80, true),
    new Trial('turn6', '设计一道课堂小测验，给出答案并逐项解释。', 80, true),
    new Trial('prose1', '给一家同时售卖旧书和盆栽的小店写一段三百字的开业广播，加入两个不寻常的细节。', 80),
    new Trial('prose2', '向社区居民解释雨后路灯为什么有时显得更亮，给出三个容易混淆的原因和观察方法。', 80),
    new Trial('copy', '只原样输出下面这六位数字，不要加标点：830516', 24),
    new Trial('update', '数字已改为 294067，只输出新数字。', 24, true),
    new Trial('recall', '修改前的六位数字是什么？只回答数字。', 24, true),
    new Trial('doc24', documentPrompt(24), 32),
    new Trial('doc24live', '有故障的是第几站？只回答阿拉伯数字。', 24, true),
    new Trial('doc64', documentPrompt(64), 32),
    new Trial('doc64live', '有故障的是第几站？只回答阿拉伯数字。', 24, true),
    new Trial('summary', '用两句话概括日志中正常站点和故障站点各自的处理方式。', 112, true),
  ];
}

@Entry
@Component
struct KirinBench {
  @State status: string = 'Preparing Kirin chat test';
  @State answer: string = '';
  private logPath: string = '';
  private started: boolean = false;
  private delayId: number = -1;

  private releaseDelay(): void {
    const id = this.delayId;
    this.delayId = -1;
    if (id >= 0) {
      try {
        bgTask.cancelSuspendDelay(id);
      } catch (_) {
        this.log(JSON.stringify({ delayReleaseFailed: Date.now() }));
      }
    }
  }

  private beginProbe(): void {
    try {
      const delay = bgTask.requestSuspendDelay('完成本轮本地推理测量', () => {
        this.log(JSON.stringify({ delayEnding: Date.now() }));
        this.releaseDelay();
      });
      this.delayId = delay.requestId;
      this.log(JSON.stringify({ delayGranted: Date.now(), allowance: delay.actualDelayTime }));
    } catch (error) {
      // Keep quota and service errors distinct from an engine stop.
      const code = (error as BusinessError).code;
      this.log(JSON.stringify({ delayDenied: Date.now(), code: code }));
    }
  }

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
    const repeat = REPEAT_LES || NAP_PROBE;
    this.logPath = context.filesDir + (ARITHMETIC ? '/kirin-arithmetic.jsonl' : NAP_PROBE ? '/kirin-nap.jsonl' : repeat ? '/kirin-les-repeat.jsonl' :
      (SUSTAINED ? '/kirin-sustained.jsonl' : '/kirin-pair.jsonl'));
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
      const initMs = Date.now() - start;
      const soc = engine.getNpuStats(true);
      this.log(JSON.stringify({ initMs: initMs, soc: soc }));
      engine.setEnableThinking(false);
      await engine.setSharedPrefix(true);
      for (let pass = 0; pass < (NAP_PROBE ? 1 : repeat ? 3 : (SUSTAINED ? 4 : 2)); pass++) {
        if (SUSTAINED && !repeat && pass === 2) {
          this.log(JSON.stringify({ completed: Date.now(), more: true }));
          this.log(JSON.stringify({ start: Date.now(), continuation: true }));
          this.log(JSON.stringify({ initMs: 0, soc: soc }));
        }
        engine.qwenLes2 = repeat || (FIRST_LES ? pass % 2 === 0 : pass % 2 === 1);
        const cases = ARITHMETIC ? arithmeticTrials() : repeat ? trials().slice(0, 6) : trials();
        if (repeat) {
          cases[5].limit = pass === 0 ? 80 : (pass === 1 ? 160 : 224);
          cases.push(new Trial('short', '一共有七本书，借走两本，还剩几本？只回答阿拉伯数字。', 16));
        }
        if (!repeat && !ARITHMETIC && AUDIT) {
          cases.push(new Trial('audit48', auditPrompt(), 24));
          cases.push(new Trial('audit48live', '关闭阀门的是第几站？只回答阿拉伯数字。', 24, true));
        }
        if (!repeat && !ARITHMETIC && TRANSFER && AUDIT) {
          cases.push(new Trial('audit36', transferPrompt(), 24));
          cases.push(new Trial('audit36live', '申请退货的是第几仓？只回答阿拉伯数字。', 24, true));
        }
        for (const trial of cases) {
          if (!trial.follow) await engine.clearContext();
          this.status = (engine.qwenLes2 ? 'LES2 ' : 'Top-8 ') + trial.name;
          this.answer = '';
          if (NAP_PROBE && trial.name === NAP_TURN) this.beginProbe();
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
      this.releaseDelay();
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
