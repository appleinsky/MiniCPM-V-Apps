import abilityAccessCtrl from '@ohos.abilityAccessCtrl';
import fs from '@ohos.file.fs';
import nativeEngine from 'libentry.so';
import { common } from '@kit.AbilityKit';
import window from '@ohos.window';

@Entry
@Component
struct AudioBench {
  @State status: string = 'Initializing';
  aboutToAppear(): void {
    this.prepare();
  }
  async prepare(): Promise<void> {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    window.getLastWindow(context).then((win: window.Window) => {
      win.setWindowKeepScreenOn(true);
    });
    const base = context.filesDir + '/o55/';
    const mic = fs.accessSync(base + 'mic');
    const peer = fs.accessSync(base + 'source');
    if (peer && mic) {
      this.status = 'Select one device role';
      return;
    }
    if (mic) {
      const manager = abilityAccessCtrl.createAtManager();
      try {
        let grant = manager.checkAccessTokenSync(context.applicationInfo.accessTokenId, 'ohos.permission.MICROPHONE');
        if (grant !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
          const result = await manager.requestPermissionsFromUser(context, ['ohos.permission.MICROPHONE']);
          grant = result.authResults[0];
        }
        if (grant !== abilityAccessCtrl.GrantStatus.PERMISSION_GRANTED) {
          this.status = 'Microphone permission required';
          return;
        }
      } catch (e) {
        this.status = 'Microphone access failed';
        return;
      }
    }
    this.status = mic ? '麦克风测试 · 60 秒 · 仅在内存中处理' : (peer ? '播放测试语音' : '文件回放测试');
    nativeEngine.runAudio55(context.filesDir);
  }

  build() {
    Column() {
      Text('MiniCPM-o 5.5').fontSize(26)
      Text(this.status)
    }.justifyContent(FlexAlign.Center).height('100%').width('100%')
  }
}