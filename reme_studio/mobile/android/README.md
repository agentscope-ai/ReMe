# ReMe Studio for Android

Android 首次打开显示连接页，选定服务后进入 Remy，下次打开自动恢复连接。在「设置 → 连接」点 ＋ 添加本机、自建服务、魔搭 Docker 创空间或 Hugging Face Gradio Space。连接电脑时选自建服务并填写电脑的网络地址。可保存多个服务，点「连接」切换当前服务。[连接方式与鉴权](../../README_ZH.md)
在 Android 17 上连接局域网服务时，允许系统弹窗请求的局域网访问权限。

内网 HTTP 支持读取和修改后端设置。后端可通过 `REME_API_TOKEN` 启用实例鉴权。启用后，在 App 提示时输入该令牌。跨不可信网络时使用 HTTPS。

## 开发方案

- Android 宿主使用 Kotlin、Android Gradle Plugin 9.5.2、AndroidX WebKit 1.18 和 Android SDK Platform 37.2。应用最低支持 Android 10，目标 API 为 37。APK 内置 Vite 构建的 Studio 页面，通过 WebViewAssetLoader 的 HTTPS origin 加载。
- Remy 是首页，左上角打开全局侧栏，集中提供主动智能、随记、记忆、提醒、收件箱和设置。子页面通过返回按钮逐级返回，分类在页面内切换。点击提供轻按反馈，侧栏开合、页面前进与返回、分类切换均有过渡，并保留草稿和阅读位置；遵循系统减少动态效果设置。系统返回键和边缘返回手势每次只处理一层，先收起键盘或最上层控件，再返回来源页。编辑中的改动可继续保留或确认放弃。Remy 首页及首次连接页首次返回提示「再按一次退出哦」，两秒内再次返回交由系统离开应用。版本与更新位于设置内。
- 轻点输入框打字，长按空白输入框或右侧话筒录音，输入框显示「松手发送、上滑取消」。松手后识别并发送，上滑后松手取消；达到 24 秒时停止采集，仍由松手决定发送或取消。已有草稿时，长按文字可选词，长按话筒可在光标处补充语音，松手后保留草稿供确认。当前服务未启用语音识别时，长按会显示原因和语音设置入口。点按话筒也可开始和结束录音，是否自动发送由语音设置决定。
- 页面背景延伸到状态栏和导航栏。Android 将安全区和键盘状态交给共享界面，并按需申请麦克风权限。WebView 通过共享客户端直接消费流式回复和会话订阅。

## 构建与验收

从仓库根目录安装依赖。使用 Node.js 22.13+、JDK 17+、Android SDK Platform 37.2 和 Build Tools 36.0.0。设置 `JAVA_HOME` 和 `ANDROID_HOME`，并将 Android SDK 的 `platform-tools` 加入 `PATH`。

```bash
npm ci --prefix reme_studio
cd reme_studio/mobile/android
./gradlew :app:assembleDebug :app:lintDebug
```

Gradle 会构建 Android 和 iOS 共用的 `reme_studio/mobile` 入口，并将 Workbench 打包进 APK。调试 APK 位于 `app/build/outputs/apk/debug/app-debug.apk`，使用开发设备的调试密钥签名，可直接安装。 [iOS 开发文档](../ios/README.md)

在 Mac 上启动 ReMe 服务，或使用已经运行在 `2333` 上的服务。以下命令为录音验收开启语音识别。需要实际转写或模型回复时，配置对应供应商凭据。

```bash
reme start config=proactive jobs.asr.enabled=true
```

启动 Android 模拟器，在另一个终端从 `reme_studio/mobile/android` 安装并运行。`adb reverse` 把 Android 的环回端口 `2333` 转发到 Mac 的同一个端口。连接多台设备时，用 `adb -s <设备序列号>` 选择目标。

```bash
adb reverse tcp:2333 tcp:2333
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n io.agentscope.reme.studio/.MainActivity
```

启动后在「设置 → 连接」确认服务显示「已连接」。验收也覆盖重启后自动连接、流式对话、`/clear`、任务总览与详情、随记、记忆文件、长按录音与取消、Android 返回和软键盘。输入框跟随键盘上沿，导航不占用底部空间。

平台参考见 [Android Gradle Plugin](https://developer.android.com/build/releases/about-agp) 和 [WebViewAssetLoader](https://developer.android.com/develop/ui/views/layout/webapps/load-local-content)。
