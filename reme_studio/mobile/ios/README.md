# ReMe Studio for iOS

ReMe Studio for iOS 首次打开显示连接页，选定服务后进入 Remy，下次打开自动恢复连接。在「设置 → 连接」点 ＋ 添加魔搭 Docker 创空间、Hugging Face Gradio Space 或自建服务。连接电脑时选自建服务并填写电脑的网络地址。可保存多个服务，点「连接」切换当前服务。[连接方式与鉴权](../../README_ZH.md)
部署目标为 iOS 18.0 及以上。
[Apple 兼容机型](https://support.apple.com/en-us/104985)

内网 HTTP 支持读取和修改后端设置。后端可通过 `REME_API_TOKEN` 启用实例鉴权。启用后，在 App 提示时输入该令牌。跨不可信网络时使用 HTTPS。

## Android 与 iOS 共用的基建

| 位置 | 复用范围 |
| --- | --- |
| `client/` | Web 和移动端共用 `BrowserHost`、服务连接、HTTP/SSE、会话恢复、已读状态、文件操作和语音请求。 [共享客户端](../../client/src/reme-client.ts) · [BrowserHost](../../client/src/browser-host.ts) |
| `workbench/` | 移动端的抽屉导航、全屏列表和详情、Remy 首页、`/clear` 确认和长按录音交互。 [移动工作台](../../workbench/src/mobile/workbench.tsx) · [移动样式](../../workbench/src/mobile.css) |
| `mobile/` | 两端共用 HTML/React 入口、Vite 配置和原生桥接口。 [移动入口](../src/main.tsx) · [原生桥](../src/native-bridge.ts) · [Vite 配置](../vite.config.mts) |
| `android/` 与 `ios/` | 各自打包 WebView 资源，处理系统权限、安全区、键盘和生命周期。 [Android 开发文档](../android/README.md) |

Remy 是首页，左上角打开全局侧栏，集中提供主动智能、随记、记忆、提醒、收件箱和设置。子页面可点左上角返回，也可从屏幕左边缘向右滑。短滑后松手会留在原处，完成手势才收起当前层或返回来源页。Remy 首页与首次连接页通过系统 Home 手势离开。分类在页面内切换。所有可用控件提供点击反馈，侧栏、页面和分类切换有过渡，并遵循系统减少动态效果设置；保留草稿和阅读位置。版本与更新放在设置中。轻点输入框打字，长按空白输入框或右侧话筒录音，输入框显示「松手发送、上滑取消」。松手后识别并发送，上滑后松手取消；达到 24 秒时停止采集，仍由松手决定发送或取消。已有草稿时，长按文字可选词，长按话筒可在光标处补充语音，松手后保留草稿供确认。当前服务未启用语音识别时，长按会显示原因和语音设置入口。点按话筒录音仍遵循自动发送设置。输入框跟随键盘上沿。

## iOS 宿主

- SwiftUI 承载 `WKWebView`。Xcode 构建 `safari18` 目标的共享页面，将页面打包到 App Bundle，并同步 ReMe 版本。 [静态资源加载](ReMeStudio/StudioAssets.swift) · [ReMe 版本](../../../reme/_version.py)
- 原生桥处理外链和状态栏主题。宿主只为内置页面的主 frame 处理麦克风授权，应用进入后台时释放录音。 [iOS 宿主](ReMeStudio/StudioViewController.swift)
- 共享客户端通过 iOS 的 `URLSession` 发送 HTTP 请求和接收 SSE。会话、工作区文件、模型凭据和后台任务由 ReMe 服务管理。 [服务配置](../../../reme/config/proactive.yaml)

## 构建与联调

准备 macOS、完整 Xcode、iOS Simulator runtime、Node.js 22.13+ 和仓库的 Python 开发环境。从仓库根目录安装 Studio 依赖。使用 Node 版本管理器时，可以从带有对应 PATH 的终端运行 `xcodebuild`，或者为 Xcode Build Settings 指定 `NODE_BINARY`。 [Xcode 模拟器组件](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components) · [仓库环境说明](../../../AGENTS.md)

```bash
npm ci --prefix reme_studio
xcodebuild -version
xcrun simctl list devices available
```

在 Mac 上启动 ReMe 服务，或使用已经运行在 `2333` 上的服务。下面的启动命令开启语音识别，供录音 UI 测试使用。需要模型回复或实际转写时，在后端配置对应供应商。

```bash
reme start config=proactive jobs.asr.enabled=true
```

在 Xcode 打开 `reme_studio/mobile/ios/ReMeStudio.xcodeproj`，选择 `ReMeStudio` scheme 和 iPhone Simulator 后运行。在「设置 → 连接」确认服务显示「已连接」。也可从仓库根目录运行 UI 测试，验证地址保存和重启后自动连接。
模拟器测试默认通过自建服务连接 `http://127.0.0.1:2333`，验证页面、键盘和应用重启后的连接。仅在设置 `TEST_RUNNER_REME_TEST_ENDPOINT` 时运行后端重启测试；该地址应指向专用测试实例。

```bash
xcodebuild -project reme_studio/mobile/ios/ReMeStudio.xcodeproj \
  -scheme ReMeStudio -destination 'platform=iOS Simulator,id=<Simulator UDID>' \
  -parallel-testing-enabled NO test
```

## 验收

| 环境 | 验收内容 |
| --- | --- |
| iPhone Simulator | 无服务时仍能打开内置页面。连接后验证分段显示流式回复、停止生成、`/clear` 确认、任务总览与详情、随记写入和记忆文件。 |
| iPhone Simulator | 验证全局侧栏、子页面前进与返回、分类切换和点击反馈、草稿与阅读位置、长按录音与取消、深浅色、安全区和软键盘。重启或暂时断开网络后确认自动重连和会话同步。 |
| Android 回归 | 修改共享移动入口或样式后，检查 APK 打包和关键交互。 [Android 构建与验收](../android/README.md#构建与验收) |
