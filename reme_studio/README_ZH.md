# ReMe Studio

[English](README.md)

ReMe Studio 在网页、桌面、Android 和 iOS 提供 Remy、主动智能、笔记和记忆。
桌面和网页使用带全局导航栏、模块侧栏和内容区的工作台，桌面端另有桌宠、托盘和系统通知。
Android 和 iOS 通过抽屉切换模块，逐页打开列表和详情。在「主动智能 → 总览」可以查看数据源和任务状态。会话、任务状态和工作区文件由 ReMe 服务管理。

桌面在用户数据目录的 `desktop/settings.json` 保存连接、界面偏好和自带后端的 `localBackend` 启动配置。
首次打开默认尝试本机服务。端口空闲时，桌面先启动配置服务，模型配置齐全后再启动任务；未配置时也可直接选择远程服务。
「保存并重启」在新后端就绪后保存启动参数和加密凭据，重开或升级后恢复。手机在各自的应用数据目录保存连接和偏好，首次打开可选择魔搭、Hugging Face 或自建服务。
设备设置损坏时可在设置或连接引导页重置；会话和工作区仍由 ReMe 服务管理。 [桌面设置与启动](desktop/README.md#settings-and-startup)

## 启动

安装 `reme-ai[core]`，在后端环境配置模型，然后在一个终端启动服务：

```bash
reme start config=proactive
```

浏览器打开 <http://127.0.0.1:2333/> 即可使用 Studio。桌面版恢复上次选定的服务，默认使用本机 `http://127.0.0.1:2333`。本机端口空闲时，桌面启动配置服务，所需配置齐全后应用本机启动参数。默认的 `proactive` 预设会定时截屏并采集本机 Codex 和 Claude Code 对话。关闭窗口可以继续后台运行，退出应用会关闭自己启动的服务，最多等待 10 秒。终端启动的服务由终端管理。Android 和 iOS 首次打开显示连接页，验证成功后进入 Remy，下次打开恢复当前连接。
桌面首次启动默认选中「本机服务」，也可切到「远程服务」。「设置 → 连接」提供相同入口。新安装的本机服务默认使用 Codex 和 `~/.reme/`，自动读取主机时区。模型 API 地址、模型名称和密钥需配置。右上角语言默认英文，同时用于首次创建的本机后端。

桌面远程和移动端都可选择魔搭、Hugging Face 或自建服务。点「连接并进入」验证服务并保存凭据，成功后切换。连接按空间名称或主机显示。行尾菜单可更新令牌或忘记连接。删除当前远程连接后，移动端回到连接页，桌面切回本机服务。

桌面端的「设置 → 数据上报」可以按来源开启本机 Codex 或 Claude Code 新增对话的上报。只有当前已连接的远程服务支持接收时，才可以设置。每个工作区的两个开关默认关闭。

桌面端左下角的齿轮和顶栏路径里的「设置」都会打开设置首页。顶栏路径进入上一级页面，前进和后退按实际访问记录切换，侧栏按钮控制侧栏的显示。

| 连接方式 | 地址 | 凭据 |
| --- | --- | --- |
| 桌面本地 | `http://127.0.0.1:2333` | 服务要求时输入 ReMe API 令牌 |
| 自建服务 | 完整的 HTTP 或 HTTPS 地址 | 服务器设置了 `REME_API_TOKEN` 时填写 |
| 魔搭 Docker 创空间 | HTTPS 应用根地址（`.ms.show`）或专用 API 根地址 | 网页使用同站登录，桌面和移动端通过专用 API 发送魔搭令牌 |
| Hugging Face Gradio Space | 副本的 `https://<子域名>.hf.space` | 私有 Space 的 HF 只读令牌 |

魔搭和 Hugging Face 在实例要求时才显示 ReMe API 令牌。自建服务直接显示选填的令牌字段。用手机连接电脑时，选择「自建服务」，填写手机可访问的地址。

遇到旧格式或损坏的设置文件时，Studio 会保留原文件并提示重新配置。新连接验证成功后才会替换原文件。在「设置 → 高级 → 重置本机设置」可以清除文件中的连接、令牌和偏好。移动端在本机设置需要修复或已保存的服务连接失败时，会在连接引导页显示「恢复选项」。网页连接引导页的重置入口在「高级」。工作区文件和会话记录保存在 ReMe 服务端。

### 通过局域网 HTTP 访问

自托管 Web Studio 使用局域网 IP 或 VPN 主机名的 HTTP 地址时，页面不是浏览器安全上下文。
当前 Studio 可以在缺少 `crypto.randomUUID` 时生成对话 ID，但麦克风录音和浏览器定位仍需要安全上下文与用户授权。
这些功能请使用设备信任证书的 HTTPS。旧版对话报错、静态资源重新构建与权限检查见
[局域网 HTTP 排障](../docs/zh/operations.md#studio-通过局域网-http-访问失败)。

### 配置归属

| 保存位置与范围 | 内容 | 切换服务时 |
| --- | --- | --- |
| 本设备的 `settings.json`，每个连接一条 | `connections` 是对象列表，每条包含唯一的规范化地址 `endpoint`、连接方式 `mode`，以及可选的 `name`、实例 `apiToken` 和平台 `platformToken`。顶层 `activeEndpoint` 指向当前条目。 | 只使用目标地址自己的凭据。桌面使用 Electron 系统加密，Android 使用 Keystore 加密，iOS 保存 Keychain 引用。Web 使用站点自己的 IndexedDB。 |
| 本设备的 Studio 偏好 | 界面语言、主题、透明背景、通知和免打扰、语音交互（自动发送、朗读开关、音量）、桌宠（可见性、缩放、活跃度、休眠、位置）、窗口位置与大小、侧栏布局 | 各个连接共用这些偏好。侧栏布局由前端单独保存。 |
| 本设备按服务和工作区保存 | 桌面采集哪些本机 Codex / Claude Code 对话，按服务地址和工作区保存；提醒展示及已读回执再按会话区分。 | 切换到目标工作区的采集选择和回执。草稿、选中文件、会话订阅和播放状态属于当前界面或会话的临时状态。 |
| 当前 ReMe 后端与它的工作区 | 后端预设、工作区路径、时区和后端语言、模型与供应商密钥、ASR/TTS 模型及音色、任务、连接器、会话、笔记和记忆文件 | 从目标后端重新读取。修改后端设置会影响使用该实例的客户端。忘记 Studio 连接只删除本设备的连接记录及凭据。 |

桌面端允许外部编辑 `desktop/settings.json`。Studio 按字段更新，保留其他字段。

### 提醒

「设置 → 通知」管理系统通知和免打扰，桌面端还可以单独关闭桌宠提醒气泡。
Remy 对话在前台时直接显示提醒。在 Studio 的其他页面使用可用的桌宠气泡，在后台则优先使用已启用的系统通知。
点击通知或气泡可定位到对话中的原提醒，再选择「详细解读」追问。
系统通知需要 Studio 桌面进程或网页保持运行并连接到 ReMe。Android 和 iOS 应用目前在 Remy 内查看提醒。

### 消息时间

桌面、Web 和移动端的每条用户消息、回答和主动提醒都会显示时间，跨天时显示日期分隔。
桌宠气泡和提醒详情沿用消息或投递记录中的原始时间。悬停或点击时间可查看包含秒和时区的完整时间，再次点击收起。
各端按本设备时区展示；生成过程中保留消息的开始时间，刷新后以服务保存的原始时间为准。
重新打开或稍后展示提醒不会把它的时间改为当前时间。

历史时间从原始会话恢复，不修改原始文件。旧的无时区本地时间按服务主机时区补全；
缺失或无法解析的时间显示「时间未知」。

## 开发

使用 Node.js 22.13+，在仓库根目录执行：

```bash
npm ci --prefix reme_studio
npm run dev --prefix reme_studio
npm run dev:desktop --prefix reme_studio
```

Web 开发服务器将请求转发到 ReMe 的 2333 端口。运行 `npm run build:static --prefix reme_studio` 后，
可以由 ReMe 直接提供网页。运行 `npm test --prefix reme_studio` 运行共享代码和各端的测试。

- `client/` 管理 HTTP/SSE 契约、会话状态和请求。
- `workbench/src/desktop/` 提供桌面和网页工作台，`workbench/src/mobile/` 提供 Android 和 iOS 界面。两套界面共用业务状态、表单和文档渲染。
- `desktop/` 提供 Windows、macOS 和 Linux 共用的 Electron 应用、IPC、桌面集成和桌宠动画。
- `web/` 提供浏览器入口和静态打包。
- `mobile/` 提供共用的移动入口和原生桥接。原生工程的构建与联调见
  [Android](mobile/android/README.md) 和 [iOS](mobile/ios/README.md) 开发文档。

用 `npm run build:mobile --prefix reme_studio` 构建 Android 网页资源，加上 `-- --mode ios` 构建 iOS 网页资源。

按上面的开发文档准备平台工具后，在仓库根目录构建并开启局域网下载：

```bash
bash reme_studio/mobile/scripts/install-mobile.sh
bash reme_studio/mobile/scripts/install-mobile.sh android
bash reme_studio/mobile/scripts/install-mobile.sh ios
```

不带参数时，macOS 打包两个平台，其他系统只打包 Android。也可以传 `android ios` 明确选择两个平台。
同一局域网的设备可打开打印的链接下载 Android 调试 APK 或 iOS 模拟器 ZIP。按 `Ctrl+C` 停止下载服务。

在平台参数后加 `--build-only`，脚本会打印产物路径后退出。加 `--install` 可直接安装到已授权的 ADB 设备或已启动的 iPhone 模拟器，
也可直接传入 ADB 序列号或模拟器 UDID。移动客户端连接独立运行的 ReMe 服务。安装到 iPhone 真机需要在 Xcode 里选择签名团队和目标设备后运行。

## 发布

用 `python scripts/bump_version.py X.Y.Z` 更新共用版本。发布 GitHub Release 后，PyPI 包、npm 包、桌面安装包
和 Docker 镜像都从同一个标签构建并发布。

Web、桌面、Android 和 iOS 的 Studio 设置页统一显示 `X.Y.Z (<短提交号>)`，取构建时 Git 提交号的前 7 位。
在 Git 仓库以外构建时，可以通过 `REME_STUDIO_REVISION` 传入完整提交号，Docker 使用同名构建参数。
没有提交号时，Studio 显示 `X.Y.Z`。

手动发布时，从版本标签运行 **Release / ReMe**，例如 `gh workflow run release-python.yml --ref vX.Y.Z`。
可选择 PyPI、npm、桌面或 Docker，四项默认启用。桌面选项将 Windows、macOS 和 Linux 安装包上传到对应的 Release，
必要时会创建 Release。
准备好向桌面端推送更新后，在 GitHub 中将该 Release 标记为 **Latest**。手动发布 Docker 会推送指定版本的镜像。
Android 和 iOS 发布暂未启用。

PyPI 和 npm 的 Trusted Publishing 绑定到 `release-python.yml`。GitHub 的 `pypi` 和 `npm` 环境需要允许
`v*` 等版本标签。

桌面体验版通过 GitHub Releases 分发，不需要 Apple 或 Windows 发布证书。macOS 使用临时签名，不进行
Apple 公证；Windows 安装包不签名。首次打开下载的应用时，系统可能要求确认允许运行。

本机反复打包安装可运行 `bash reme_studio/desktop/scripts/install-macos.sh`；复用已激活的 ReMe Conda 环境时加
`--conda`。脚本会在默认用户钥匙串里创建并复用免费的 `ReMe Studio Local Signing` 证书，仅信任其代码签名用途。
证书和私钥保存在仓库外，请保留以维持后续构建的应用身份；也可用 `CSC_NAME` 指定已有签名身份。本机包不进行公证。
首次从临时签名切换后，退出 Studio，在「录屏与系统录音」中移除旧条目，重新添加
`/Applications/ReMe Studio.app` 并开启权限，再启动应用。复用证书可避免临时签名重建导致的身份不匹配，系统仍可能要求授权。

桌面端左侧「设置」上方提供「检查更新」。Windows 和 Linux AppImage 发布包从 GitHub Releases 检查新版，
用户选择下载后，再通过「重启安装」覆盖当前应用。下载文件会按发布元数据中的 SHA-512 校验。
macOS 原生自动更新要求正式签名身份，因此 macOS 和本地预览包通过 GitHub 下载页更新。

macOS 升级时先退出桌面端，再用 DMG 中的新版替换 `/Applications/ReMe Studio.app`。Windows 也可直接运行
新版安装程序，保持原安装目录和用户范围。这些升级会保留桌面端设置和 ReMe 工作区。ReMe 服务按需单独升级。

本地 `pack` 和 `dist` 构建复用 `desktop/dist.noindex/`，避免生成的应用进入 Spotlight。日常预览使用
`npm run dev:desktop`；自定义预览输出目录也应以 `.noindex` 结尾。
