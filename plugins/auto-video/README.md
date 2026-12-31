# Auto Video

两门直播课同时开讲，你可以让助手分别记下考点，等老师讲到你关心的题型时再提醒你。Auto Video 是 ReMe 的可选插件包，包含两个可以独立使用的助手。用 `auto-live` 跟踪多个哔哩哔哩直播间，用 `auto-camera` 记录本机摄像头前的变化。

## 先用模拟数据试一遍

在仓库根目录用 Python 3.11+ 安装并验证插件。测试使用模拟输入，无需模型密钥，也不会打开摄像头。

```bash
python -m pip install -e ".[core,dev]" -e ./plugins/auto-video
reme config check config=plugins/auto-video/video.yaml
python -m pytest plugins/auto-video/tests -q
```

[插件测试](tests/test_video.py)会检查暂停一个直播间后另一个能否继续采集，以及摄像头是否只在启用后才开始采样。笔记和提醒是否符合预期，还要看模型的实际输出。

## 启动 Auto Video

确保终端能找到 `ffmpeg`。在环境变量或项目 `.env` 里设置 `LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL_NAME`，选择支持图片输入和 Responses API 的模型服务。助手会按任务把采样帧发给模型。

仓库里的[独立配置](video.yaml)同时加载两个助手，沿用默认模型、工具和 `remy`，不采集本地会话或屏幕。直播默认将音频发给 DashScope 转写，需要设置 `DASHSCOPE_API_KEY`。启动时加上 `components.connector.auto-live.settings.transcribe_audio=false` 可以关闭转写，有音轨时仍会在本地保存音频。

在终端一用新工作区启动服务，保持运行。新工作区没有直播订阅，摄像头默认关闭。用同一工作区重启时，已开启的采集会自动恢复。

```bash
reme start config=plugins/auto-video/video.yaml workspace.root=./video-demo
```

只用直播时，在启动命令末尾加上 `'plugins=["auto-live"]'`。只用摄像头时，改用 `'plugins=["auto-camera"]'`。

## 管理直播间和任务

终端二使用同一个 Python 环境。先查看[默认任务](src/reme_auto_video/live/agent.yaml)，再按需要修改。`update_task` 会替换整份任务，`{memory_dir}` 指记忆目录，`{path}` 指摘要文件。

```bash
reme manage_agent action=get_task agent_name=auto-live
reme manage_agent action=update_task agent_name=auto-live \
  task='在 {memory_dir} 中按课程整理考点，保留房间链接和采集时间。在 {path} 中概括进展并链接到笔记。首次讲到案例分析题时提醒我，附上直播链接。'
```

把 `<房间号>` 换成实际的数字房间号。换个链接重复执行 `set` 就能同时跟踪另一门课。每个房间独立采集，默认每 120 秒切一段，每 10 秒取一帧。

```bash
ROOM_URL='https://live.bilibili.com/<房间号>'
reme manage_live_sources action=set url="$ROOM_URL" enabled=true
reme manage_live_sources action=list
```

暂停单个房间时，把 `enabled=true` 改为 `enabled=false`。移除订阅用 `reme manage_live_sources action=remove url="$ROOM_URL"`。断线后会立即重试 3 次。仍未连上时，插件向助手报告一次中断，保留订阅，每分钟重试一次。重新开播后自动继续采集。

## 管理本机摄像头

`auto-camera` 通过 macOS 的 AVFoundation 使用默认摄像头，不录音。默认每 10 秒取一帧，每 6 帧交给助手处理。先设好提醒条件，再启用摄像头。

```bash
reme manage_agent action=update_task agent_name=auto-camera \
  task='把主座位的状态变化和时间记入 {memory_dir} 的主题笔记，在 {path} 中更新摘要并链接到笔记。不推断身份。按采样时间跨批次计时，离座或采样中断时重新计时。连续坐满 1 小时提醒一次。'
reme manage_agent action=enable agent_name=auto-camera
```

执行 `reme manage_agent action=disable agent_name=auto-camera` 后，采集器在下一次检查时释放摄像头。检查间隔为 1 秒。

## 查看摘要和提醒

在终端二查看直播摘要和 `remy` 收件箱里的待处理提醒。查看摄像头摘要时，把 `auto-live` 换成 `auto-camera`。

```bash
reme list_context type=plugin agent_name=auto-live
reme reminder_inbox action=list status=pending
```

以直播课为例，老师讲过的考点可以先写入笔记。只有讲到指定题型，才需要提醒。摘要 `SUMMARY.md` 和主题笔记都在 `plugin/<助手名>/` 下。

片段清单、采样帧和直播音频保存在 `resource/<助手名>/` 下。暂停采集或移除订阅会保留已有资料。持续采集会占用磁盘，请按需清理已处理的片段。
