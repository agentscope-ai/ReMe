# Auto Video

安装 `python -m pip install -e ./plugins/auto-video`，确保 `ffmpeg` 在 PATH 中。设置支持图片和 Responses API 的
`LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL_NAME`。直播语音转写使用 `DASHSCOPE_API_KEY`。
采样帧会按任务发给模型，直播音频在开启转写时发给 DashScope。

## 多路直播

将以下内容保存为 `video.yaml`。新工作区没有订阅。每路独立采集，默认每 120 秒切一段，每 10 秒取一帧。

```yaml
plugins: [auto-live]
components:
  connector:
    auto-live.auto-live:
      settings:
        allowed_providers: [bilibili]
        transcribe_audio: true
```

终端一运行 `reme start config=video.yaml workspace.root=./video-demo`。在终端二用实际房间链接添加订阅，
换一个链接即可同时观看另一个房间。设为 `enabled=false` 暂停单个房间，用 `action=remove` 移除订阅。
连接中断后自动重试三次，仍不可用时会向助手投递一条中断消息并停用该房间。重新开启时设为 `enabled=true`。

```bash
reme manage_live_sources action=set url="$ROOM_URL" enabled=true
reme manage_live_sources action=list
reme manage_agent action=update_task agent_name=auto-live task='按房间记录课程内容到 {path}，出现新的考试日期时提醒我并附链接。'
reme list_context type=plugin agent_name=auto-live
reme reminder_inbox action=list
```

## 本机摄像头

在配置中单独选择 `plugins: [auto-camera]`，也可同时加载两个插件。摄像头默认关闭。
启用后通过 macOS AVFoundation 使用默认摄像头，不录音。默认每 10 秒采一帧，每 6 帧交给助手处理。

```bash
reme manage_agent action=update_task agent_name=auto-camera task='把座位的空闲和占用变化记入 {path}。从空闲变为有人坐下时提醒一次。'
reme manage_agent action=enable agent_name=auto-camera
reme manage_agent action=disable agent_name=auto-camera
```

开关、订阅和任务会随工作区保留。下次加载插件时会恢复已开启的采集。暂停或移除不会删除已采集的资料。
在 `resource/<助手名>/` 下查看片段清单、采样帧和直播音频，摘要在 `plugin/<助手名>/SUMMARY.md`。
持续采集会占用磁盘，请按需清理已处理的片段。

## Development

Run `python -m pytest plugins/auto-video/tests -q` after installing the plugin and ReMe's development dependencies.
The tests simulate both inputs and do not access a device or model service.
