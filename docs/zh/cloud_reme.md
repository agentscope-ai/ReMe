# 在魔搭或 Hugging Face 部署 ReMe

将公开的 ReMe 模板复制为自己的私有空间。魔搭使用 Docker 和免费 CPU，在构建镜像时从华为云安装依赖。Hugging Face 使用 Gradio 和 ZeroGPU。模型通过外部 API 调用。公开模板展示 Remy 聊天界面的只读预览和复制提示。私有副本尚未设置模型密钥时，同一预览会提示添加密钥并重启。 [Hugging Face 模板](https://huggingface.co/spaces/jinliyl/ReMe) · [魔搭模板](https://modelscope.cn/studios/AgentScope/ReMe)

在副本 Secrets 中填写 `LLM_API_KEY` 后重新启动。默认使用 DashScope 的 Responses API，如需切换，设置 `LLM_BASE_URL` 和 `REME_MODEL_NAME`。登录平台并打开副本首页即可使用 Studio。

如需启用语音识别和语音合成，在密钥中添加 `DASHSCOPE_API_KEY`，并将普通变量 `REME_SPEECH_ENABLED` 设为 `true`，然后重启副本。
切换内置执行器预设时，语音开关以及托管环境的截屏和对话采集默认值会继续生效。显式 Job 覆盖仍然优先。

脚本及原生客户端使用对副本有访问权的平台令牌。HF 的 API 根地址是副本的 `https://<子域名>.hf.space`；魔搭使用平台显示的 API 专用根地址。实例所有者若另外配置了 `REME_API_TOKEN`，客户端还需发送 `X-ReMe-API-Token`。

```sh
curl -fsS "$REME_URL/health_check" -H "Authorization: Bearer $PLATFORM_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

首次使用新 HF 副本前，创建私有 Storage Bucket 并以读写方式挂载到 `/data`。将 `OWNER` 和 `SPACE` 换成自己的账号和空间名称。`volumes set` 会替换整个挂载列表。如果副本已有挂载，先运行 `hf spaces volumes ls OWNER/SPACE` 查看，再为每个要保留的挂载添加一个 `-v` 参数。[Hugging Face CLI 文档](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli#hf-spaces-volumes-set)

```sh
hf buckets create OWNER/reme-data --private
hf spaces volumes set OWNER/SPACE -v hf://buckets/OWNER/reme-data:/data
```

ReMe 在 `/data/reme` 保存工作区。没有可写卷时使用临时目录 `~/.local/share/reme`。

魔搭工作区运行在容器本地的 `/tmp/reme-runtime/workspace`。独立进程每 30 秒扫描变更，并同步到持久化挂载的 `/mnt/workspace/reme-data/workspace-snapshots`。请求在本地写入后返回。重命名或转移创空间前，请先备份该持久化目录。若魔搭未自动识别 Docker 副本，将创空间变量 `STUDIO_ID` 设为此副本的 `所有者/空间名` 后重启。休眠期间后台任务暂停。模型调用与存储分别按提供方规则计费。

ReMe 进程重启时沿用本地工作区。容器重建时，入口先恢复最新的可验证快照，再启动 ReMe。新快照目录首次启动时使用空工作区。容器突然销毁可能丢失上次可恢复快照之后的改动。每个工作区由一个独立进程写快照。

向个人副本发布版本时，在自己的 GitHub fork 运行对应的 **Publish ReMe to Hugging Face** 或 **Publish ReMe to ModelScope**，填写发布标签和私有副本 ID。HF 使用 Actions Secret `HF_TOKEN`，魔搭使用 `MODELSCOPE_API_KEY`。

发布会覆盖版本包内的部署文件，包括 `reme.yaml`，并清理旧版 ReMe 和 Studio wheel。
实例设置放在 Secrets 和 Variables，用户记忆保存在工作区。工作流根据 GitHub Release 提供的 SHA-256 校验下载的完整 ZIP 包。

两个工作流独立构建和验证 `reme-huggingface.zip` 和 `reme-modelscope.zip`。每个包包含本平台的启动文件、配置和同一发布版本的 ReMe 与 Studio wheel。
