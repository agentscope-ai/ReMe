# 在魔搭或 Hugging Face 部署 ReMe

将公开的 ReMe 模板复制为自己的私有空间。魔搭使用 Docker 和免费 CPU，在构建镜像时从华为云安装依赖。Hugging Face 使用 Gradio 和 ZeroGPU。模型通过外部 API 调用。公开模板展示 Remy 聊天界面的只读预览和复制提示。私有副本尚未设置模型密钥时，同一预览会提示添加密钥并重启。 [Hugging Face 模板](https://huggingface.co/spaces/jinliyl/ReMe) · [魔搭模板](https://modelscope.cn/studios/AgentScope/ReMe)

在副本 Secrets 中填写 `LLM_API_KEY` 后重新启动。默认使用 DashScope 的 Responses API，如需切换，设置 `LLM_BASE_URL` 和 `REME_MODEL_NAME`。登录平台并打开副本首页即可使用 Studio。

如需启用语音识别和语音合成，在密钥中添加 `DASHSCOPE_API_KEY`，并将普通变量 `REME_SPEECH_ENABLED` 设为 `true`，然后重启副本。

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

魔搭工作区保存在持久化目录 `/mnt/workspace/reme-data`。重命名或转移创空间前，请先备份该目录。若魔搭未自动识别 Docker 副本，将创空间变量 `STUDIO_ID` 设为此副本的 `所有者/空间名` 后重启。休眠期间后台任务暂停。模型调用与存储分别按提供方规则计费。

升级个人副本时，在自己的 GitHub fork 运行 **Publish ReMe Spaces**，填写发布标签、平台和私有副本 ID。HF 使用 Actions Secret `HF_TOKEN`，魔搭使用 `MODELSCOPE_API_KEY`，发布凭据需有目标仓库写权限。更新复用官方发布包并保留副本地址、Secrets 和持久存储；修改过的模板文件有冲突时会明确报告。

每次 GitHub Release 都用相同的 ReMe 和 Studio wheel 构建 `reme-modelscope.zip` 和 `reme-huggingface.zip`。两个包分别包含对应平台的启动和构建文件。单端部署失败时，维护者可重新运行 **Publish ReMe Spaces** 并只选择该平台。工作流在发布前核对 Release 资产校验和；发布凭据只保存在 GitHub Actions 中。
