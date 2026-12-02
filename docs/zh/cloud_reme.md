# 在魔搭或 Hugging Face 部署 ReMe

复制公开的 ReMe Gradio 模板到自己的账号，将副本设为 **Private**。魔搭选择免费 CPU；符合条件的 HF 免费个人账号选择 ZeroGPU。模型通过外部 API 调用。公开模板展示 Remy 聊天界面的只读预览和复制提示。私有副本尚未设置模型密钥时，同一预览会提示添加密钥并重启。 [Hugging Face 模板](https://huggingface.co/spaces/jinliyl/ReMe) · [魔搭模板](https://modelscope.cn/studios/AgentScope/ReMe)

在副本 Secrets 中填写 `LLM_API_KEY` 后重新启动。默认使用 DashScope 的 Responses API，如需切换，设置 `LLM_BASE_URL` 和 `REME_MODEL_NAME`。登录平台并打开副本首页即可使用 Studio。

脚本及原生客户端使用对副本有访问权的平台令牌。HF 的 API 根地址是副本的 `https://<子域名>.hf.space`；魔搭使用平台显示的 API 专用根地址。实例所有者若另外配置了 `REME_API_TOKEN`，客户端还需发送 `X-ReMe-API-Token`。

```sh
curl -fsS "$REME_URL/health_check" -H "Authorization: Bearer $PLATFORM_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

HF 在 `/data/reme` 保存工作区；长期使用时先挂载私有可写卷，没有可写卷时使用临时目录 `~/.local/share/reme`。魔搭使用 `/mnt/workspace/reme-data`。休眠期间后台任务暂停。模型调用与存储分别按提供方规则计费。

升级个人副本时，在自己的 GitHub fork 运行 **Publish ReMe Spaces**，填写发布标签、平台和私有副本 ID。HF 使用 Actions Secret `HF_TOKEN`，魔搭使用 `MODELSCOPE_API_KEY`，发布凭据需有目标仓库写权限。更新复用官方发布包并保留副本地址、Secrets 和持久存储；修改过的模板文件有冲突时会明确报告。

正式发布从标签中的模板代码和同版本 PyPI wheel 构建 `reme-spaces.zip`，附加到 GitHub Release，再将同一份包发布到两个平台。单端部署失败时，维护者可重新运行 **Publish ReMe Spaces** 并只选择该平台。工作流在发布前核对 Release 资产校验和；发布凭据只保存在 GitHub Actions 中。
