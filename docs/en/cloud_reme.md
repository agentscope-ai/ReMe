# Deploy ReMe on ModelScope or Hugging Face

Duplicate the public ReMe template into your account and select **Private**. ModelScope runs Docker on free CPU and installs dependencies from Huawei Cloud when building the image. Hugging Face uses Gradio with ZeroGPU. ReMe calls an external model API. The public template shows a read-only preview of Remy Chat with the copy instructions. A private copy without a model key shows the setup step over the same preview. [Hugging Face template](https://huggingface.co/spaces/jinliyl/ReMe) · [ModelScope template](https://modelscope.cn/studios/AgentScope/ReMe)

Set `LLM_API_KEY` in the copy's Secrets and restart it. DashScope Responses is the default provider. Use `LLM_BASE_URL` and `REME_MODEL_NAME` to select another compatible provider. Sign in to the platform and open the copy to use Studio.

Scripts and native clients use a platform token with access to the copy. On Hugging Face, use the app's `https://<subdomain>.hf.space` address. On ModelScope, use the API endpoint supplied by the platform. If the owner sets the optional `REME_API_TOKEN`, also send it in `X-ReMe-API-Token`.

```sh
curl -fsS "$REME_URL/health_check" -H "Authorization: Bearer $PLATFORM_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

On Hugging Face, mount a private writable volume at `/data` to persist the workspace under `/data/reme`. Without a writable volume, the temporary workspace uses `~/.local/share/reme`. ModelScope uses `/mnt/workspace/reme-data`. If ModelScope cannot identify a Docker copy automatically, set the Studio variable `STUDIO_ID` to that copy’s exact `owner/name` and restart. Background jobs pause during sleep. Model and storage providers may charge separately.

To upgrade your copy, run **Publish ReMe Spaces** in your GitHub fork. Supply the release tag, platform and private repository ID. Set the Actions secret `HF_TOKEN` or `MODELSCOPE_API_KEY` with write access to your copy. The workflow applies the upstream release bundle and preserves the URL, Secrets and mounted storage. It reports conflicts with customized template files.

Each GitHub Release packages the same ReMe and Studio wheels into `reme-modelscope.zip` and `reme-huggingface.zip`. Each archive contains its platform’s launcher and build files. Maintainers can rerun **Publish ReMe Spaces** for one platform after a failed deployment. The workflow verifies the release asset checksum before publishing; publishing credentials stay in GitHub Actions.
