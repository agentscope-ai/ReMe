# Deploy ReMe on ModelScope or Hugging Face

Duplicate the public ReMe template into your account and select **Private**. ModelScope runs Docker on free CPU and installs dependencies from Huawei Cloud when building the image. Hugging Face uses Gradio with ZeroGPU. ReMe calls an external model API. The public template shows a read-only preview of Remy Chat with the copy instructions. A private copy without a model key shows the setup step over the same preview. [Hugging Face template](https://huggingface.co/spaces/jinliyl/ReMe) · [ModelScope template](https://modelscope.cn/studios/AgentScope/ReMe)

Set `LLM_API_KEY` in the copy's Secrets and restart it. DashScope Responses is the default provider. Use `LLM_BASE_URL` and `REME_MODEL_NAME` to select another compatible provider. Sign in to the platform and open the copy to use Studio.

To enable speech recognition and text-to-speech, add `DASHSCOPE_API_KEY` to Secrets and set the public variable `REME_SPEECH_ENABLED` to `true`. Restart the copy to apply both settings.
Switching built-in agent presets keeps this speech setting and the hosted defaults for screen and dialogue collection. Explicit job overrides still take precedence.

Scripts and native clients use a platform token with access to the copy. On Hugging Face, use the app's `https://<subdomain>.hf.space` address. On ModelScope, use the API endpoint supplied by the platform. If the owner sets the optional `REME_API_TOKEN`, also send it in `X-ReMe-API-Token`.

```sh
curl -fsS "$REME_URL/health_check" -H "Authorization: Bearer $PLATFORM_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

For a new Hugging Face copy, create a private Storage Bucket and mount it read-write at `/data` before first use. Replace `OWNER` and `SPACE` with your account and Space name. If the copy already has mounts, list them with `hf spaces volumes ls OWNER/SPACE` and include each one you want to keep as another `-v` argument. The command replaces the full mount list. [Hugging Face CLI reference](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli#hf-spaces-volumes-set)

```sh
hf buckets create OWNER/reme-data --private
hf spaces volumes set OWNER/SPACE -v hf://buckets/OWNER/reme-data:/data
```

ReMe saves the workspace under `/data/reme`. Without a writable volume, it uses temporary storage under `~/.local/share/reme`.

The ModelScope workspace runs on the container's local disk at `/tmp/reme-runtime/workspace`. A separate process scans for changes every 30 seconds and publishes incremental snapshots to `/mnt/workspace/reme-data/workspace-snapshots`. Requests complete after local writes. Back up the persistent directory before renaming or transferring the Studio. If ModelScope cannot identify a Docker copy automatically, set the Studio variable `STUDIO_ID` to that copy’s exact `owner/name` and restart. Background jobs pause during sleep. Model and storage providers may charge separately.

An HTTP worker restart reuses the local workspace. When the container is replaced, the entry point restores the latest verified snapshot before starting ReMe. A new snapshot directory starts with an empty workspace. Abrupt container loss can discard changes made after the last restorable snapshot. Run one writer per Studio.

To upgrade a private copy, run **Publish ReMe to Hugging Face** or **Publish ReMe to ModelScope** in your GitHub fork. Supply the release tag and the private copy ID. Configure the Actions secret `HF_TOKEN` or `MODELSCOPE_API_KEY` for that platform. Updates preserve the URL, Secrets and attached storage and report conflicts with customized template files.

If your previous ModelScope release used `/mnt/workspace/reme-data` directly as its workspace, back up that workspace before upgrading. On the first start after upgrading, ReMe opens an empty workspace if no snapshot exists in the new format.

The two workflows independently build and verify `reme-huggingface.zip` and `reme-modelscope.zip`. Each archive contains its own launcher and configuration plus the ReMe and Studio wheels for the release.
