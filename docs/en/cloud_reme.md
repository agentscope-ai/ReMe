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

For a new Hugging Face copy, create a private Storage Bucket. Set the Variable `REME_HF_BUCKET` to its `owner/name` ID and add `REME_HF_BUCKET_TOKEN` as a Secret with read and write access. The backup process uses the Bucket API and verifies uploaded objects before publishing a manifest under `snapshots/`. The Studio worker runs without the bucket token.

Both platforms run the active workspace on local disk at `/tmp/reme-runtime/workspace`. A separate process scans for changes every 30 seconds and publishes incremental snapshots. ModelScope stores them at `/mnt/workspace/reme-data/snapshots`; back up that persistent directory before renaming or transferring the Studio. If ModelScope cannot identify a Docker copy automatically, set the Studio variable `STUDIO_ID` to that copy’s exact `owner/name` and restart. Requests complete after local writes. Background jobs pause during sleep. Model and storage providers may charge separately.

Before uploading, the writer freezes the candidate and checks it against a second scan of all included files. Any detected addition, deletion, rewrite, unreadable file, or incomplete Codex lineage defers the whole candidate and keeps the previous snapshot. Capture waits for Codex history recovery to finish. Continuous writes can delay publication beyond the scan interval.

An HTTP worker restart reuses the local workspace. When the container is replaced, the entry point restores the latest verified snapshot before starting ReMe. A new snapshot directory starts with an empty workspace. Abrupt container loss can discard changes made after the last restorable snapshot. Run one writer per Studio.

To publish a release to a private copy, run **Publish ReMe to Hugging Face** or **Publish ReMe to ModelScope** in your GitHub fork. Supply the release tag and private copy ID. Configure the Actions secret `HF_TOKEN` or `MODELSCOPE_API_KEY` for that platform.

Publishing overwrites the release's deployment files, including `reme.yaml`, and removes older ReMe and Studio wheels.
Keep instance settings in Secrets and Variables, and user memory in the workspace. The workflows verify the downloaded
release ZIP against its GitHub release SHA-256 digest.

The two workflows independently build and verify `reme-huggingface.zip` and `reme-modelscope.zip`. Each archive contains its own launcher and configuration plus the ReMe and Studio wheels for the release.
