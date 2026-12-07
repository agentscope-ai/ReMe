---
title: ReMe Studio
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.29.1
python_version: "3.12"
app_file: app.py
license: apache-2.0
suggested_hardware: zero-a10g
---

# ReMe Studio

The public homepage previews Remy Chat. Duplicate this template into a **private** Space. Select ZeroGPU.
Set `LLM_API_KEY` in the copy's Secrets, restart it, then sign in to the hosting platform and open the app.
The homepage serves ReMe Studio and the same instance serves the ReMe HTTP API.
To change the default DashScope Responses provider, set `LLM_BASE_URL` and `REME_MODEL_NAME`.
For speech recognition and synthesis, add `DASHSCOPE_API_KEY` to Secrets and set the Variable `REME_SPEECH_ENABLED=true` before restarting.

ReMe uses `America/New_York` for workspace dates and scheduled tasks by default. Change **Time zone** in Studio's workspace settings to override it.

On a dedicated private copy where the host disallows nested sandboxes, the owner can set the Variable
`REME_CODEX_SANDBOX=full-access`. Commands then run with the Space process's filesystem and network access.
The default is `workspace-write`.

For API access, send your platform access token as `Authorization: Bearer <token>` to the private app.
If you set the optional `REME_API_TOKEN` secret, also send `X-ReMe-API-Token`.
Set the Variable `REME_HF_BUCKET` to a private Hugging Face Storage Bucket ID and add `REME_HF_BUCKET_TOKEN` as a Secret with read and write access to that bucket. The backup process uses the token to access the Bucket API. The Studio worker runs without it.

ReMe runs in `/tmp/reme-runtime/workspace`. It restores the latest verified backup from the bucket’s `snapshots/` prefix on a cold start. A separate process scans every 30 seconds and publishes incremental snapshots. ReMe and Codex operate on local disk. The backup preserves workspace files and native Codex rollouts and rebuilds Codex indexes after restore.
Each candidate is frozen locally and checked against a second scan of all included files. Any detected addition, deletion, rewrite, unreadable file, or incomplete Codex lineage defers the whole candidate, retaining the previous snapshot. Capture also waits for Codex history recovery to finish. Continuous writes can delay publication beyond the scan interval; container loss can discard changes after the last recoverable snapshot.
Background tasks pause while the instance sleeps.

Use **Publish ReMe to Hugging Face** in your GitHub fork to upgrade a private copy. Supply the release tag and your copy ID.

Publishing overwrites the release's deployment files, including `reme.yaml`, and removes older ReMe and Studio wheels.
Keep instance settings in Secrets and Variables, and user memory in the workspace. The GitHub workflow verifies the
downloaded release ZIP against its GitHub release SHA-256 digest.

## Local publishing and secrets

From the ReMe checkout, set `HF_TOKEN` to a platform token with write access. Pass a Space ID with `--space` or a Hub repository or `hf.space` app URL with `--url`.

```sh
python deploy/huggingface/publish.py publish --space owner/name --visibility private --bundle reme-huggingface.zip
python deploy/huggingface/publish.py set-secret --space owner/name
```

Publishing without a target still selects the official public template. With an explicit target, the default is private. Use `--public` or `--visibility public` to publish a public template. Set the visibility of an existing Space in Hugging Face before publishing.

`set-secret` adds or updates `LLM_API_KEY` on a private Space. It reads the value from the environment or prompts without displaying it in a terminal. Use `--name DASHSCOPE_API_KEY` or `--name REME_API_TOKEN` for those secrets.
