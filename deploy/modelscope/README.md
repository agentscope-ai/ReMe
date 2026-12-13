---
title: ReMe Studio
sdk: docker
app_port: 7860
license: apache-2.0
---

# ReMe Studio

On the Studio page, select **Duplicate**, choose **Private**, and select free CPU. Add `LLM_API_KEY` to the copy’s Secrets, restart it, and open ReMe Studio. The Docker image installs dependencies from the Huawei Cloud PyPI mirror.

The hosted `studio` profile disables the Python Job because the Space can start without an instance token.

For speech recognition and synthesis, add `DASHSCOPE_API_KEY` to Secrets and set the Variable `REME_SPEECH_ENABLED=true` before restarting.

ReMe uses `Asia/Shanghai` for workspace dates and scheduled tasks by default. Change **Time zone** in Studio's workspace settings to override it.

ReMe reads and writes the local workspace at `/tmp/reme-runtime/workspace`. A separate ModelScope process scans for changes every 30 seconds and publishes incremental snapshots to `/mnt/workspace/reme-data/snapshots`. Chat and workspace requests finish after local writes. Back up the persistent directory before renaming or transferring the Studio. If ModelScope cannot identify your copy, set the Variable `STUDIO_ID` to its exact `owner/name` and restart.

For API access, use the endpoint shown by ModelScope and send your platform token in `Authorization: Bearer <token>`. If you set the optional `REME_API_TOKEN` secret, also send it in `X-ReMe-API-Token`.

Use **Publish ReMe to ModelScope** in your GitHub fork to publish a release to your private copy. Supply the release tag and your copy ID.

Publishing overwrites the release's deployment files, including `reme.yaml`, and removes older ReMe and Studio wheels.
Keep instance settings in Secrets and Variables, and user memory in the workspace. The GitHub workflow verifies the
downloaded release ZIP against its GitHub release SHA-256 digest.

A new workspace starts empty. An HTTP worker restart reuses local files. After container replacement, ReMe restores the latest verified snapshot before serving requests. Changes made after that snapshot may be lost. Use one writer per workspace.
Each candidate is frozen locally and checked against a second scan of all included files. Any detected addition, deletion, rewrite, unreadable file, or incomplete Codex lineage defers the whole candidate, retaining the previous snapshot. Capture also waits for Codex history recovery to finish. Continuous writes can delay publication beyond the 30-second scan interval.

## Local publishing and secrets

From the ReMe checkout, set `MODELSCOPE_API_KEY` to a platform token with write access. Pass a Studio ID with `--space` or a ModelScope repository or app URL with `--url`.

```sh
python deploy/modelscope/publish.py publish --space owner/name --visibility private --bundle reme-modelscope.zip
python deploy/modelscope/publish.py set-secret --space owner/name
```

Publishing without a target still selects the official public template. With an explicit target, the default is private. Use `--public` or `--visibility public` to publish a public template. Set the visibility of an existing Studio in ModelScope before publishing.

`set-secret` adds or updates `LLM_API_KEY` on a private Studio. It reads the value from the environment or prompts without displaying it in a terminal. Use `--name DASHSCOPE_API_KEY` or `--name REME_API_TOKEN` for those secrets. Restart the Studio after updating its secrets.
