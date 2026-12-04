---
title: ReMe Studio
sdk: docker
app_port: 7860
license: apache-2.0
---

# ReMe Studio

On the Studio page, select **Duplicate**, choose **Private**, and select free CPU. Add `LLM_API_KEY` to the copy’s Secrets, restart it, and open ReMe Studio. The Docker image installs dependencies from the Huawei Cloud PyPI mirror.

For speech recognition and synthesis, add `DASHSCOPE_API_KEY` to Secrets and set the Variable `REME_SPEECH_ENABLED=true` before restarting.

ReMe reads and writes the local workspace at `/tmp/reme-runtime/workspace`. A separate ModelScope process scans for changes every 30 seconds and publishes incremental snapshots to `/mnt/workspace/reme-data/workspace-snapshots`. Chat and workspace requests finish after local writes. Back up the persistent directory before renaming or transferring the Studio. If ModelScope cannot identify your copy, set the Variable `STUDIO_ID` to its exact `owner/name` and restart.

For API access, use the endpoint shown by ModelScope and send your platform token in `Authorization: Bearer <token>`. If you set the optional `REME_API_TOKEN` secret, also send it in `X-ReMe-API-Token`.

Use **Publish ReMe to ModelScope** in your GitHub fork to publish a release to your private copy. Supply the release tag and your copy ID.

A new workspace starts empty. An HTTP worker restart reuses local files. After container replacement, ReMe restores the latest verified snapshot before serving requests. Changes made after that snapshot may be lost. Use one writer per workspace.
