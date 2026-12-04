---
title: ReMe Studio
sdk: docker
app_port: 7860
license: apache-2.0
---

# ReMe Studio

On the Studio page, select **Duplicate**, choose **Private**, and select free CPU. Add `LLM_API_KEY` to the copy’s Secrets, restart it, and open ReMe Studio. The Docker image installs dependencies from the Huawei Cloud PyPI mirror.

For speech recognition and synthesis, add `DASHSCOPE_API_KEY` to Secrets and set the Variable `REME_SPEECH_ENABLED=true` before restarting.

The workspace persists at `/mnt/workspace/reme-data`. Back it up before renaming or transferring the Studio. If ModelScope cannot identify your copy, set the Variable `STUDIO_ID` to its exact `owner/name` and restart.

For API access, use the endpoint shown by ModelScope and send your platform token in `Authorization: Bearer <token>`. If you set the optional `REME_API_TOKEN` secret, also send it in `X-ReMe-API-Token`.

Use **Publish ReMe to ModelScope** in your GitHub fork to upgrade a private copy. Supply the release tag and your copy ID.

Codex writes active sessions to `/tmp/reme-runtime/codex`. ReMe saves verified immutable checkpoints under the workspace at `metadata/codex-snapshots/` and restores them before chat and background tasks start. Run a single worker for this workspace.

When upgrading a copy that kept Codex history in the workspace’s `.codex/` directory, back up that directory first. The checkpoint store starts with new sessions. Earlier transcripts remain in `.codex/`.
