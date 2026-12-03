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
