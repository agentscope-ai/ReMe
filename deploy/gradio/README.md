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

The public homepage previews Remy Chat. Duplicate this template into a **private** Space. Select ZeroGPU on Hugging Face or an available free CPU on ModelScope.
Set `LLM_API_KEY` in the copy's Secrets, restart it, then sign in to the hosting platform and open the app.
The homepage serves ReMe Studio and the same instance serves the ReMe HTTP API.
To change the default DashScope Responses provider, set `LLM_BASE_URL` and `REME_MODEL_NAME`.

On a dedicated private copy where the host disallows nested sandboxes, the owner can set the Variable
`REME_CODEX_SANDBOX=full-access`. Commands then run with the Space process's filesystem and network access.
The default is `workspace-write`.

For API access, send your platform access token as `Authorization: Bearer <token>` to the private app.
If you set the optional `REME_API_TOKEN` secret, also send `X-ReMe-API-Token`.
The Hugging Face workspace uses `/data/reme`; mount private writable storage at `/data` for durable data. Without a writable volume, the ephemeral workspace uses `~/.local/share/reme`.
ModelScope uses `/mnt/workspace/reme-data`. Background tasks pause while the instance sleeps.
