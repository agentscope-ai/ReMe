# Deploy the service

Choose **where the data lives and how to start the service**. A terminal works well for local use. Choose Docker Compose to keep the service running after you close the terminal or to use a consistent environment. Pick one method.

Start with `file_system` for file operations without a model or session capture. Use an empty directory for a first run. For existing data, check the [workspace and storage](./file_system.md) and [back up](./backup.md) before switching.

<a id="local-service"></a>

## Run locally {#local}

[Install ReMe](./installation.md), then open the directory where you want to keep your data. Run this in terminal one, note the printed path and keep the terminal open.

```bash
pwd
reme start config=file_system workspace_dir="$PWD/.reme"
```

Activate the same Python environment in terminal two. Check the locally discovered process and port, component health and access to the project directory. An empty project listing is normal for a new workspace.

```bash
reme find_reme
reme health_check
reme shell cmd="ls remefs://project"
```

The default address is `127.0.0.1:2333`. Press Ctrl+C in terminal one and wait for exit. Restart with the same path. **Run only one service per workspace.** For another instance, choose a separate directory and free port. See [connection checks](./troubleshooting.md#connection).

## Run with Docker Compose {#docker-compose}

Run these Bash commands at the repository root containing [docker-compose.yml](../../docker-compose.yml). Have Python and Docker Compose installed. Check `docker compose version` and start the Docker engine. Stop any local service using the same port or workspace.

### 1. Prepare storage and a token once

The container writes to `/data`, mapped to `./.reme` on the host by default. Create the directory first and grant read and write access to the container user. Keep the token file outside the repository.

```bash
mkdir -p .reme "$HOME/.config/reme"
export REME_ENV_FILE="$HOME/.config/reme/compose.env"
(
  umask 077
  python - <<'PY'
import os, secrets
with open(os.environ["REME_ENV_FILE"], "x") as f:
    print("REME_CONFIG=file_system", file=f)
    print("REME_API_TOKEN=" + secrets.token_urlsafe(32), file=f)
PY
)
```

`FileExistsError` means the file already exists and this command left it unchanged. Verify it belongs to this deployment and continue. Keep its contents out of chats and logs.

### 2. Start and check

Repeat both `export` lines in a new terminal. `REME_ENV_FILE` selects the container environment file. `--env-file` lets Compose resolve ports and mounts. `config -q` validates the configuration without printing the resolved secrets.

```bash
export REME_ENV_FILE="$HOME/.config/reme/compose.env"
export REME_UID="$(id -u)" REME_GID="$(id -g)"
docker compose --env-file "$REME_ENV_FILE" config -q
docker compose --env-file "$REME_ENV_FILE" up --build -d
docker compose --env-file "$REME_ENV_FILE" ps
```

The first run builds an image. If `ps` shows `starting`, give it a moment. Once it shows `healthy`, check inside the container. This command works without a host ReMe installation.

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

If the host has the CLI, also connect from outside. This reads the generated token for one call. Two `healthy` results confirm component startup and the host port and credentials.

```bash
REME_API_TOKEN="$(sed -n 's/^REME_API_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check port=2333
```

### 3. Inspect logs, stop and restart

Use the first command to inspect recent logs. For a backup, run the second and wait for shutdown. The third reuses the existing image and data directory.

```bash
docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme
docker compose --env-file "$REME_ENV_FILE" down
docker compose --env-file "$REME_ENV_FILE" up -d
```

`down` removes this Compose project’s containers and network. The host bind mount remains. Before upgrading, back up and record the previous image and config. For a source build, run `up --build -d` again. For a published image, set `REME_IMAGE` in the environment file, then run `pull` and `up --no-build -d` with the same `--env-file`.

<a id="configuration-sources"></a>

## Change ports or directories {#settings}

| Goal | Compose environment file |
| --- | --- |
| Host port 2333 is busy | Set `REME_PUBLISHED_PORT=2444` and use `port=2444` on the host. Leave the internal `REME_PORT` at 2333. |
| Existing data is on another disk | Set `REME_DATA_DIR=/srv/reme-data`. Check its existence and contents first. Changing mounts does not move data. |
| Use custom YAML | Append `./config.yaml:/etc/reme/config.yaml:ro` to `services.reme.volumes` and set `REME_CONFIG=/etc/reme/config.yaml`. |

Apply configuration changes with `up -d`. The published port defaults to host loopback. Before sharing access, plan network access, encrypted transport and [service permissions](./runtime.md#token).

## Enable automatic session processing {#capture}

For local use, [configure a model and log roots](./quick_start_context.md). Containers need an extra step. **Host logs must be visible inside the container.** The default mount covers only the workspace.

For example, append `/host/approved/sessions:/logs/codex:ro` to the existing `volumes` list, keeping `/data`. Replace the left side with the approved host directory and set `REME_CODEX_SESSIONS=/logs/codex`. Use `REME_CLAUDE_PROJECTS` for Claude Code. Set `REME_CONFIG` and model credentials for your backend, verify that the container can reach the model, then [check capture](./connector.md#check).

The [container entrypoint](../../scripts/reme_container.py) turns environment variables into startup arguments. [Health checks](../../reme/steps/system/health_check.py) report component startup. Before handing over a deployment, [write and read a test note](./quick_start.md#notes), restart, and read the same path again.

## What to keep

Before upgrading or moving, record the workspace path, storage backend and image. With remote storage the directory mounted at `/data` is only part of the backup. Review the [backup checklist](./backup.md#scope) before pausing writes.

## Diagnose and restore

If notes disappear after restart, [check the workspace and mounts](./troubleshooting.md#workspace). If a restore is needed, [test the copy in a new directory](./backup.md#restore) and keep the original until verification is complete.
