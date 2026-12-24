# Deploy the service

Use a terminal for a local session or Docker Compose to keep the service running. Both examples use `file_system` without a model. **Run one service per workspace.** [Locate existing data](./file_system.md) and [back it up](./backup.md) first.

<a id="local-service"></a>

## Run locally {#local}

[Install ReMe](./installation.md), then start the service in terminal one. Note the working directory.

```bash
pwd
reme start config=file_system workspace_dir="$PWD/.reme"
```

In the same Python environment in terminal two, check local discovery, component health and access to the project directory. An empty directory is fine.

```bash
reme find_reme
reme health_check
reme shell cmd="ls remefs://project"
```

The default address is `127.0.0.1:2333`. Stop with Ctrl+C in terminal one. A [second instance](./troubleshooting.md#connection) needs a separate workspace and port.

## Run with Docker Compose {#docker-compose}

Use Bash at the repository root containing [docker-compose.yml](../../docker-compose.yml). Check Python, `docker compose version` and the Docker engine. Stop any service using the same port or workspace.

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

Repeat both exports in each new terminal. `REME_ENV_FILE` selects the container environment. Compose uses `--env-file` to resolve ports and mounts. A quiet `config -q` check must pass before the build starts.

```bash
export REME_ENV_FILE="$HOME/.config/reme/compose.env"
export REME_UID="$(id -u)" REME_GID="$(id -g)"
docker compose --env-file "$REME_ENV_FILE" config -q &&
docker compose --env-file "$REME_ENV_FILE" up --build -d &&
docker compose --env-file "$REME_ENV_FILE" ps
```

Wait for `ps` to show `healthy`, then check inside the container.

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

If the host has the CLI, test the published port with the token you just created.

```bash
REME_API_TOKEN="$(sed -n 's/^REME_API_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check port=2333
```

### 3. Inspect logs, stop and restart

Choose a command as needed. `down` removes the containers and network and leaves the host directory intact.

| Action | Command |
| --- | --- |
| Read logs | `docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme` |
| Stop the service | `docker compose --env-file "$REME_ENV_FILE" down` |
| Start with the existing image | `docker compose --env-file "$REME_ENV_FILE" up -d` |

For a source upgrade, repeat `up --build -d`. For a published image, set `REME_IMAGE`, then use `pull` and `up --no-build -d` with the same `--env-file`.

<a id="configuration-sources"></a>

## Change ports or directories {#settings}

| Goal | Compose environment file |
| --- | --- |
| Host port 2333 is busy | Set `REME_PUBLISHED_PORT=2444` and use `port=2444` on the host. Leave the internal `REME_PORT` at 2333. |
| Existing data is on another disk | Set `REME_DATA_DIR=/srv/reme-data`. Check its existence and contents first. Changing mounts does not move data. |
| Use custom YAML | Append `./config.yaml:/etc/reme/config.yaml:ro` to `services.reme.volumes` and set `REME_CONFIG=/etc/reme/config.yaml`. |

Apply configuration changes with `up -d`. The published port defaults to host loopback. Before sharing access, plan network access, encrypted transport and [service permissions](./runtime.md#token).

## Enable automatic session processing {#capture}

On the host, [configure a model and log roots](./quick_start_context.md). Compose mounts only the workspace by default. For Codex, keep `/data` and add `/host/approved/sessions:/logs/codex:ro` to `volumes`. Replace the host path with the approved directory.

In the environment file, set `REME_CODEX_SESSIONS=/logs/codex`, `REME_CONFIG` and the model credentials. [Disable unused sources](./connector.md#start), restart and [check a new session](./connector.md#check). The [container entrypoint](../../scripts/reme_container.py) passes the settings to the service.

## What to keep

Before upgrading, record the image, configuration and workspace path. With remote storage, `/data` holds only part of your data. Follow the [backup checklist](./backup.md#scope).

## Diagnose and restore

[Write test notes](./quick_start.md#notes) and read them from the same path after a restart. For missing files, [check the mount](./troubleshooting.md#workspace) first. If recovery is necessary, [verify a copy in a new directory](./backup.md#restore) and keep the original.
