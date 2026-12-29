# Deploy the service

Use a terminal for a local session or Docker Compose to keep the service running. Both examples run only `file-system` without a model. Leave `REME_CONFIG` empty for this container default. **Run one service per workspace.** [Locate existing data](./file_system.md) first.

<a id="local-service"></a>

## Run locally {#local}

In terminal 1, [install ReMe](./installation.md#install) and [start the file service](./installation.md#file-system). Keep the launch directory open for local daemon commands.

In terminal 2, check service discovery, component health and access to the project directory. It may be empty.

```bash
reme daemon status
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
    print("REME_CONFIG=", file=f)
    print("REME_TOKEN=" + secrets.token_urlsafe(32), file=f)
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

Wait for `ps` to report `healthy`. Then check that the service returns `"ready": true` inside the container.

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

If the host has the CLI, test the published port with the token you just created.

```bash
REME_TOKEN="$(sed -n 's/^REME_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check --url http://127.0.0.1:2333
```

### 3. Inspect logs, stop and restart

Choose a command as needed. `down` removes the containers and network and leaves the host directory intact.

| Action | Command |
| --- | --- |
| Read logs | `docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme` |
| Stop the service | `docker compose --env-file "$REME_ENV_FILE" down` |
| Start with the existing image | `docker compose --env-file "$REME_ENV_FILE" up -d` |

<a id="configuration-sources"></a>

## Change ports or directories {#settings}

| Goal | Compose environment file |
| --- | --- |
| Host port 2333 is busy | Set `REME_PUBLISHED_PORT=2444` and use `--url http://127.0.0.1:2444` on the host. Leave the internal `REME_PORT` at 2333. |
| Existing data is on another disk | Set `REME_DATA_DIR=/srv/reme-data`. Check its existence and contents first. Changing mounts does not move data. |
| Use custom YAML | Append `./config.yaml:/etc/reme/config.yaml:ro` to `services.reme.volumes` and set `REME_CONFIG=/etc/reme/config.yaml`. |

Apply configuration changes with `up -d`. The published port defaults to host loopback. Before sharing access, plan network access, encrypted transport and [service permissions](./runtime.md#token).

## Enable automatic session processing {#capture}

For Codex only, put [model settings](./model_config.md) in the same environment file. Change the blank `REME_CONFIG=` to `REME_CONFIG=default` and add `REME_CODEX_SESSIONS=/logs/codex`.

Under `services.reme` in [Compose](../../docker-compose.yml), keep the `/data` mount. Append `/host/approved/sessions:/logs/codex:ro` to `volumes`, replacing the host path with the approved directory. Add this setting to the same service to disable Claude Code capture.

```yaml
command:
  - start
  - jobs.watch_claude.enabled=false
```

Validate with the earlier `config -q` command, then use `up -d` to recreate the service. The [entrypoint](../../scripts/reme_container.py) merges environment settings and startup arguments. Finish a new turn and [check capture and publication](./connector.md#check).

## Check the workspace after a restart

With SSH or SFTP storage, check the [configured remote directory](./file_system.md) as well as the local `/data` mount.

[Write test notes](./quick_start.md#notes) and read them from the same path after a restart. For missing files, [check the mount](./troubleshooting.md#workspace) first.
