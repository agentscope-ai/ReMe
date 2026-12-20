# Deployment and recovery

## Local service

The [quick start](./quick_start.md) listens on `127.0.0.1:2333`. Only one instance can hold a workspace at a time. Discover instances with `reme find_reme` and check the selected service with `reme health_check`.

## Docker Compose

Run in Bash at the repository root. Create a writable data directory first. This example writes a dedicated token file, replacing its contents on each run. Keep it private. It assumes Docker Compose and a local ReMe CLI.

```bash
mkdir -p .reme .reme-shell-demo
umask 077
export REME_UID="$(id -u)" REME_GID="$(id -g)"
export REME_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
printf 'REME_CONFIG=file_system\nREME_API_TOKEN=%s\n' "$REME_API_TOKEN" > .reme-shell-demo/docker.env
export REME_ENV_FILE="$PWD/.reme-shell-demo/docker.env"
docker compose --env-file "$REME_ENV_FILE" up --build -d
docker compose --env-file "$REME_ENV_FILE" ps
reme health_check
```

The container mounts `.reme/` at `/data`. The published port defaults to host loopback. Use the same token in the client. In a second terminal, set `REME_API_TOKEN` securely. Keep credentials out of URLs and source control.

### Configuration sources

- For the project’s default `.env`, copy `example.env` there and set a randomly generated `REME_API_TOKEN`. Skip the dedicated file above and run `docker compose up --build -d`.
- With a dedicated file, `REME_ENV_FILE` supplies container variables and `--env-file` resolves ports and mounts. Exporting the token in the shell alone does not pass it to the container. Keep using the same shell.
- `REME_PUBLISHED_PORT` selects the host port and `REME_PORT` selects the container port. For custom YAML, add `./config.yaml:/etc/reme/config.yaml:ro` to the service’s `volumes` and set `REME_CONFIG=/etc/reme/config.yaml` in the environment file.
- To use a published image, set `REME_IMAGE` in the environment file. With the same environment options, run `pull` followed by `up --no-build -d`.

## Diagnose and restore

| Symptom | First checks |
| --- | --- |
| Connection failure | Container status, port, process and workspace lock |
| Authentication failure | Matching service and client credentials |
| Visible file missing from search | File type, indexed roots and refresh logs |

Stop writes and shut down the service before backing up. With Compose use `docker compose --env-file "$REME_ENV_FILE" down`. Back up the entire workspace and use a consistent snapshot for database storage. Restore to an isolated directory first. Check files, permissions and queries before switching over.
