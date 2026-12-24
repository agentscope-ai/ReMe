# 部署服务

临时使用可以在本机启动，长期运行可选 Docker Compose。两种方式都用 `file_system`，无需模型。**同一个工作区只启动一个服务。** 已有数据时先[确认存储位置](./file_system.md)并[备份](./backup.md)。

<a id="本地服务"></a>

## 在本机启动 {#local}

[安装 ReMe](./installation.md) 后，在终端一启动服务，记下工作目录。

```bash
pwd
reme start config=file_system workspace_dir="$PWD/.reme"
```

在终端二激活同一个 Python 环境，确认能找到服务、组件已启动、项目目录可读。新目录可以为空。

```bash
reme find_reme
reme health_check
reme shell cmd="ls remefs://project"
```

默认地址是 `127.0.0.1:2333`。在终端一按 Ctrl+C 停止。需要第二个实例时，换用[独立端口和工作区](./troubleshooting.md#connection)。

## 用 Docker Compose 启动 {#docker-compose}

在有 [docker-compose.yml](../../docker-compose.yml) 的仓库根目录用 Bash 操作。确认 Python、`docker compose version` 和 Docker 引擎可用，先停掉占用同一端口或目录的服务。

### 1. 第一次准备目录和令牌

容器把数据写到 `/data`。默认对应宿主机的 `./.reme`，目录需要提前建好，运行容器的用户要能读写。把令牌文件放在仓库外面，避免提交到 Git。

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

看到 `FileExistsError` 说明文件已经存在，这一步没有改动原文件。确认这是你要用的配置，继续下一步。不要把文件内容贴到聊天或日志里。

### 2. 启动并检查

每次新开终端先执行两行 `export`。`REME_ENV_FILE` 指定容器读取的配置，`--env-file` 用于解析端口和挂载。`config -q` 静默检查配置，成功后才构建并启动。

```bash
export REME_ENV_FILE="$HOME/.config/reme/compose.env"
export REME_UID="$(id -u)" REME_GID="$(id -g)"
docker compose --env-file "$REME_ENV_FILE" config -q &&
docker compose --env-file "$REME_ENV_FILE" up --build -d &&
docker compose --env-file "$REME_ENV_FILE" ps
```

等待 `ps` 显示 `healthy`，在容器内检查服务。

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

宿主机装了 CLI 时，可以再用刚才生成的令牌验证映射端口。

```bash
REME_API_TOKEN="$(sed -n 's/^REME_API_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check port=2333
```

### 3. 看日志、停服务、重新启动

按需选择一条命令。`down` 会移除容器和网络，保留挂载的宿主机目录。

| 操作 | 命令 |
| --- | --- |
| 看日志 | `docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme` |
| 停止服务 | `docker compose --env-file "$REME_ENV_FILE" down` |
| 用原镜像启动 | `docker compose --env-file "$REME_ENV_FILE" up -d` |

从源码升级时重新执行 `up --build -d`。使用已发布的镜像时，先设置 `REME_IMAGE`，再用同一份 `--env-file` 依次执行 `pull` 和 `up --no-build -d`。

<a id="配置来源"></a>

## 要换端口、换目录，改哪里？ {#settings}

| 需求 | Compose 环境文件里的设置 |
| --- | --- |
| 宿主机 2333 被占用 | `REME_PUBLISHED_PORT=2444`，外部 CLI 改用 `port=2444`。容器内的 `REME_PORT` 可以保持 2333。 |
| 已有数据在另一块盘 | `REME_DATA_DIR=/srv/reme-data`。先确认目录存在且内容正确。换挂载不会搬数据。 |
| 使用自己的 YAML | 在 `services.reme.volumes` 里追加 `./config.yaml:/etc/reme/config.yaml:ro`，再设 `REME_CONFIG=/etc/reme/config.yaml`。 |

改完配置再执行 `up -d`。默认只在宿主机的回环地址发布端口。要给同事使用，先确定网络访问范围、加密连接和[服务权限](./runtime.md#token)。

## 还想自动整理会话？ {#capture}

本机直接[配置模型和采集目录](./quick_start_context.md)。容器默认只挂载工作区。要采集 Codex 会话，保留 `/data`，在 `volumes` 中追加 `/host/approved/sessions:/logs/codex:ro`，把左侧路径换成获准读取的目录。

在环境文件中设 `REME_CODEX_SESSIONS=/logs/codex`，选择相应的 `REME_CONFIG` 和模型凭据。按[采集指南](./connector.md#start)关闭不需要的来源，重启后[检查新会话](./connector.md#check)。[容器入口](../../scripts/reme_container.py)负责把环境设置传给服务。

## 哪些数据需要保留

升级前记录镜像、配置和工作区路径。使用远端存储时，`/data` 只包含部分数据，按[备份清单](./backup.md#scope)逐项核对。

## 检查与恢复

在测试目录[写入笔记](./quick_start.md#notes)，重启后从相同路径读回。看不到文件时先[核对挂载](./troubleshooting.md#workspace)。确需恢复时，[在新目录验证副本](./backup.md#restore)，保留原目录。
