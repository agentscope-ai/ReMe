# 部署服务

临时使用可以在本机启动，长期运行可选 Docker Compose。两个示例都只启动 `file-system`，无需模型。容器默认使用这种方式，`REME_CONFIG` 留空即可。**同一个工作区只启动一个服务。** 已有数据时先[确认存储位置](./file_system.md)。

<a id="本地服务"></a>

## 在本机启动 {#local}

在终端一[安装 ReMe](./installation.md#install) 并[启动文件服务](./installation.md#file-system)。本地守护进程命令也在同一启动目录执行。

在终端二确认能找到服务、组件已启动、项目目录可读。新目录可以为空。

```bash
reme daemon status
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
    print("REME_CONFIG=", file=f)
    print("REME_TOKEN=" + secrets.token_urlsafe(32), file=f)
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

等到 `ps` 显示 `healthy`，再在容器内执行以下命令，确认服务返回 `"ready": true`。

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

宿主机装了 CLI 时，可以再用刚才生成的令牌验证映射端口。

```bash
REME_TOKEN="$(sed -n 's/^REME_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check --url http://127.0.0.1:2333
```

### 3. 看日志、停服务、重新启动

按需选择一条命令。`down` 会移除容器和网络，保留挂载的宿主机目录。

| 操作 | 命令 |
| --- | --- |
| 看日志 | `docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme` |
| 停止服务 | `docker compose --env-file "$REME_ENV_FILE" down` |
| 用原镜像启动 | `docker compose --env-file "$REME_ENV_FILE" up -d` |

<a id="配置来源"></a>

## 要换端口、换目录，改哪里？ {#settings}

| 需求 | Compose 环境文件里的设置 |
| --- | --- |
| 宿主机 2333 被占用 | `REME_PUBLISHED_PORT=2444`，外部 CLI 改用 `--url http://127.0.0.1:2444`。容器内的 `REME_PORT` 可以保持 2333。 |
| 已有数据在另一块盘 | `REME_DATA_DIR=/srv/reme-data`。先确认目录存在且内容正确。换挂载不会搬数据。 |
| 使用自己的 YAML | 在 `services.reme.volumes` 里追加 `./config.yaml:/etc/reme/config.yaml:ro`，再设 `REME_CONFIG=/etc/reme/config.yaml`。 |

改完配置再执行 `up -d`。默认只在宿主机的回环地址发布端口。要给同事使用，先确定网络访问范围、加密连接和[服务权限](./runtime.md#token)。

## 还想自动整理会话？ {#capture}

例如，只采集获准读取的 Codex 日志。按[模型配置](./model_config.md)把模型参数写入前面的环境文件，将空的 `REME_CONFIG=` 改成 `REME_CONFIG=default`，另加一行 `REME_CODEX_SESSIONS=/logs/codex`。

在 [Compose 配置](../../docker-compose.yml)的 `services.reme` 下保留原来的 `/data` 挂载，在 `volumes` 列表追加 `/host/approved/sessions:/logs/codex:ro`，把左侧换成实际目录。再给同一服务添加以下启动参数，关闭 Claude Code 采集。

```yaml
command:
  - start
  - jobs.watch_claude.enabled=false
```

用前面的 `config -q` 检查，然后运行 `up -d` 重新创建服务。[容器入口](../../scripts/reme_container.py)合并环境变量和启动参数。完成一轮新对话后，[检查采集和摘要](./connector.md#check)。

## 重启后检查工作区

使用 SSH 或 SFTP 存储时，除了本机挂载的 `/data`，还要核对[配置的远端目录](./file_system.md)。

在测试目录[写入笔记](./quick_start.md#notes)，重启后从相同路径读回。看不到文件时先[核对挂载](./troubleshooting.md#workspace)。
