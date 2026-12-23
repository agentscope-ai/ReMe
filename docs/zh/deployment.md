# 部署服务

把 ReMe 跑起来，先选两件事。**数据放在哪儿？谁来启动服务？** 在自己电脑上用，开一个终端就行。希望关掉终端后服务还在，或者要固定运行环境，可以用 Docker Compose。两种方式选一种。

下面先用 `file_system` 跑通读写，不需要模型，也不会采集对话。建议第一次用空目录。已经有数据时，先确认[工作区和存储方式](./file_system.md)，切换前做一次[备份](./backup.md)。

<a id="本地服务"></a>

## 在本机启动 {#local}

[安装 ReMe](./installation.md) 后，进入准备存放数据的目录。在终端一执行，记下打印的路径。服务会一直占用这个终端。

```bash
pwd
reme start config=file_system workspace_dir="$PWD/.reme"
```

在终端二激活同一个 Python 环境。第一条确认本机发现的进程和端口，第二条看组件是否启动，第三条确认能读项目目录。新工作区里还没有项目很正常。

```bash
reme find_reme
reme health_check
reme shell cmd="ls remefs://project"
```

默认地址是 `127.0.0.1:2333`。停止时在终端一按 Ctrl+C，等进程退出。下次仍用原来的路径。**一个工作区同时只交给一个服务。** 如果要再开一个，给它独立目录和空闲端口，见[多实例排查](./troubleshooting.md#connection)。

## 用 Docker Compose 启动 {#docker-compose}

在含有 [docker-compose.yml](../../docker-compose.yml) 的仓库根目录操作。下面用 Bash、Python 和 Docker Compose。先确认 `docker compose version` 能运行，Docker 引擎已启动。如果刚才本机服务还占着端口或工作区，先停掉它。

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

每次新开终端都先执行两行 `export`。`REME_ENV_FILE` 告诉容器从哪里读配置，`--env-file` 告诉 Compose 用哪份文件解析端口和挂载。`config -q` 只检查配置，不会打印整份令牌文件。

```bash
export REME_ENV_FILE="$HOME/.config/reme/compose.env"
export REME_UID="$(id -u)" REME_GID="$(id -g)"
docker compose --env-file "$REME_ENV_FILE" config -q
docker compose --env-file "$REME_ENV_FILE" up --build -d
docker compose --env-file "$REME_ENV_FILE" ps
```

第一次需要构建镜像。刚启动时可能看到 `starting`，等一会儿再看 `ps`。看到 `healthy` 后，先在容器内查一次。宿主机不需要安装 ReMe 就能执行这条。

```bash
docker compose --env-file "$REME_ENV_FILE" exec -T reme reme health_check
```

如果宿主机也装了 CLI，再从外面连一次。下面只读取上面生成的令牌，限这次调用使用。两边都返回 `healthy`，说明服务运行正常，宿主机的端口和令牌也对上了。

```bash
REME_API_TOKEN="$(sed -n 's/^REME_API_TOKEN=//p' "$REME_ENV_FILE")" \
  reme health_check port=2333
```

### 3. 看日志、停服务、重新启动

只看最近的日志用第一条。需要备份时执行第二条，等容器退出。第三条用已有镜像重新启动，仍挂载原来的目录。

```bash
docker compose --env-file "$REME_ENV_FILE" logs --tail=80 reme
docker compose --env-file "$REME_ENV_FILE" down
docker compose --env-file "$REME_ENV_FILE" up -d
```

`down` 会移除这个 Compose 项目的容器和网络，宿主机上挂载的文件还在。升级前先备份，记录旧镜像和配置。用本地源码构建时重新执行 `up --build -d`。使用已发布的镜像时，在环境文件里指定 `REME_IMAGE`，依次执行 `pull` 和 `up --no-build -d`，都带上同样的 `--env-file`。

<a id="配置来源"></a>

## 要换端口、换目录，改哪里？ {#settings}

| 需求 | Compose 环境文件里的设置 |
| --- | --- |
| 宿主机 2333 被占用 | `REME_PUBLISHED_PORT=2444`，外部 CLI 改用 `port=2444`。容器内的 `REME_PORT` 可以保持 2333。 |
| 已有数据在另一块盘 | `REME_DATA_DIR=/srv/reme-data`。先确认目录存在且内容正确。换挂载不会搬数据。 |
| 使用自己的 YAML | 在 `services.reme.volumes` 里追加 `./config.yaml:/etc/reme/config.yaml:ro`，再设 `REME_CONFIG=/etc/reme/config.yaml`。 |

改完配置再执行 `up -d`。默认只在宿主机的回环地址发布端口。要给同事使用，先确定网络访问范围、加密连接和[服务权限](./runtime.md#token)。

## 还想自动整理会话？ {#capture}

本机直接按[体验上下文](./quick_start_context.md)配置模型和采集目录。容器还需要多做一步。**宿主机上有日志，容器里不一定看得到。** 默认只挂载工作区。

例如，在原来的 `volumes` 列表里追加 `/host/approved/sessions:/logs/codex:ro`，保留 `/data`。把左边换成允许读取的宿主机目录，在环境文件中设 `REME_CODEX_SESSIONS=/logs/codex`。Claude Code 对应 `REME_CLAUDE_PROJECTS`。按所选后端修改 `REME_CONFIG` 和模型配置，确认容器能访问模型地址，再按[采集检查](./connector.md#check)验证。

[容器启动脚本](../../scripts/reme_container.py)负责把环境变量转换成启动参数。[健康检查](../../reme/steps/system/health_check.py)只检查组件是否启动。正式交给别人用之前，建议再[写入并读回一份测试笔记](./quick_start.md#notes)，重启后用相同路径确认它还在。

## 哪些数据需要保留

升级或换机器前，先记下工作区路径、存储方式和镜像。用远端存储时，挂载到 `/data` 的目录只是备份的一部分。按[备份清单](./backup.md#scope)核对后再停写。

## 检查与恢复

重启后发现笔记不见了，先核对[工作区和挂载](./troubleshooting.md#workspace)。确认确实要从备份恢复时，先[在新目录验收副本](./backup.md#restore)，保留原目录直到核对完毕。
