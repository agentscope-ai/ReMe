# 部署与恢复

## 本地服务

[快速开始](./quick_start.md)使用 `127.0.0.1:2333`。同一工作区同一时间只能由一个实例持有。用 `reme find_reme` 检查实例，用 `reme health_check` 检查当前服务。

## Docker Compose

在仓库根目录使用 Bash。提前创建可写的数据目录。以下命令为示例生成专用令牌文件，每次执行会重置该文件。保持它私有。需要 Docker Compose 和已安装的 ReMe CLI。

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

容器将 `.reme/` 挂载到 `/data`，默认只将端口发布到宿主机回环地址。客户端要使用同一令牌。另一个终端需通过安全方式设置相同的 `REME_API_TOKEN`。不要把令牌写入请求 URL 或提交到代码库。

### 配置来源

- 使用项目根目录的 `.env` 时，可从 `example.env` 复制模板，填入随机生成的 `REME_API_TOKEN`。跳过上面的专用文件步骤，直接运行 `docker compose up --build -d`。
- 使用专用文件时，`REME_ENV_FILE` 指定传入容器的变量，`--env-file` 用于解析端口和挂载。只在终端导出令牌不会将它传入容器。保持同一个终端执行后续命令。
- `REME_PUBLISHED_PORT` 是宿主机端口，`REME_PORT` 是容器端口。自定义 YAML 需要在服务的 `volumes` 中增加只读挂载 `./config.yaml:/etc/reme/config.yaml:ro`，并在环境文件中写入 `REME_CONFIG=/etc/reme/config.yaml`。
- 若选用已发布的镜像，在环境文件中设置 `REME_IMAGE`。使用相同的环境文件选项，依次运行 `pull` 和 `up --no-build -d`。

## 检查与恢复

| 现象 | 先检查 |
| --- | --- |
| 无法连接 | 容器状态、端口、进程和工作区锁 |
| 身份验证失败 | 服务与客户端的令牌是否相同 |
| 内容看得见但搜索不到 | 文件类型、预设索引范围和刷新日志 |

备份前停止写入并关闭服务。使用 Compose 时运行 `docker compose --env-file "$REME_ENV_FILE" down`。备份完整工作区，数据库后端使用一致性备份。先恢复到新的隔离目录，核对文件、权限和查询结果，再切换正式服务。
