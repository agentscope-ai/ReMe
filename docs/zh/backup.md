# 备份与恢复

换机器时，想保留笔记、项目绑定和处理进度，需要备份整个工作区。若使用远端存储，还要在同一次停写期间备份远端目录。

## 第一步，找到真正存数据的地方 {#scope}

先找出上次成功启动的命令、启动目录和配置文件。默认工作区是启动目录里的 `.reme`。指定过 `workspace_dir` 就用指定的路径。用 Docker Compose 时，找宿主机映射到 `/data` 的目录，默认是仓库下的 `.reme`。

| 用哪种存储 | 备份时带走什么 | 恢复时最容易漏什么 |
| --- | --- | --- |
| Local | 完整工作区，包括隐藏文件和子目录 | 只复制项目笔记，丢了会话、项目绑定和待办 |
| SQLite | 停止写入后复制完整工作区，带上数据库及同目录配套文件 | 启动时忘了选原来的存储名称，结果打开了一个新库 |
| SSH、SFTP | 本机工作区和远端配置的存储目录，两边在同一次停写期间备份 | 只换本地工作区，测试服务仍在写正式远端目录 |

例如[存储示例](./file_system.md)把 SQLite 实例叫做 `notes`，默认库就在 `storage/sqlite/notes.db`。换成别的名字，文件名也会变。服务还在运行时，不要单独复制一个 `.db` 文件当作完整备份。

### 除了笔记，还有什么要保留？

- `project/`、`session/`、`global/`、`plugin/` 里有摘要和主题笔记。保留原来的相对路径，笔记之间的链接才能对上。
- `resource/` 保存采集副本、图片、来源版本和读取位置。`agents/` 保存收件箱、项目绑定、自定义任务和提醒归档。前者记录“读到哪儿”，后者记录“处理到哪儿”。两边一起恢复，才能核对进度。
- 工作区之外的 YAML、启动脚本、环境变量和自定义插件也要留好。记录 `reme version` 的输出、镜像和实际挂载位置。令牌、模型密钥和远程登录凭据单独保管。

[索引快照](../../reme/components/index/snapshot.py)可以从源文件重建。只剩索引时，不能靠检索片段拼回原始笔记。默认配置还会[定期清理采集副本](./connector.md)，备份当天已经过期的材料需要另找获准保留的原件。

## 第二步，停写并打包 {#archive}

先记下一份笔记的路径、关键词和项目名。下面用 Bash 备份[快速开始的演示工作区](./quick_start.md#notes)。请把 `src` 换成实际路径。默认工作区是 `$PWD/.reme`，SQLite 练习用 `$PWD/.reme-shell-demo/db`。

暂停写入和同步任务。本机服务按 Ctrl+C，Compose 按[部署步骤](./deployment.md#docker-compose)执行 `down`。等服务退出后，在原启动目录检查备份来源。

```bash
src="$PWD/.reme"
ls -la "$src"
```

备份位置要在工作区外面。下面几步请在同一个终端完成。看到报错先停下检查，尤其是磁盘空间不足或文件读不了时。

```bash
umask 077
mkdir -p "$HOME/reme-backups" &&
backup=$(mktemp -d "$HOME/reme-backups/copy.XXXXXXXX") &&
tar -czf "$backup/workspace.tar.gz" -C "$src" . &&
tar -tzf "$backup/workspace.tar.gz" > /dev/null &&
echo "$backup"
```

`-C "$src" .` 会把目录里的隐藏文件也打进去。记下最后打印的位置。压缩包可能含私人对话，压缩不会加密。请把验证过的备份再存一份到受保护的另一块盘或备份服务，避免原盘损坏时两份一起丢。

## 第三步，在新目录解包 {#restore}

只解压可信的备份。换过终端时，先把 `backup` 设为上一步打印的目录。下面的解压命令只在成功时打印新目录。

```bash
mkdir -p "$HOME/reme-backups" &&
restored=$(mktemp -d "$HOME/reme-backups/check.XXXXXXXX") &&
tar -xzf "$backup/workspace.tar.gz" -C "$restored" &&
echo "$restored"
```

原目录仍在且保持停写时，确认 `src` 和 `restored` 两个路径无误，再比较文件。

```bash
diff -qr "$src" "$restored"
```

`diff` 没有输出且退出码为 0，表示文件内容一致。它不检查所有者和权限，还要确认实际运行服务的用户能读写。原盘已经丢失时，跳过 `diff`，用事先记录的笔记和查询结果验收。

## 第四步，读一份笔记，再搜一次 {#verify}

先用 `file_system` 在空闲端口上检查副本。这样不会启动会话采集和模型整理。按原来的存储方式二选一。SQLite 示例只适用于实例名为 `notes` 的库。

::: code-group

```bash [Local]
reme start config=file_system workspace_dir="$restored" service.port=2444
```

```bash [SQLite]
reme start config=file_system workspace_dir="$restored" service.port=2444 \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

:::

远端存储需要先把远端备份还原到**独立的测试目录**，再按[工作区与存储](./file_system.md)设置测试用的主机和路径。自定义目录名也要保持一致。

在终端二执行。替换为自己记下的笔记、关键词和项目。每条都带 `port=2444`，避免查到别的服务。

```bash
reme health_check port=2444 cli_json=true
reme shell port=2444 cmd="cat remefs://project/mailer/mon.md"
reme search port=2444 query=timeout path=remefs://project/mailer
reme list_context port=2444 type=project project_name=mailer
```

- 笔记里应有 `Mail 42 arrived twice after a timeout.`。文件读不到，先核对路径和后端。
- 搜索结果应包含 `mon.md`。如果索引还在重建，等[索引就绪](./memory_search.md#refresh)后再查一次。
- 备份前就有项目摘要时，核对 `project.items` 里的结论。只有两份笔记、没写 `SUMMARY.md` 时，项目列表为空也正常。

如果有[会话引用](./context.md#evidence)，用原来的 `expected_generation` 读取一次。恢复副本或重新连接 SFTP 后，存储版本可能改变。ReMe 会核对文件长度和内容摘要，确认原文未变后继续使用这条引用。原文已改写或来源已退役时，仍会返回 `source_expired`。

## 最后切换，保留退路 {#switch}

验证后停止测试服务。把确认过的备份恢复到新的正式目录，用原来的存储配置、服务端口和权限启动。Compose 修改 `REME_DATA_DIR` 后重新创建容器。先确认一份旧笔记读得出来，再开放写入。

之前开启过会话采集时，先核对新机器的日志根目录和[项目绑定](./project_memory.md)。按原来的配置启动后，再查 `reme manage_agent action=list` 和 `reme manage_reminder action=list`。别为了“从头再来”手动删除[读取位置](../../reme/components/connector/harness/journal.py)或[待处理批次](../../reme/components/inbox/batch.py)。

发现异常，先停新服务，保留新旧两份。切换后如果有人写了新笔记，先核对这些变化，再决定怎么切回，避免丢掉刚写的内容。
