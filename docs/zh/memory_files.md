# 读写笔记

<a id="读写记忆文件"></a>用一份草稿记录 42 号邮件重复投递的原因。你会先写下待办，查过日志后只改一行，再加上便于搜索的标签。

按[工作区与存储](./file_system.md)启动演示服务。下面的命令都在终端二执行，用独立的 `project/mail-practice/` 目录，不影响后面 Shell 和 Python 用的 `mailer` 笔记。

## 1. 新建一份草稿 {#draft}

```bash
reme shell <<'SH'
dir=remefs://project/mail-practice
mkdir -p "$dir"
set -C && cat <<'NOTE' > "$dir/draft.md"
Mail 42 arrived twice.
TODO check the server log
NOTE
SH
```

`mkdir -p` 准备目录，`set -C` 让 `>` 只创建新文件。写入成功时没有输出，下一条 `cat` 会读回草稿。**如果文件已存在，请停在这一步。** 先检查原文，或换一个空目录。

```bash
reme shell cmd="cat remefs://project/mail-practice/draft.md"
```

```text
Mail 42 arrived twice.
TODO check the server log
```

## 2. 只改一行 {#patch}

查过日志，确认服务端在超时前就收到了请求。用[补丁](../../reme/plugins/file_system/steps/operations.py)改掉第二行。第一行只用来定位，保留它前面的一个空格。`-` 表示要去掉的原文，`+` 表示要换上的新文字。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-practice/draft.md
@@
 Mail 42 arrived twice.
-TODO check the server log
+DONE server accepted mail 42 before timeout
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mail-practice/draft.md"
```

第一行应该没变，第二行改成了 `DONE`。重复执行时，原来的 `TODO` 已经不在了。遇到找不到原文的提示，先读文件，别把补丁里的定位文字随手删掉。

## 3. 加上描述和标签 {#frontmatter}

正文留给人读。文件开头两行 `---` 之间的部分叫文件头，可以放一句话介绍、标签或审核状态。下面给刚才的草稿加三个字段。

```bash
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=description value="Why mail 42 arrived twice"
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=memory_tags 'value=["mail","retry"]'
reme update_frontmatter path=remefs://project/mail-practice/draft.md \
  key=review 'value={"done":true,"attempts":2}'
```

[`update_frontmatter`](../../reme/plugins/file_system/steps/update_frontmatter.py) 每次更新已有文件的一个顶层字段，保留其他字段的名称、值和正文。缺少文件头时会自动添加。回执包含 `path` 和 `changed`。重复提交相同的值会返回 `changed=false`，不会重写文件。

对于带字节顺序标记（BOM）的 UTF-8、UTF-16 和 UTF-32 笔记，更新时会保留原编码和标记。没有 BOM 的笔记按 UTF-8 处理。

| 想做什么 | 注意什么 |
| --- | --- |
| 加一个标签 | 先读原来的列表，把要保留的标签一起传回去。传 `[]` 会清空 |
| 让标签能被搜到 | 默认用 `memory_tags`，值传字符串数组。自己写的 `tags` 是另一个字段 |
| 只改审核次数 | 取出 `review`，改完再传整个对象。`review.attempts` 会当成一个新字段名 |
| 保存布尔值或文字 | `value=true` 是布尔值，`'value="true"'` 是文字。`value=null` 仍保留字段 |

通过 ReMe 的 Agent 工具更新索引标签时，如果模型把数组写成 JSON 字符串，工具会解析一次，再按原有规则校验。直接调用 API 时仍须传数组。其他字段中的字符串保持原样。

## 4. 一次看完目录里的笔记信息 {#list-frontmatter}

```bash
reme list_frontmatter path=remefs://project/mail-practice
```

在 `items` 里找到 `draft.md`。它的 `frontmatter` 应该包含以下内容。

```json
{
  "description": "Why mail 42 arrived twice",
  "memory_tags": ["mail", "retry"],
  "review": {"done": true, "attempts": 2}
}
```

[这个命令](../../reme/plugins/file_system/steps/list_frontmatter.py)直接读文件，只看当前目录这一层可读的 Markdown，按路径排列，不返回正文。给它完整的文件路径就只看那一篇。`frontmatter: {}` 可能是没有文件头，也可能是格式写错了。用 `cat` 可以一起看文件头和正文。

刚写完就能在这里看到标签。[按标签搜索](./memory_search.md#tags)还要等索引刷新。

## 5. 改名和删除

```bash
reme shell cmd="ls remefs://project/mail-practice"
```

`Move to` 改名时，如果新路径已存在，操作就会失败。这个例子还改写了第一句话。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-practice/draft.md
*** Move to: remefs://project/mail-practice/incident.md
@@
-Mail 42 arrived twice.
+Mail 42 arrived twice after a timeout.
*** End Patch
PATCH
reme shell cmd="cat remefs://project/mail-practice/incident.md"
```

`Move to` 紧跟 `Update File`，后面至少有一个修改块。读回新文件时，检查描述、标签和 `DONE` 那行是否都还在。

::: details 可选 · 删除刚才创建的练习文件

只在确认上一步显示的是本次练习内容、而且不打算保留时执行。删除后再看目录，`incident.md` 应该已经不在了。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Delete File: remefs://project/mail-practice/incident.md
*** End Patch
PATCH
reme shell cmd="ls remefs://project/mail-practice"
```

:::

## 一次要改好几个文件呢？ {#multiple}

::: details 可选 · 更新一份笔记，同时新建另一份

这里用[工具说明](https://reme.agentscope.io/zh/prompts#tool/apply_patch)里的补丁，把路径换到独立的练习目录。先从[快速开始](./quick_start.md#notes)复制周一的笔记。目录已经存在或复制失败时，请停在这一步。`Add File` 要求目标不存在。

```bash
reme shell <<'SH'
src=remefs://project/mailer
dst=remefs://project/mail-patch
mkdir "$dst" && cp "$src/mon.md" "$dst/mon.md"
SH
```

把追查邮件标为完成，另开一份笔记记录重试测试。

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Update File: remefs://project/mail-patch/mon.md
@@
 Mail 42 arrived twice after a timeout.
-TODO trace message 42
+DONE trace message 42
*** Add File: remefs://project/mail-patch/retry.md
+# Retry
+TODO test retry with the same message ID
*** End Patch
PATCH
```

:::

[补丁按顺序执行](../../reme/plugins/file_system/components/file_system/operations.py)。若第二个文件修改失败，第一个可能已经保存。先检查 `changed_paths`，读回相关文件，合并后只重试未完成的改动。另见 [Python 编辑示例](./python.md#edits)。

笔记文件可以用 `update_frontmatter` 改字段。对[标准摘要路径](./indexes/context.md)，[这个命令](../../reme/plugins/file_system/steps/update_frontmatter.py)会拒绝写文件头。请用 `apply_patch` 原地修改摘要正文，把标签留在主题笔记上。
