# remefs:// 虚拟文件系统重构方案

状态：待实施方案。依据 2026-12-11 的当前工作树；本文没有表示下列接口已经实现。

目标：给 ReMe 的文件工具建立统一的逻辑地址。Agent 使用 `remefs://workspace/digest/a.md`，文件服务负责授权和选择存储，本地后端负责安全访问真实文件。更换 workspace 的位置不需要改工具里的逻辑地址。

## 1. 建议采用的整体设计

| 决策 | 建议 |
| --- | --- |
| 公共路径 | 文件参数统一使用 `remefs://<namespace>/<path>`。首轮内置 `workspace` 命名空间。 |
| URI 含义 | namespace 是当前 FileSystem 实例里的逻辑名称，不是服务器地址、组件名、用户身份或后端类型。 |
| 组件 | 一个 `FileSystem` Component 持有引擎、命名空间表、后端、活动调用与共享限额。 |
| 存储 | 当前 `LocalFileSystem` 下沉为内部的 `LocalBackend`；存储原语与工具执行分开。 |
| 内部路径 | 使用不可变的结构化路径，不在业务代码里拼接或裁剪 URI 字符串。 |
| 权限 | 命名空间相同，并且路径分量满足授权关系；每次调用使用独立 `CallScope`。 |
| 首轮交付 | 完成 URI、LocalBackend、六个已有 Step、受限 shell、Python RPC 和所有路径输出的改造。 |
| 后续扩展 | 新后端实现统一存储原语，配置绑定到新命名空间。 |

首轮只实现现有本地文件能力的 URI 化。未来 SSH、S3、数据库文件后端有明确接入点，但不在本轮实现。

如果永远只访问一个 workspace，在入口增加 URI 转换也能工作。本方案建议同时拆出 Backend，是因为当前每个 LocalFileSystem 都持有整套引擎和工具执行器；文件服务与存储分开以后，同一次调用才能在统一授权和预算下操作不同 namespace，新增后端也不需要再创建一整套工具运行时。

## 2. 当前实现与实际缺口

| 当前位置 | 已有能力 | 重构点 |
| --- | --- | --- |
| [base.py](reme/components/file_system/base.py) | read/write/edit/view_image/shell/python、引擎、调用登记与清理；同时声明存储原语 | 收敛为文件服务组件；存储原语移到 Backend。 |
| [local.py](reme/components/file_system/local.py) | 目录句柄、no-follow、锁、流式 I/O、条件写入、原子发布 | 保留这些行为，改成接收后端相对路径，不持有 shell、PythonRunner 或 RustEngine。 |
| [_core/context.py](reme/components/file_system/_core/context.py) | workspace 相对路径校验、CallScope、预算、Journal | 路径、权限、调用状态分开；Journal 使用结构化逻辑路径。 |
| [_core/files.py](reme/components/file_system/_core/files.py) | 所有操作共同使用的授权视图 | 加入命名空间解析和后端路由；成为逻辑路径与后端路径的唯一边界。 |
| [_core/executor.py](reme/components/file_system/_core/executor.py) | AST 预检、变量、glob、管道和重定向 | 按参数角色识别路径；不能对文本参数统一做 URI 校验或 glob。 |
| [_core/commands/](reme/components/file_system/_core/commands/) | 文件、文本与时间命令 | 替换字符串路径拼接、basename/dirname/relpath 和默认 `.`。 |
| [_core/python_bridge.py](reme/components/file_system/_core/python_bridge.py) | 同一调用内的 Python RPC、分页搜索 | 路径参数和结果统一 URI；分页继续绑定原调用。 |
| [steps/file_system/_base.py](reme/steps/file_system/_base.py) | 请求验证、可信 scope、标准 Response | 使用同一 URI 类型；适配框架已有的 `_allowed_paths`。 |
| [schema/shell.py](reme/schema/shell.py) | 请求和结果模型 | 文件地址字段换成共享 URI 类型，JSON 中仍表现为字符串。 |
| [config/file_system.yaml](reme/config/file_system.yaml) | 六个 Job 的配置、参数和授权 | 更新组件结构、完整 URI 授权、参数说明和示例。 |

当前 `logical_path()` 会把 `remefs://workspace/a.md` 当相对字符串，经过 `PurePosixPath` 得到 `remefs:/workspace/a.md`。因此不能简单删除前缀后继续使用现有字符串规则。

另一个改造点是全局 `fs.capabilities`：有多个命名空间以后，能力属于目标后端，必须按目标路径取得。

## 3. 地址协议

### 3.1 基本形式

```text
remefs://workspace/
remefs://workspace/digest/a.md
remefs://workspace/resource/report.pdf
```

`workspace` 首轮映射到 Application 的 workspace。未来可以配置其他 namespace，但 URI 中不写入 `local`、`s3`、磁盘盘符或 bucket 凭据。

namespace 的作用域是当前 FileSystem 实例。同一个 URI 在两个独立服务中不代表同一份文件；它本身不携带服务定位或访问凭据。一个实例里 namespace 必须唯一，运行期间绑定不变。

### 3.2 输入和规范化规则

| 项目 | 规则 |
| --- | --- |
| Scheme | 接受小写 `remefs://`；其他协议明确报错。 |
| namespace | 小写 ASCII，建议 `[a-z][a-z0-9_-]{0,62}`；拒绝用户名、密码、端口及编码后的 namespace。 |
| 根路径 | 标准输出为 `remefs://workspace/`；输入省略最后的 `/` 时规范成根。 |
| 分隔符 | 只有 `/`；拒绝反斜杠，包括编码后的反斜杠。 |
| 普通路径 | 有 namespace 的完整 URI；显式相对路径、`/tmp/a`、`C:\a`、UNC、`~` 均拒绝。 |
| 路径分量 | 拒绝 `.`、`..`、中间空分量；非根的结尾 `/` 可去掉，不依赖末尾 `/` 判断类型。 |
| 查询和片段 | 拒绝 query 和 fragment；文件名里的 `?`、`#` 必须编码。 |
| 编码 | 允许输入中文；百分号转义必须有效，按 UTF-8 严格解码一次；拒绝 NUL 和控制字符。 |
| 输出 | 路径分量按 UTF-8 百分号编码，保留 ASCII 非保留字符；转义使用大写十六进制。 |
| 编码后的分隔符 | `%2F`、`%5C` 拒绝，不能在解码后产生新的路径层级。 |
| Unicode/大小写 | URI 层保留字符，不做大小写折叠或 Unicode 归一化。 |
| 长度 | URI 的 UTF-8 输入和标准输出均有明确上限，建议先使用 4096 字节；超过返回 invalid_path。 |

解析顺序固定为：检查原始控制字符 → 拆 scheme/namespace/path → 按 `/` 分段 → 各段严格解码一次 → 校验 → 构造路径值。

不能先整体解码再分段，也不能把解码结果送入另一轮 URI 解码。`%252e%252e` 只代表字面文件名 `%2e%2e`，后端不能再次解码。

例如：

```text
输入：remefs://workspace/digest/会议 1.md
输出：remefs://workspace/digest/%E4%BC%9A%E8%AE%AE%201.md

输入：remefs://workspace/digest/%2e%2e/secrets
结果：invalid_path
```

URI 有效不表示底层文件名一定受支持。Windows 的设备名、冒号、尾部点/空格等由 LocalBackend 按实际平台校验并明确拒绝，不静默改名。协议层拒绝原生路径和路径穿越，后端层继续执行真实路径边界检查。

### 3.3 没有当前目录

- 显式路径必须是完整 URI；不长期同时支持相对路径和 URI。
- `ls`、`find`、`tree`、`du`、`rg` 等原来允许省略根的操作，省略时使用配置中的 `default_namespace` 根。
- `ls` 与 `ls remefs://workspace/` 等价；`ls .` 返回 invalid_path。
- `cat`、`sort` 等原来省略文件就读取 stdin 的行为保持；只有明确支持 stdin 的参数位置才接受 `-`。
- 文件名为 `-` 时使用 `remefs://workspace/-`。
- 不增加 cwd、cd、pwd 或跨调用路径状态。

## 4. 路径模型：三种身份分清楚

| 模型 | 示例 | 能出现的位置 |
| --- | --- | --- |
| `RemePath` | namespace=`workspace`，parts=`("digest", "a.md")` | 文件服务、权限、命令、搜索和 Journal。 |
| `BackendPath` | parts=`("digest", "a.md")` | 后端原语；相对于该后端固定的根。 |
| 本机路径或目录句柄 | `/Users/.../digest/a.md`、Windows handle | LocalBackend 内部。 |

建议在 `reme/schema/file_path.py` 定义不可变的 `RemePath`、`BackendPath` 和 Pydantic 的 URI 字段适配。这个模块不依赖 Component。

```python
@dataclass(frozen=True)
class RemePath:
    namespace: str
    parts: tuple[str, ...]

    # 以下是待实现接口，不是当前 API。
    # parse_uri(raw), to_uri(), name, parent, is_root
    # child(name), is_within(root), relative_to(root)
```

构造函数也必须校验；不能通过直接构造对象绕过 parse_uri 的约束。`child(name)` 接收一个已经解码的文件名，不接受 URI、分隔符或多个分量。

`is_within()` 先比较 namespace，再比较分量前缀。根的 parent 仍是自身；跨 namespace 的 relative_to 明确失败。

JSON 请求和响应仍使用字符串；Pydantic 在 Python 内部得到 RemePath，并统一序列化为标准 URI。Job parameters 同步声明字符串约束和示例，最终合法性仍由同一个解析器决定。

业务代码不对 URI 使用 `Path`、`PurePosixPath`、`posixpath.join`、字符串切片或 `startswith` 来判断父子关系。BackendPath 不允许隐式转换为 RemePath；必须经过 namespace 绑定。

URI 在参数边界解析，内部复用结构化值，只有生成结果或文件标签时序列化；遍历时用 child(name) 构造子路径，避免反复编解码。保留现有流式和有界 I/O，不因为增加 URI 层而整文件收集数据。新增别名检测的 I/O 成本需要实测，不提前宣称性能改善。

## 5. 组件和存储后端

```mermaid
flowchart TD
    STEP[六个文件 Step / 标准 Job / HTTP / MCP] --> FS[FileSystem Component]
    FS --> OPS[共享 Operations / 受限 shell / Python RPC]
    OPS --> VIEW[ScopedFileOps: URI 路径、授权、预算、Journal]
    VIEW --> NS[NamespaceTable: 选择后端并转换 BackendPath]
    NS --> LOCAL[LocalBackend]
    NS -. 后续 .-> OTHER[其他 Backend]
    LOCAL --> DISK[workspace 文件与目录句柄]
    OPS --> ENGINE[RustEngine: 字节流和文件标签]
```

当前 BaseFileSystem 的公共编排收敛为一个注册的 `FileSystem`，仍使用 `ComponentEnum.FILE_SYSTEM`，建议注册 backend 名称为 `virtual`。Step 的 Ref 改为 FileSystem。

内部的 NamespaceTable、Backend、Parser、Executor 和 Scope 不是新的应用 Component；生命周期由 FileSystem 统一拥有。FileStore、全文索引和图索引仍是各自原有职责。

### 5.1 后端原语

把当前抽象原语移到 `backends/base.py`，保留已有语义：

| 原语 | 契约 |
| --- | --- |
| start / close | 打开、关闭根句柄和自有客户端；关闭前请求已经收尾。 |
| stat / iterdir | 返回后端相对路径的条目信息；枚举保持有界、流式。 |
| read_bytes | 分块返回数据；保留读取过程中的变更检测。 |
| write_bytes | 支持 any/missing/version 条件、同目录暂存、可靠发布、变更回执。 |
| mkdir / rmdir | 保留 parents、空目录和禁止删除后端根的规则。 |
| rename | 声明原子能力；不把非原子行为伪装为原子成功。 |
| unlink | 保留 expected_version。 |
| set_times | 后端可选能力；不支持时明确失败。 |

不为每个 shell 命令新增后端方法。`append`、`edit`、搜索、编码和文本计算继续由公共层组合原语。

### 5.2 NamespaceBinding

一个绑定包括 namespace、backend 实例、只读属性。NamespaceTable 只负责已校验路径的分发，不重新实现 URI 解析，也不负责授权。

首轮 LocalBackend 的 root 仍是 workspace 内的受信任相对目录，默认 `.`；请求不能配置它。不要为支持 URI 额外开放 workspace 外文件访问。

同一实例的多个本地 namespace 不允许根相同或互相包含，避免同一文件经不同别名绕过锁、只读策略和自我复制检查。验证属于启动阶段；发现冲突直接失败。未来要支持重叠视图，需要先设计共享后端身份和授权规则。

backend 工厂使用受信任配置和显式注册表；请求里的 namespace 只能选择已存在的绑定，不能创建连接、指定模块或切换 root。

### 5.3 生命周期和限额

1. 启动前验证 URI/config、default_namespace、namespace 唯一性和本地根边界。
2. 启动一个 RustEngine，再依次启动内部后端；失败时逆序关闭已经打开的资源。
3. 每次公共调用创建 ExecutionContext，复用同一引擎和整个组件的并发、读写、输出及时间预算。
4. 多 namespace 操作也只能消耗这一份调用预算，不能每个后端重新获得一份额度。
5. 后端 I/O 并发仍受整个 FileSystem 的 max_concurrent_operations 约束；后端保留自己需要的路径锁。
6. 关闭时拒绝新调用，停止并等待活动请求、RPC、流和提交中的写入，再逆序关闭后端和引擎。

## 6. ScopedFileOps 是唯一的访问边界

一次 read 的固定流程：

```text
ReadRequest.path → RemePath
→ CallScope.require(path)
→ NamespaceTable.resolve(path)
→ LocalBackend.read_bytes(BackendPath)
→ 编码/行选择
→ ReadResult.path = 标准 URI
```

ScopedFileOps 负责：授权、解析后端绑定、检查只读和能力、计费、调用原语、把结果重新绑定回逻辑路径、记录成功变更。

后端返回 `BackendFileInfo`、`BackendMutationReceipt`，它们只含 BackendPath。公共视图返回逻辑 `FileInfo`、`MutationReceipt`，使用 RemePath。两层可以共用无路径的属性类型，但不让一个 `path: str` 在不同位置含义不同。

后端异常中的部分成功路径也必须重新绑定。即使取消发生在发布期间，最后的 changed_paths 仍要准确指向已完成的逻辑变更。

后端能力按路径获取，例如 `files.capabilities(path)`。`du` 的去重身份使用 `(backend_instance_id, file_id)`，不能把来自不同后端的同名 file_id 当成同一文件。

逻辑锁使用 RemePath；本地发布锁继续使用后端目标身份。对于大小写或 Unicode 不敏感的本地卷，LocalBackend 需要检测实际条目拼写：不匹配的已有路径别名明确拒绝，创建时的名称碰撞明确失败，不能让不同 URI 绕过同一目标的锁。此项需要 Windows/macOS 的真实文件系统测试。

## 7. 权限与框架上下文

### 7.1 CallScope

```yaml
read_paths:
  - remefs://workspace/daily
  - remefs://workspace/digest
  - remefs://workspace/resource
  - remefs://workspace/project
write_paths:
  - remefs://workspace/daily
  - remefs://workspace/digest
  - remefs://workspace/project
```

- 配置中的 read_paths/write_paths 解析成结构化授权，write 必须包含于 read。
- namespace 相同且分量前缀匹配才授权；`digest` 不覆盖 `digest-private`。
- 当前请求的允许范围与 Step 配置取交集，不取并集；commands、ops 和停止事件继续属于当前调用。
- namespace 只读、Step 不可写、请求限制不可写，只要任一成立就拒绝写入。
- 授权范围内条目的祖先可作导航；沿用当前裁剪元数据的行为，不能通过根目录看到未授权兄弟分支。
- 所有 namespace 的根都禁止删除和 rename；未知或未授权 namespace 不回退默认 workspace。

### 7.2 `_allowed_paths` 必须显式适配

框架已有 `_allowed_paths` 仍被旧 file_io、Proactive 和 Evolve 工作流使用，里面可能是 workspace 相对路径或 workspace 内的绝对路径，不能让整个框架突然改为解析 URI。

在 FileSystemStep 的可信上下文边界增加适配：

1. `_allowed_paths` 缺省或 None 表示没有额外收窄；空集合表示全部拒绝。
2. 有约束时校验类型和每个原生 workspace 路径；拒绝越界、home-relative 和非法条目，任何非法约束都拒绝整个范围。
3. 使用受信任的 workspace 绑定，把原生路径映射为该 namespace 内的 RemePath；不通过字符串替换猜测 namespace。
4. 保留已有文件为 exact、已有目录为 subtree、缺失条目为 subtree 的粒度，内部用 PathGrant 表达，随后与 Step scope 取交集。
5. 当前工作流约束仅覆盖 workspace 本地绑定；若 FileSystem 没有可映射的绑定，则拒绝，不能把同名相对路径授权给其他后端。

这是现有框架上下文到新组件的明确边界；公开文件参数仍只接受 URI。请求模型继续禁止 root/backend/file_system/scope 等扩权字段，HTTP 和 MCP 都经过同一个 Step。

## 8. shell：保留命令，统一路径语义

### 8.1 按参数角色处理

```text
cat remefs://workspace/digest/a.md
rg -n 'TODO.*' remefs://workspace/digest
rg -g '*.md' TODO remefs://workspace/digest
cat remefs://workspace/resource/a.txt > remefs://workspace/digest/a.txt
```

要在命令计划中明确区分路径、路径模式、正则、程序、普通文本和 stdin。实现顺序为：分词 → 命令/参数角色识别 → 按角色展开变量和路径 glob → 构造执行计划 → 授权和执行。

不要对所有 argv 统一尝试 glob 或 URI 解析。比如 rg 的 `TODO.*`、sed/awk/jq 的程序、write --content、edit --old/--new 都是内容。`test -n` 是字符串，`test -f` 才是文件地址。

Registry/Spec 和 NativePlan 共同提供一个参数角色分类结果，预检和执行复用；不要在两处各维护一份路径参数位置表。

动态循环参数的预检保留语法和命令检查，不能把现有 `__reme_loop_value__` 占位符送入 URI 解析器。实际变量值展开后、任何 I/O 之前仍要解析并重新授权。xargs 生成的 argv 也走这一流程，不重新解释为 shell 源码。

### 8.2 glob 与 URI 分开

- JSON read/write/edit 的 path 永远是具体地址，不自动展开模式。
- shell 增加 RemePathPattern，保留现有 lexer 的引号和 glob 标记。
- 只在 URI 的路径部分展开，scheme 和 namespace 必须是具体值；不能枚举 namespace 通配符。
- `remefs://workspace/digest/*.md` 可以展开；`%2A` 表示字面星号，不能重新变为通配符。
- 具体文件 URI 的问号必须编码；路径模式中的未引用 `?` 才表示通配符，不解释为 query。
- 先筛选授权目录再枚举；glob、递归、结果和中间缓冲继续计费。
- 首轮不增加 `**` 的递归 glob 能力，递归仍使用 find/rg；不支持的递归模式明确报错。
- `rg -g` 和 `find -name` 保留各自现有匹配规则。需要整条路径时匹配 namespace 内相对路径，不匹配 `remefs://` 前缀。

### 8.3 输出和路径辅助

| 输出或命令 | 目标行为 |
| --- | --- |
| find、rg --files、rg -l | 输出可直接再次使用的完整 URI；保留现有 NUL 分隔选项。 |
| rg/grep 行结果 | 路径标签使用标准 URI；结构化事件保留独立 path/line_number/text。不要按第一个冒号拆 URI。 |
| stat、du、校验和、多文件 head/tail、diff 标签 | 所有文件标签使用 URI。 |
| ls、tree | 保留便于阅读的名称/缩进；tree 根使用 URI；这类展示名称不充当完整地址。 |
| basename | 文件操作数必须是 URI，输出解码后的末级名称；可选 suffix 仍是普通文本。 |
| dirname | 输出父目录 URI，根的 dirname 仍是根。 |
| 用户内容 | 不改写文件正文、echo/printf 字符串或 jq 输出里的任意 path 字段。 |

RustEngine 继续处理字节流，文件标签由 Python 传入标准 URI。其现有事件使用字符串 path，原则上不需要 Rust 实现 URI 解析；必须验证搜索、awk 文件标签和 diff 等调用能无损返回这些标签。

## 9. 复制、移动和结果契约

| 操作 | 规则 |
| --- | --- |
| 多文件读取、搜索、diff | 可在已配置的多个 namespace 之间组合，复用同一调用 scope/预算。 |
| 同 namespace cp | 复用当前复制行为；目录自我复制用结构化父子关系检查。 |
| 跨 namespace cp | 使用公共层有界流复制；读源和写目标都需授权，目标能力需满足请求。 |
| mv / rename | 首轮仅允许同 namespace 且同后端；跨 namespace 在修改前明确失败，不隐式 copy+delete。 |
| expected_version | 仅用于相应后端上的具体文件；保持现有乐观检查，不能宣称跨进程原子比较交换。 |
| 多文件操作 | 继续允许明确报告部分成功；不是整个命令的事务，changed_paths 必须保留已完成变更。 |

递归操作仍逐条检查权限。静态参数错误、明显不可写目标和跨 namespace rename 应在任何修改之前检查，但并发变化仍可能让后续步骤失败。

版本能力按后端声明：Local 保留现有 token；不支持版本的后端可以读出 version=None，但收到 expected_version 时必须明确返回 unsupported_operation，不编造 token。为与现有 FileInfo.version 的可选定义一致，ReadResult.version 同步允许 None；本地后端的正常读结果仍有版本值。

公开结果保持现有字段结构；改变的是路径值：

```json
{
  "path": "remefs://workspace/digest/a.md",
  "content": "hello\n",
  "encoding": "utf-8",
  "version": "opaque-token",
  "truncated": false
}
```

```json
{
  "changed_paths": ["remefs://workspace/digest/a.md"],
  "version": "opaque-token",
  "atomic": true
}
```

read、stat、搜索、目录条目、MutationReceipt、错误详情、shell/python 的 changed_paths 必须统一。路径序列化集中到边界格式化函数，不在响应最后对任意字符串做全局替换。

保留已有错误分类；补充协议、namespace 和跨 namespace 操作的明确分类。对外不直接输出 `str(OSError)` 或后端连接异常，以免带出物理 root 或凭据；错误中的文件地址使用 URI。

| 错误码 | 场景 |
| --- | --- |
| invalid_path | URI、编码、路径分量或长度非法。 |
| unknown_namespace | 解析目标绑定失败；不列出其他 namespace。未经授权的请求仍优先返回 permission_denied。 |
| permission_denied | scope、只读或命令权限不允许访问。 |
| cross_namespace_operation | 尝试跨 namespace rename/mv。 |
| unsupported_filename | URI 合法，但目标平台不能表示该名称。 |
| path_alias_not_allowed | 通过不同大小写或 Unicode 拼写访问已有本地条目。 |
| unsupported_operation | 后端缺少请求要求的原子、版本、时间或分配量能力。 |
| file_conflict | 读取或条件发布时检测到文件变更，沿用现有分类。 |

## 10. Python RPC 和工具入口

```python
doc = reme.read("remefs://workspace/digest/a.md")
reme.write(
    "remefs://workspace/digest/a.md",
    doc.content + "next\n",
    mode="replace",
    expected_version=doc.version,
)
matches = reme.rg("TODO", paths=["remefs://workspace/project"])
```

Python SDK 继续传递 JSON 字符串，父进程使用共享请求模型解析 URI；子进程不另写一份解析器、不自行打开 workspace。

ls/find/tree 省略路径和 rg 省略搜索根时，由父进程绑定 default_namespace。修改当前 SDK 和 BrowseRequest 中的 `.` 默认值，不能在子进程硬编码另一个默认根。

分页 cursor 仍只在本次 ExecutionContext 中有效，分页不能切换查询、scope 或后端集合。read/write/edit/view_image/shell/python 六个已有 Step 保持薄适配，不新增 URL 专用 Job。

`remefs://` 不会使 Python 原生 open/Path 自动支持虚拟地址。现有隔离 Python 在 Windows 上不可用，这次地址重构也不自动解决该执行平台限制。

## 11. 配置草案

以下仅是待实施的配置形状：

```yaml
components:
  file_system:
    default:
      backend: virtual
      default_namespace: workspace
      namespaces:
        workspace:
          backend: local
          root: "."
          read_only: false
      python:
        enabled: false

jobs:
  reme_read:
    steps:
      - backend: fs_read_step
        file_system: default
        read_paths:
          - remefs://workspace/daily
          - remefs://workspace/digest
          - remefs://workspace/resource
          - remefs://workspace/project
        write_paths: []
```

FileSystemConfig/NamespaceConfig 使用严格模型，未知字段报错。Component 的 backend=virtual 与 namespace 的 backend=local 分别表示服务实现和存储实现，文档及错误中要明确区分。

同步更新 config/file_system.yaml、config/reme_shell.yaml 及 extends 后的 default/proactive 有效配置。保留 enabled、enable_serve、Job allowlist 和标准 HTTP/MCP 行为。

## 12. 建议的文件调整

| 文件 | 调整 |
| --- | --- |
| `reme/schema/file_path.py` | 新增路径值、URI 验证和序列化；不依赖 Component。 |
| `reme/schema/file_system.py` | 区分逻辑/后端条目和回执，保留能力、版本条件和错误模型。 |
| `reme/schema/file_system_config.py` | 新增严格的 FileSystem/namespace 配置模型。 |
| `reme/schema/shell.py` | 文件请求和结果采用共享路径字段，JSON 形状仍为字符串。 |
| `components/file_system/file_system.py` | 从 base.py 收敛出注册的 FileSystem 组件和统一生命周期。 |
| `components/file_system/backends/base.py` | 从 BaseFileSystem 移出存储原语合同。 |
| `components/file_system/backends/local.py` | 从 local.py 移入本地实现，保留真实 I/O 安全与一致性。 |
| `_core/namespaces.py` | NamespaceTable/Binding 和后端工厂。 |
| `_core/scope.py` | 从 context.py 移出 CallScope、PathGrant 和授权交集。 |
| `_core/context.py` | 保留调用状态、预算、取消和结构化变更 Journal。 |
| `_core/files.py` | 唯一的授权、路由、后端结果绑定边界。 |
| `_core/patterns.py`、`_core/formatting.py` | URI 路径模式、统一公共序列化。 |
| `_core/operations.py`、`search.py` | 使用结构化路径，保持行选择、编码和搜索算法。 |
| `_core/spec.py`、`executor.py`、`commands/` | 参数角色、URI glob、路径辅助与文件标签。 |
| `_core/python_bridge.py`、`python_sdk.py` | RPC 参数、默认根和返回值。 |
| `steps/file_system/_base.py` | Ref、共享模型、可信 `_allowed_paths` 适配。 |
| `components/file_system/__init__.py` | 导出和注册新的 FileSystem，移除原 LocalFileSystem 导出。 |
| config、测试、主方案文档 | 一次切换 URI，不保留两套公开路径协议。 |

当前正在修改的 view_image、transport 和注入上下文相关工作应合并进同一条最终调用链，实施时保留其他工作树改动，不回滚成旧版本。

## 13. 实施顺序

| 阶段 | 工作 | 完成条件 |
| --- | --- | --- |
| 1：路径合同 | 路径值、URI codec、授权分量关系和协议测试 | 不依赖本机文件系统也能验证所有合法/非法地址。 |
| 2：服务/后端 | FileSystem、LocalBackend、NamespaceTable、生命周期、能力路由 | 独立 workspace 上完成读写、条件冲突、启动失败和关闭测试。 |
| 3：统一视图 | ScopedFileOps、CallScope、Journal、结果与错误 | 直接 API 和假后端均只输出 URI；无入口绕过授权视图。 |
| 4：命令/RPC | 参数角色、glob、默认根、路径辅助、Python SDK/RPC | 各类路径操作数、内容参数、管道和分页行为正确。 |
| 5：接入与交付 | 六个 Step、配置、注入上下文、HTTP/MCP、文档、三端验证 | 默认和 Proactive 配置能正常装配，旧公开相对路径明确失败。 |

阶段是便于评审的提交顺序；公开入口切换作为一个完整交付发布，不能让 read 已返回 URI 而 write、shell 或 Python 仍只接受相对路径。

建议最后更新 reme_shell.md 的路径、组件、原语、配置和例子，以及 reme_shell_rust.md 的文件标签说明。Rust 计算协议只有在真实契约测试发现标签不兼容时才改动。

## 14. 验证和验收

| 范围 | 必须覆盖的行为 |
| --- | --- |
| URI | 根、中文/空格/百分号、标准化幂等、parse/serialize 往返、非法 UTF-8、原始控制字符、编码分隔符、单双重编码穿越、userinfo/port/query/fragment。 |
| 路径身份 | namespace 隔离、分量前缀、父子关系、根保护、跨 namespace relative_to、构造函数不能绕过校验。 |
| 权限 | 只读、授权交集、exact/subtree、祖先导航、非法 `_allowed_paths` 全拒绝、不能通过请求切换 root/组件。 |
| 后端边界 | 假后端只收到 BackendPath，命令只接触 RemePath；两个后端同名路径、file_id 和版本不串用。 |
| 本地平台 | POSIX no-follow、Windows reparse、防穿越、名称碰撞、大小写/Unicode 别名、条件发布和目录锁。 |
| shell | 文件参数和内容分离、引用保护、编码星号、重定向、stdin、test、basename/dirname、循环动态参数、xargs、原有命令算法回归。 |
| 搜索/Rust | URI 标签和事件无损；过滤匹配相对路径；同名文件跨 namespace 不合并；管道早停仍释放流。 |
| 结果/错误 | read/stat/list/search/mutation/error 的路径都是 URI；用户内容不替换；部分成功与取消后的变更不漏记。 |
| RPC/transport | 直接 API、Step、HTTP、MCP 使用相同验证；Python 分页不越权；view_image 仍返回原有图像结果。 |
| 生命周期 | 任一后端启动失败能回收资源；多 namespace 共用限额；组件关闭等待已提交 I/O 收尾。 |

先跑 `pytest tests/unit/file_system -q --tb=short` 和受影响的 `_allowed_paths`、Job 注入、MCP/image 用例；随后按风险跑 unit 与 pre-commit。使用真实 Rust 扩展验证标签行为，使用 tmp_path 和记录调用的假后端验证授权及路由。

三端 CI 分别验证真实本地后端；Python 执行隔离按已有平台能力运行/跳过。全部测试只能使用隔离 workspace，不能用用户的真实记忆目录。

最终验收示例：

1. URI 读取本地文件，结果仍返回同一个标准 URI。
2. read → 用 version 写回 → 再读，直接 API、shell 和 Python RPC 看到一致内容。
3. 同一份文件工具调用换一台机器、换 workspace 的物理位置，逻辑地址保持可用。
4. resource 可读不可写，digest 可写，未授权目录通过根导航也不可见。
5. 文件正文包含 `remefs://`、Windows 路径或 `path` 字段时，内容保持原样。
6. 跨 namespace cp 共享限额并报告 URI；跨 namespace mv 在任何修改前失败。
7. 超时/取消发生在写入发布时，能够判断哪些文件实际已经改变。

## 15. 数据和迁移范围

文件仍保存在原来的 workspace 位置，文件内容、目录布局、Markdown wikilink 和 frontmatter 不因为 URI 重构自动改写。

本轮切换的是新 FileSystem 能力的代码接口、配置、工具输入和结果中的路径。旧 file_io、语义 FileStore、Watcher、持久化索引键和历史会话不批量迁移；与新 FileSystem 交换路径时必须有明确转换边界。不要把 URI 化等同于整个 ReMe 已经支持远程存储。

当前 BaseFileSystem/LocalFileSystem 的直接 Python 导入、backend=local 的组件配置、相对路径输入和相对 changed_paths 都会发生明确合同变化，需要同一版本更新调用方与文档，不长期保留自动猜测的双协议分支。

已有源文件无需迁移；已有自定义配置需要改为新组件结构与 URI 授权。实施完成前，本文配置和代码示例仅作为评审草案。
