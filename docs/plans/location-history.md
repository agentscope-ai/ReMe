# ReMe Studio 位置历史开发设计

本文描述位置历史的开发和部署契约。工作区保存原始定位记录，Studio 负责采样和上报，ReMe 后端负责分片、分页和离线行政区解析。Remy 在需要位置时调用只读工具。

## 1. 产品行为

| 项目 | 首版约定 |
| --- | --- |
| 客户端 | Windows、macOS、Web、Android、iOS 共用定位记录和上报协议。 |
| 设置 | 每个已验证的 ReMe 连接有独立设置。模式为关闭、仅提问时、定时，默认关闭。定时间隔默认 60 分钟，用户可调整。 |
| 提问时 | 用户成功提交聊天请求后，按当前模式异步采样。聊天发送和回复独立于定位。 |
| 历史 | 一个工作区一份位置日志，每个 JSONL 分片最多 1000 条。历史由该工作区管理。 |
| 最近位置 | 默认读取最近 5 条，按实际采样时间倒序，可按设备过滤，带相对路径和行号。 |
| 地址 | 后端在读取时离线解析国家、省、市，数据支持时返回区县。门牌、道路和地标按需交给已配置的详细查询工具。 |

五个设备全天各每小时采一次，定时采样共 120 条每天。让多个设备共享历史时，它们需要连接同一个 ReMe 工作区。本地桌面的默认连接可直接使用本机工作区。

## 2. 工作区文件和记录

```text
<workspace>/
  location/
    000001.jsonl
    000002.jsonl
    .lock
```

每行一个 UTF-8 JSON 对象，以换行符结束。分片编号从 1 开始，文件名至少补齐六位。读写按数字编号排序。第 1001 条从第二个分片的第一行开始，已封口分片的记录及行号保持稳定。位置副本由用户在工作区管理，分片滚动只负责控制单个文件的行数。位置日志目录位于资源、日记和摘要目录之外。

### 记录字段

| 字段 | 产生方 | 约定 |
| --- | --- | --- |
| `id` | 客户端 | 每次采样生成的 UUID。离线重发和网络重试沿用同一个 ID。 |
| `device_id` | 客户端 | 本次安装或浏览器配置生成的随机 UUID，重启后复用。 |
| `platform` | 客户端 | `windows`、`macos`、`web`、`android`、`ios`。移动 App 使用原生平台值。 |
| `trigger` | 客户端 | `interval` 或 `query`。 |
| `captured_at` | 客户端 | 定位提供方给出的采样时刻，统一序列化为带 `Z` 的 UTC ISO 8601 字符串。 |
| `timezone` | 客户端 | 采样设备当时的 IANA 时区。系统取不到时为 `null`。 |
| `latitude`、`longitude` | 客户端 | WGS84 有限数值。纬度范围为 −90 到 90，经度范围为 −180 到 180。 |
| `accuracy_m` | 客户端 | 定位提供方报告的水平误差，单位是米。可用时为非负有限数值。无法提供时为 `null`。 |
| `received_at` | 后端 | 本次首次写入时的服务端 UTC 时间。 |
| `seq` | 后端 | 工作区内单调递增的写入序号，从 1 开始。 |

下列是第 1001 条的虚构示例。粗地址和地图来源属于读取结果，JSONL 保存原始记录。

```json
{"id":"4f5fde59-0786-4fbb-815a-9901ef5f70a5","device_id":"8170e966-013c-4d13-ac41-b03efa7be385","platform":"android","trigger":"interval","captured_at":"2026-12-01T09:00:00Z","timezone":"Etc/UTC","latitude":10.25,"longitude":20.5,"accuracy_m":120,"received_at":"2026-12-01T09:02:00Z","seq":1001}
```

### 写入、恢复与维护

1. 一个工作区的日志由同一个后端组件管理。组件持有跨进程排他文件锁，挡住第二个写入服务。组件内串行处理 ID 去重、分片选择和追加。调用 HTTP API 的设备可以并发上报。
2. 先校验请求，再为新记录分配序号。活动分片满 1000 条时写入下一片。分片选择、追加和索引发布在一个有序操作中完成。文件同步成功后发布索引并确认写入。使用 `complete_in_thread` 等待文件事务结束，再释放写锁。
3. 同一个 ID 和相同上报字段返回原来的写入结果。相同 ID 携带不同字段时返回冲突。即使文件写入成功后响应丢失，重试也只得到原来的一行。
4. 启动时扫描分片，重建 ID 索引、文件行号和按采样时间排序的查询视图。活动分片可以恢复因中断留下的不完整尾行。旧分片出现损坏、完整行内容非法或序号重复时，报告受影响的分片和行号，暂停该日志的写入。
5. 用户可在停止位置日志写入后备份、归档或清理，随后重启让后端重建索引。历史分页令牌在组件重启后失效。线上写入的文件权限沿用工作区文件保护。

实现时参考现有工作区路径校验、追加同步和 Inbox 跨进程文件锁。 [WorkspaceFiles](../../reme/utils/files/workspace_files.py) · [Inbox](../../reme/components/proactive/inbox/base.py)

## 3. 服务端接口

`proactive.yaml` 声明位置组件和两个 Base Job。组件可用且两个 Job 均已向服务开放时，`get_client_info` 返回 `location: {"version": 1}`。老版本或未启用的服务省略该能力，Studio 隐藏或禁用定位配置。

### `POST /location_append`

标准 Job 通过 HTTP 和启用的服务级 MCP 提供同名接口，沿用当前连接的认证。Remy 的工具列表绑定 `location_list`。

请求体是上表的客户端字段，一次提交一条。Studio 用 `get_client_info` 返回的 `workspace_dir` 填写 `expected_workspace`，服务端在目录变化时拒绝写入，客户端保留待发记录。Step 验证类型、UUID、IANA 时区、有时区的采样时间和坐标范围，存储时将采样时间规范为 UTC。HTTP 返回标准 ReMe `Response`，以下结构位于 `answer`。MCP 同名工具直接返回 `answer`。

```json
{
  "id": "4f5fde59-0786-4fbb-815a-9901ef5f70a5",
  "seq": 1001,
  "path": "location/000002.jsonl",
  "line": 1
}
```

无效记录及 ID 冲突通过 `success: false` 和 `metadata.code` 表达，错误码分别为 `location_invalid` 和 `location_conflict`。客户端丢弃这些永久失败的记录。断网、限流和磁盘写入失败时，客户端保留待发记录并退避重试。

### `POST /location_list` 和同名只读工具

用现有 Base Job 运行读取步骤，HTTP 返回标准 ReMe `Response`，以下结构位于 `answer`。在授权的 Agent 工具列表中绑定同名工具。工具与 HTTP 走同一个读取实现。

| 参数 | 默认值 | 约定 |
| --- | --- | --- |
| `offset` | `0` | 从结果集最前面跳过的条数，非负整数。 |
| `limit` | `5` | 每页条数，范围 1 到 100。 |
| `device_id` | 空 | 可选 UUID。提供时只返回该设备。 |
| `snapshot` | 空 | 第一页可省略。后续页面传回同一令牌并保持过滤条件相同。 |

结果按解析后的采样时刻倒序，同一时刻按 `seq` 倒序。首次读取固定当时最大 `seq`，再分页。即使有设备补传更早采到的记录，它也只在更新快照后出现。页面越过最后一条时返回空数组，`next_offset` 为 `null`。过期或不匹配的快照通过 `metadata.code=snapshot_invalid` 报错，`answer` 提示重新读取第一页。客户端在现有 Job 错误映射中识别该错误并重新分页。

`items` 的每项包含原始记录、工作区相对路径、从 1 开始的行号和可空的 `area`。以下示例为过滤到单个设备后的结果。示例名称、坐标和 ID 均为虚构。

```json
{
  "snapshot": "opaque-snapshot-token",
  "next_offset": null,
  "items": [
    {
      "record": {
        "id": "4f5fde59-0786-4fbb-815a-9901ef5f70a5",
        "device_id": "8170e966-013c-4d13-ac41-b03efa7be385",
        "platform": "android",
        "trigger": "interval",
        "captured_at": "2026-12-01T09:00:00Z",
        "timezone": "Etc/UTC",
        "latitude": 10.25,
        "longitude": 20.5,
        "accuracy_m": 120,
        "received_at": "2026-12-01T09:02:00Z",
        "seq": 1001
      },
      "path": "location/000002.jsonl",
      "line": 1,
      "area": {
        "region": "示例省",
        "city": "示例市",
        "district": null,
        "level": "city",
        "dataset_version": "example-v1"
      }
    }
  ]
}
```

授权的工作区文件工具可以用 `path` 和 `line` 核对 JSONL 原文。文件读取应继承现有工作区路径限制和读取上限。Agent 查阅位置时关注采样时间、设备和误差。询问当前设备的位置时，用当前设备的 `device_id` 过滤，条件不明确时说明结果来自哪个设备。聊天期间发起的异步上传可能晚于本轮工具调用，此时模型只能描述最近一条已提交记录。

应用组件负责日志，两个 Step 负责请求校验及响应。 [位置组件](../../reme/components/location/base.py) · [位置 Steps](../../reme/steps/location/__init__.py) · [Job 和 Remy 工具配置](../../reme/config/proactive.yaml)

## 4. 客户端采样与上报

定位数据与其他 Studio 设置共用一个设置文档。定位字段包括设备 ID，以及按已验证的「服务端点与工作区」保存的模式、定时间隔、待发队列、下一次采样时间、丢弃计数和最近成功上报时间。桌面和移动端使用各自的 `settings.json`，Web 使用现有的 IndexedDB 设置记录。定位许可在用户主动启用时申请，系统关闭定位或授权被撤回时暂停采样。

| 模式 | 调度 |
| --- | --- |
| 关闭 | 停止采样和重试，取消当前定位请求并清除该连接尚未发送的待发记录。 |
| 仅提问时 | 实际提交有效聊天请求后异步尝试采样。重复触发时合并正在进行的请求。 |
| 定时 | 默认每 60 分钟一次。启动、回到前台或电脑唤醒时，如果已到期便采一次当前位置。从暂停恢复时只采一次。发送聊天请求也可触发已经到期的采样。 |

一次采样只有一个定位请求在运行。系统返回过旧的缓存位置时，按返回的实际采样时间判断。定位不可用、超时或被拒绝时跳过这一轮，聊天照常执行。读取位置历史只查后端已保存的数据。

所有平台用同一套重试规则。采样成功即生成记录 ID，再放入按连接隔离的待发队列。断网时保留待发记录，网络恢复后带原 ID、原采样时间重试。收到持久化确认后才移除。首版队列每个端点与工作区组合最多 100 条，达到上限时清理最旧未发送项并显示状态。认证失效时暂停投递，等同一个目标重新验证。切换到其他连接时，待发记录继续隶属原连接。Web 多标签页应共享该端点与工作区对应的采样协调状态，避免按标签页重复定时。

### 各端实现

| 平台 | 采样实现 | 运行边界 |
| --- | --- | --- |
| Windows | Electron 主进程接 WinRT `Windows.Devices.Geolocation.Geolocator`。在前台 UI 线程请求访问，获准后一次性取位置。 | 已运行的托盘进程可以调度。验收用实际签名和 NSIS 安装包验证系统授权、拒绝和唤醒。 [Windows 定位文档](https://learn.microsoft.com/en-us/windows/apps/develop/maps-and-location/get-location) |
| macOS | Electron 主进程调用 Core Location。获准后调用 `CLLocationManager.requestLocation()`。在应用签名中加定位 entitlement，并声明 `NSLocationUsageDescription` 及授权方法所需的用途说明。 | 进程驻留时可以定时。监听 Electron 的休眠和唤醒事件，唤醒后检查到期。 [Apple 定位权限](https://developer.apple.com/documentation/corelocation/requesting-authorization-to-use-location-services) · [Electron 电源事件](https://www.electronjs.org/docs/latest/api/power-monitor/) |
| Web | `BrowserHost` 调用 `navigator.geolocation.getCurrentPosition()`，复用浏览器可见性回调，定时只在可见和获准时执行。 | 顶层页面使用 HTTPS 或本机回环地址。跨域 iframe 需要宿主允许定位。隐藏页面恢复后重新检查是否到期。 [浏览器定位与权限](https://developer.mozilla.org/en-US/docs/Web/API/Geolocation/getCurrentPosition) · [安全上下文](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts) |
| Android | Kotlin 宿主请求前台定位权限，用 `LocationManagerCompat.getCurrentLocation()` 兼顾现有最低 API 29，通过原生消息桥返回结果。 | 前台模式优先申请大致位置。增加精确选项时按 Android 规则请求权限。App 在前台执行定时。 [Android 运行时定位权限](https://developer.android.com/develop/sensors-and-location/location/permissions/runtime) · [Android 后台定位限制](https://developer.android.com/about/versions/oreo/background-location-limits) |
| iOS | Swift 宿主用 Core Location 请求使用期间授权，调用 `requestLocation()`，通过 `WKWebView` 桥返回。 | App 在前台执行定时，接受系统提供的大致位置。锁屏和应用被挂起的时段可以有空档。 [Apple 后台定位文档](https://developer.apple.com/documentation/corelocation/handling-location-updates-in-the-background) |

Studio 的普通聊天请求从共享 `ClientController.send` 进入。Windows 和 macOS 的调度由 Electron 主进程持有，Web 和移动端由 `BrowserHost` 跟随页面或原生应用生命周期，各端共用记录校验、调度判断和重试规则。移动原生消息桥沿用现有主框架和页面来源检查。 [ClientController](../../reme_studio/client/src/controller.ts) · [BrowserHost](../../reme_studio/client/src/browser-host.ts) · [Electron 主进程](../../reme_studio/desktop/src/main/index.ts) · [移动原生桥](../../reme_studio/mobile/src/native-bridge.ts)

## 5. 离线行政区解析

后端加载可独立更新的 GeoJSON 边界包。使用 Shapely `STRtree` 索引多边形，以 WGS84 坐标执行点落区查询。地图包提供覆盖范围、版本、许可和层级映射，导入时核对坐标系和上下级关系。中国大陆需要可区分省、地市、区县的数据。全球数据的 `ADM` 编号因国家而异，由数据映射给出对应层级。

返回字段可以包括 `country_code`、`country`、`region`、`city`、`district`、`level` 和 `dataset_version`。用定位误差米数构造地理范围，统一到边界数据的坐标系后检查覆盖。误差范围跨区县边界时，返回能可靠确定的上一级。误差未知时按坐标点匹配，结果保留原有的 `accuracy_m: null`。边界缺失、坐标在覆盖范围之外或可疑重叠时，保留已经验证的层级，缺失字段返回空值。完全无匹配时返回 `area: null`，列表仍能读到原始记录。

Shapely 是后端位置解析的可选依赖，安装命令为 `pip install 'reme-ai[location]'`。解析按查询执行，可复用内存索引。地图更新后重启后端以重建索引。geoBoundaries 的中国县级样本标注 2017 年，可用于开发验证。正式数据包仍需验收地市覆盖、区划日期和分发许可。 [Shapely STRtree](https://shapely.readthedocs.io/en/stable/strtree.html) · [geoBoundaries 中国县级样本](https://www.geoboundaries.org/api/current/gbOpen/CHN/ADM2/) · [2026 年省市县候选数据目录](https://dcxjegi.cn/portal/metadata/899cdd10-14f1-4cfa-8a97-c652f59e7b4e)

把处理后的 GeoJSON 放在服务工作区内，通过 `REME_LOCATION_BOUNDARIES` 指定相对路径。文件根对象为 `FeatureCollection`，带非空的 `dataset_version`。每个 Feature 的 `geometry` 为 WGS84 的 `Polygon` 或 `MultiPolygon`，属性包含 `level` 及对应的行政区名称，可附上父级名称和国家代码。国家、省、市、区县支持的 `level` 值依次为 `country`、`region`、`city`、`district`。如果希望在区界附近降级到城市，数据需要同时提供对应的城市多边形。

```bash
REME_LOCATION_BOUNDARIES=maps/admin.geojson reme start config=proactive
```

服务就绪后，可在另一终端调用 `reme location_list limit=5` 检查确认入库的记录。Windows 桌面构建需要 Visual Studio 的 C++ 工作负载及 Windows SDK。macOS 桌面构建需要 Xcode 命令行工具来编译并签署定位辅助程序。

详细地址按需查询。只读工具提供原始坐标和采样误差，用户或 Agent 需要门牌、道路或地标时，可用已配置且获授权的地址工具查这个点。联网解析由用户选择的工具完成，地图服务凭据保存在调用服务端。回复按定位误差描述结果，例如在误差范围内写「某路附近」。首版的采样、上报、列表和行政区解析可以在没有地图 Key 的环境里运行。

## 6. 实现顺序与验收

1. **后端存储和查询。** 实现请求模型、日志组件及两个接口，接入能力发现和只读工具。先用合成记录验证追加、分片、重试和分页。
2. **共享采样控制与 Web。** 在隔离工作区接通权限、定时和查询触发，再复用给桌面和移动端。
3. **原生客户端。** 接通 Windows、macOS、Android、iOS，验证安装包、权限、生命周期和跨端并发。
4. **离线解析。** 接上可更新的边界包，验证层级、坐标系、跨边界降级，并确认缺少边界包时仍能读写坐标。

| 验收内容 | 检查 |
| --- | --- |
| 文件与恢复 | 第 999、1000、1001 条路径和行号，多客户端同时写，重复 ID，响应丢失后重试，活动尾行恢复，完整损坏行报错，第二个后端无法取得写入所有权。 |
| 查询与工具 | 默认最近 5 条，设备过滤，跨分片按快照遍历全部记录，离线补传不改变已有快照，超出范围返回空页，原文可在授权范围内按行核验。 |
| 调度与故障 | 以可控时钟验证 60 分钟默认值、可改间隔、提问非阻塞、恢复到期只采一次、拒绝或撤销授权、断网重试、队列上限、切换连接、关闭采集。 |
| 空间解析 | 合成点落区、精度范围跨界、缺级、无覆盖、数据包替换。再使用已知行政区的公开坐标验证目标城市，验收记录使用合成或公开测试点。 |
| 五端交付 | Windows 与 macOS 安装包、Web 安全来源和跨域嵌入、Android 和 iOS 模拟器及真机系统权限。验收时检查系统挂起和回前台行为。 |

开发时沿用现有服务入口，先在一个临时工作区启动 ReMe，再由客户端或测试调用接口。测试工作区使用 `tmp_path` 或专用测试实例。
