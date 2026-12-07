# 位置历史

Studio 按连接采样并上报位置，ReMe 将原始记录保存在工作区的 `location/` 中。Remy 使用只读的 `location_list` 查询已保存的位置；读取历史不会触发设备定位。

## 开启与采样

先用 `reme start config=proactive` 启动服务，再在 Studio 设置中开启当前连接的位置采集。默认关闭；开启后默认每 60 分钟采样一次，可调整为 1 到 1440 分钟。设置和待发记录按已验证的服务端点与工作区隔离；连接同一个工作区的设备共享历史。

Windows、macOS、Web、Android 和 iOS 使用相同的记录及上报协议。系统授权在主动开启时申请；关闭采集会取消当前请求，并清除该连接尚未发送的记录。

- 桌面端由 Electron 主进程调度，使用原生系统定位，电脑唤醒时检查是否到期。
- Web 使用浏览器定位，需要安全上下文和用户授权；移动端使用原生定位桥。页面或 App 恢复前台时检查是否到期。
- 恢复时只采一次当前位置，不补造暂停期间的轨迹。系统挂起、进程退出或定位不可用时，历史可以有空档。
- 发送聊天请求后异步检查采样，定位和上报失败不会阻塞聊天。本轮查询可能先于这次采样入库。

每个连接最多保留 100 条待发记录；超限时丢弃最旧项并显示计数。网络恢复后沿用原 ID 和采样时间重试，收到持久化确认后移出队列。认证失效时暂停投递，重新验证同一目标后继续。

## 查询记录

服务运行后，在另一终端调用：

```bash
reme location_list limit=5
```

HTTP 和服务级 MCP 提供同名的 `location_append`、`location_list` Job。HTTP 使用标准 ReMe `Response`，结果位于 `answer`；MCP 返回 Job 答案。组件可用且两个 Job 均向服务开放时，`get_client_info.location` 返回 `{"version":1}`。

| 查询参数 | 默认值 | 行为 |
| --- | --- | --- |
| `limit` | `5` | 每页 1 到 100 条。 |
| `offset` | `0` | 从结果集开头跳过的条数。 |
| `device_id` | 空 | 按设备 UUID 过滤。 |
| `snapshot` | 空 | 后续页沿用第一页返回的令牌和相同过滤条件。 |

结果包含 `items`、`snapshot` 和 `next_offset`。每项有 `record`、工作区相对 `path`、从 1 开始的 `line` 和可空的 `area`。按实际采样时间倒序，同一时刻按写入序号倒序；补传记录不会进入已固定的分页快照。`next_offset: null` 表示结束。重启或过滤条件不匹配时返回 `metadata.code=snapshot_invalid`，应重新读取第一页。

回答位置问题时说明采样时间、设备和误差；问当前设备时按 `device_id` 过滤。历史记录不等于实时位置。

## 上报与工作区文件

`location_append` 一次提交一条记录，沿用当前连接的认证：

| 客户端字段 | 约定 |
| --- | --- |
| `id`、`device_id` | 采样 UUID 与设备安装 UUID；重试沿用原 `id`。 |
| `platform` | `windows`、`macos`、`web`、`android` 或 `ios`。 |
| `trigger` | `interval` 或 `query`。 |
| `captured_at` | 带时区的实际采样时间，存储时规范为 UTC。 |
| `timezone` | 设备 IANA 时区，未知时显式传 `null`。 |
| `latitude`、`longitude` | WGS84 有限数值，范围分别为 −90 到 90、−180 到 180。 |
| `accuracy_m` | 非负有限水平误差米数，未知时显式传 `null`。 |
| `expected_workspace` | Studio 提交连接验证时的工作区，防止切换目标后误写。 |

后端增加首次接收时间 `received_at` 和从 1 开始递增的 `seq`，返回 `id`、`seq`、`path`、`line`。同 ID 同内容返回原结果，不同内容返回 `location_conflict`；无效字段返回 `location_invalid`，工作区变化返回 `workspace_changed`。可重试的网络或写入失败保留待发记录。

原始日志为 `location/000001.jsonl`、`000002.jsonl` 等，每片最多 1000 条，已封口分片的行号稳定。组件持有跨进程排他锁，启动时从文件重建去重及查询索引，恢复活动分片的不完整尾行。完整记录损坏会使日志不可用，保留原文件供修复。该目录独立于临时 `resource_dir`，不受资源 TTL 清理。

备份、归档或手动清理前先停止写入，完成后重启服务重建索引。两个服务不能同时写同一日志。

## 离线行政区

原始坐标的读写不需要地图 Key 或边界数据。需要粗地址时，安装 `pip install 'reme-ai[location]'`，将 GeoJSON 边界文件放进工作区，再启动：

```bash
REME_LOCATION_BOUNDARIES=maps/admin.geojson reme start config=proactive
```

文件需为带非空 `dataset_version` 的 `FeatureCollection`，几何为 WGS84 `Polygon` 或 `MultiPolygon`。Feature 属性用 `level` 表示 `country`、`region`、`city` 或 `district`，填写对应名称，可附上级名称和 `country_code`。解析器选择能覆盖定位误差范围的最具体、无歧义行政区；跨界时可降级到已提供的上级边界。缺数据或无覆盖时 `area` 为 `null`。替换数据包后重启服务。

道路、门牌和地标由按需配置的详细地址工具查询，结果精度应符合原始 `accuracy_m`。

实现参考：[记录模型](../../reme/schema/location.py)、[日志组件](../../reme/components/location/local.py)、[接口 Steps](../../reme/steps/location/__init__.py)、[共享采样控制](../../reme_studio/client/src/location.ts)。各平台系统权限和后台行为仍需在目标安装包与设备上验证。
