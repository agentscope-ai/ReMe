# Location History

Studio samples locations per connection and uploads them to the workspace's `location/` journal. Remy queries saved fixes with the read-only `location_list` tool; reading history does not request device positioning.

## Enable sampling

Start `reme start config=proactive`, then enable location collection for the current connection in Studio settings. Collection is off by default. Enabling it samples every 60 minutes by default; the interval accepts 1 to 1440 minutes. Settings and queued fixes are isolated by verified service endpoint and workspace. Devices connected to the same workspace share its history.

Windows, macOS, Web, Android and iOS use the same record and upload protocol. Permission is requested when collection is enabled. Disabling collection cancels the active request and clears that connection's unsent fixes.

- Desktop scheduling runs in Electron's main process with native location providers and checks the due time after wake.
- Web uses browser geolocation in an authorized secure context; mobile uses native location bridges. Returning to the foreground checks whether sampling is due.
- Resuming captures the current position once rather than inventing a missing trajectory. Suspension, process exit and unavailable providers can leave gaps.
- Sending a chat request checks sampling asynchronously. Location and upload failures do not block chat; a query may run before the latest sample is saved.

Each connection queues up to 100 unsent fixes. Overflow drops the oldest fix and increments the displayed count. Retries preserve the original ID and sampling time until durable acknowledgement. Authentication failures pause delivery until the same target is verified again.

## Query records

With the service running, use another terminal:

```bash
reme location_list limit=5
```

HTTP and service-level MCP expose the same `location_append` and `location_list` Jobs. HTTP uses a standard ReMe `Response` with results in `answer`; MCP returns the Job answer. When the component is available and both Jobs are served, `get_client_info.location` reports `{"version":1}`.

| Query parameter | Default | Behavior |
| --- | --- | --- |
| `limit` | `5` | Page size from 1 to 100. |
| `offset` | `0` | Number of results to skip. |
| `device_id` | Unset | Filter by device UUID. |
| `snapshot` | Unset | Reuse the first page's token and filter for subsequent pages. |

Results contain `items`, `snapshot` and `next_offset`. Each item includes its `record`, workspace-relative `path`, one-based `line` and nullable `area`. Records are ordered by capture time descending, then sequence descending. Late uploads do not enter an existing snapshot. `next_offset: null` ends pagination. Restarting or changing the filter invalidates a token with `metadata.code=snapshot_invalid`; read the first page again.

Describe the sample time, device and accuracy when answering location questions. Filter by `device_id` for the current device. Saved history is not a live fix.

## Upload and workspace files

`location_append` accepts one fix using the connection's authentication:

| Client field | Contract |
| --- | --- |
| `id`, `device_id` | Sample UUID and persistent installation UUID. Retries reuse `id`. |
| `platform` | `windows`, `macos`, `web`, `android` or `ios`. |
| `trigger` | `interval` or `query`. |
| `captured_at` | Timezone-aware provider sampling time, normalized to UTC in storage. |
| `timezone` | Device IANA timezone, explicitly `null` when unknown. |
| `latitude`, `longitude` | Finite WGS84 values within −90 to 90 and −180 to 180, respectively. |
| `accuracy_m` | Finite, nonnegative horizontal accuracy in meters, explicitly `null` when unknown. |
| `expected_workspace` | Studio sends the verified workspace to prevent writes after a target change. |

The server adds first-reception `received_at` and an increasing `seq` starting at 1, returning `id`, `seq`, `path` and `line`. Identical retries return the original receipt. Changed content under the same ID returns `location_conflict`; invalid fields return `location_invalid`; a changed workspace returns `workspace_changed`. Retryable network or write failures retain the queued fix.

Raw files are `location/000001.jsonl`, `000002.jsonl`, and so on, with at most 1000 records per segment. Sealed segments retain stable line numbers. The component owns an exclusive process lock, rebuilds deduplication and query indexes from files at startup, and repairs an incomplete active tail. Invalid complete records make the journal unavailable while preserving files for repair. This directory is separate from temporary `resource_dir` and its TTL cleanup.

Stop writes before backup, archival or manual cleanup, then restart to rebuild indexes. Two services cannot write the same journal concurrently.

## Offline administrative areas

Saving and reading coordinates needs neither a map key nor boundary data. For coarse area names, install `pip install 'reme-ai[location]'`, place a GeoJSON boundary file inside the workspace, and start:

```bash
REME_LOCATION_BOUNDARIES=maps/admin.geojson reme start config=proactive
```

The file must be a `FeatureCollection` with a nonempty `dataset_version` and WGS84 `Polygon` or `MultiPolygon` geometries. Feature properties identify `level` as `country`, `region`, `city` or `district`, include its name, and may include parent names and `country_code`. Lookup selects the most specific unambiguous boundary covering the location's uncertainty. Supplied parent boundaries support fallback near borders. Missing data or coverage returns `area: null`. Restart after replacing the dataset.

Street addresses and landmarks use separately configured address tools when needed. Describe results at a precision consistent with `accuracy_m`.

Implementation: [record models](../../reme/schema/location.py), [journal component](../../reme/components/location/local.py), [API Steps](../../reme/steps/location/__init__.py), [shared sampling controller](../../reme_studio/client/src/location.ts). Platform permissions and background behavior still require validation on the intended packages and devices.
