# HTTP API

## Send a request

Start the [file service](./installation.md#start). POST a JSON object to `/jobs/{name}`, including `{}` for a Job without arguments.

```bash
base=http://127.0.0.1:2333
curl -sS "$base/jobs/health_check" -H 'Content-Type: application/json' -d '{}'
curl -sS "$base/jobs/help" -H 'Content-Type: application/json' -d '{"name":"list_context"}'
curl -sS "$base/jobs/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

Check `answer.ready`, then look for the [project summary](./quick_start.md#summary) in `answer.project.items`. A new workspace can return an empty list.

For a single Job, `help` returns its callable `name` and its provider identity in `full_name`. For example, call `shell` at `/jobs/shell`. Its provider identity is `file-system.shell`.

## Authentication {#token}

If the server uses `REME_TOKEN`, send the header on every request, including file transfers.

```bash
curl -sS "$base/jobs/health_check" \
  -H "Authorization: Bearer $REME_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

## Restart a worker {#restart}

The supervised service keeps `manage_service` internal by default. From the launch directory, use the local daemon commands below. Include the same `workspace.root` if you chose a different workspace.

```bash
reme daemon status
reme daemon restart
reme health_check --json
```

A plain restart reuses the last successful launch inputs. Every restart and recovery attempt rereads the selected YAML. If preflight fails, the current worker keeps serving.

Only expose `jobs.manage_service.expose=true` to trusted administrators. Send `{"action":"get_launch"}` to `POST /jobs/manage_service` to read `env`, `cli_args` and `worker_id`. To change one setting, edit the returned group and send the **whole group** back with `"action":"restart"`. Pass the returned `worker_id` as `expected_worker_id` to avoid replacing a newer worker.

- Omit either group to reuse it. Sending `{}` clears that group. The daemon never merges a supplied group with previous values.
- `cli_args` includes the selected `config` and any workspace arguments. Keep them if needed. Changing the workspace requires stopping and starting the daemon.
- `env` contains only editable variables. Other process variables such as `PATH` stay intact. Send back `{"keep":true}` unchanged to retain a masked value. A restart cannot disable authentication.

HTTP 202 acknowledges the request. The new inputs take effect once the replacement worker is ready. Check for `"ready":true` and a new `worker_id`.

If the new port is busy after the old worker stops, recovery discards the failed launch inputs. A port set in YAML still applies on each retry. If retries run out, the service stays offline. Free the port or correct the YAML, then run `reme daemon restart` in the same workspace.

## Inspect a result {#response}

Check HTTP status and `success`. Read the result from `answer` and diagnostics from `metadata`. Errors can carry `metadata.error.code`. Shell adds `metadata.reme_shell` with the exit code and truncation status. A busy lock group returns HTTP 409. Check the target before retrying a write.

## Read an event stream {#stream}

```bash
curl -N "$base/jobs/version" -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' -d '{}'
```

Each SSE `data:` line carries an event object. The last event is `done` and its `data` holds the complete response. Ignore heartbeat comments. A connection closed before `done` leaves the result unknown. Ordinary JSON calls use the same Job.

## Add HTTP and WebSocket routes {#routes}

To expose `GET /api/ready` or a bidirectional connection in your own application, [register HTTP and WebSocket routes](./routes.md). These are application-defined endpoints. Use the Job API above with the standard ReMe service.

## Upload and verify a note {#transfer}

[File transfers](../../reme/plugins/file_system/transfer/http.py) use a separate format. For a single upload, put the destination in the URL query parameter `remefs_path` and the file bytes in the body. Use an unused name in a demo workspace. This example targets `remefs://project/http-demo.md`.

```bash
curl -sS "$base/jobs/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

Check `success` first, then `answer.files_copied` and `answer.files_skipped`. Expect `1` and `0` on the first upload. Repeating it with **identical content** succeeds and skips the file, giving `0` and `1`. Different content at the same path returns `success=false` by default and leaves the original intact. Inspect the file or choose a new path.

Send JSON to download the file. A successful download returns the original bytes. After the first upload, expect `Keep one retry`.

```bash
curl -fsS "$base/jobs/download" -H 'Content-Type: application/json' \
  -d '{"remefs_path":"remefs://project/http-demo.md"}'
```

The caller opens local files. To upload an existing file, use `--data-binary @note.md`. For a whole directory, the [CLI](./integration.md#file-transfers) handles packaging and local paths for you.

## Handling results in an application {#results}

Consider the project query above. A single “No memory” message can hide whether the project lacks a summary or the request failed.

| Result | What the application can do |
| --- | --- |
| No response or HTTP 401 | Check the [connection and token](./troubleshooting.md#connection). After a write timeout, read the target before retrying. |
| Response with `success=false` | Show the [operation error](#response) and keep any previously displayed summary. |
| `success=true` with empty `answer.project.items` | Explain that no accessible summary matched. Offer to [change filters](./context.md#empty) or open project notes. |
