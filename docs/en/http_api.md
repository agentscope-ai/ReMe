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

The daemon reuses the CLI arguments and environment from the last successful launch. The application rereads the selected YAML on every restart and recovery attempt. If preflight fails, the current worker keeps serving.

If the new port is busy after the old worker stops, a failed CLI override is discarded. A port set in YAML still applies on each retry. If retries run out, the service stays offline. Free the port or correct the YAML, then run `reme daemon restart` in the same workspace.

Only expose `jobs.builtin.manage_service.expose=true` to trusted administrators. Use `POST /jobs/manage_service` with `{"action":"get_launch"}` to inspect the launch settings or `{"action":"restart"}` to request a replacement. Include `expected_worker_id` to guard against restarting a newer worker. HTTP 202 acknowledges the request. Wait for `"ready": true` with a new `worker_id` to confirm the change.

## Inspect a result {#response}

Check HTTP status and `success`. Read the result from `answer` and diagnostics from `metadata`. Errors can carry `metadata.error.code`. Shell adds `metadata.reme_shell` with the exit code and truncation status. A busy lock group returns HTTP 409. Check the target before retrying a write.

## Read an event stream {#stream}

```bash
curl -N "$base/jobs/version" -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' -d '{}'
```

Each SSE `data:` line carries an event object. The last event is `done` and its `data` holds the complete response. Ignore heartbeat comments. A connection closed before `done` leaves the result unknown. Ordinary JSON calls use the same Job.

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
