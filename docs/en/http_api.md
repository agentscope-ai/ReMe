# HTTP API

Use HTTP to call ReMe from your application. These curl examples check the service, query a project summary and transfer a note without a model.

## Make your first request

Keep the [file service](./installation.md#start) running. If you restart it, use the original workspace and storage settings to find the saved decision. Run these commands in the same client terminal so `base` stays defined. If authentication is enabled, [include the header](#token) on every request.

```bash
base=http://127.0.0.1:2333
curl -sS "$base/health_check" -H 'Content-Type: application/json' -d '{}'
```

Look for `"success":true` and `"answer":"healthy"`. Send an empty object `{}` even when there are no arguments. Ordinary [jobs](../../reme/services/http/routes.py) accept `POST /job_name` with arguments directly in the JSON body. Curl selects POST when you use `-d`.

```bash
curl -sS -w '\n' "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"echo hello"}'

curl -sS -w '\n' "$base/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

The first request returns `hello`. The second reads project summaries from `answer.project.items`. An empty array is expected in a fresh workspace. Check `GET /openapi.json` for available routes and [Job API](./reference/jobs.md) for arguments.

<a id="send-a-token"></a>

## Send a token {#token}

Set `REME_API_TOKEN` in your terminal. Add the [header](../../reme/services/access.py) explicitly to every curl request, including subsequent examples. Keep the token out of URLs.

```bash
curl -sS "$base/health_check" \
  -H "X-ReMe-API-Token: $REME_API_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

## Restart a supervised service {#restart}

The supervised service publishes `restart_service` through the [standard Job router](../../reme/services/http/routes.py). Run `reme help job=restart_service` to inspect its arguments. HTTP, the remote CLI, the `reme_restart_service` MCP tool and agents granted the tool use the same [Step](../../reme/steps/system/restart_service.py). Restarts require full workspace access. Path-restricted calls and Context Agent batches cannot restart the service.

Send the complete `cli_args` and `env` objects to `POST /restart_service`. Pass `metadata.health.run_id` from `POST /health_check` in the `If-Match` header or the `expected_run_id` argument. The values must match if you supply both. Use `expected_run_id` for CLI, MCP and agent calls. A stale ID, a pending restart or a workspace in use returns 409. A missing required component returns 400. An empty host or a port outside 1–65535 returns 422. The current worker keeps serving in each case.

HTTP 202 acknowledges the request. The service sends the HTTP or MCP receipt before asking the supervisor to restart. To confirm startup, send `GET /health_check` to the returned host and port with the new `answer.run_id` in `If-Match`. A matching worker returns 200. If startup fails, the supervisor tries the last working launch once at its previous address. Check that address for a fresh run ID. If recovery also fails, the supervisor reports both failures and exits.

## Why can a read fail with HTTP 200? {#response}

Try reading a missing file. The `-i` option includes the HTTP status.

```bash
curl -i -sS "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"cat remefs://project/missing.md"}'
```

The service received the request and ran `cat`, so HTTP can return 200. The job still failed because the file was missing. Here are the relevant fields from the response.

```json
{
  "success": false,
  "answer": "not found: remefs://project/missing.md\n[Exit code 2]",
  "metadata": {"reme_shell": {"exit_code": 2, "error": {"code": "not_found"}}}
}
```

For a regular [JSON response](../../reme/schema/response.py), check the HTTP status and then `success`. On success, read `answer` as text or an object depending on the job. Keep `answer` and `metadata` for diagnostics on failure.

| Symptom | First check |
| --- | --- |
| 401 | Check for a missing or incorrect token |
| 403 | Check the service URL, Host and browser origin |
| 404 or 405 | Check route visibility, spelling and method |
| 422 | Send a JSON object, including `{}` for a job with no arguments |
| 200 with `success=false` | Check `answer`, tool diagnostics or `metadata["reme.job_error"]` |

## Read a streaming response {#stream}

Streaming jobs use server-sent events (`text/event-stream`). Ignore `: keep-alive` comments. A complete stream ends with one `data:[DONE]` marker. Check earlier events for errors before treating the job as successful.

If the client disconnects or the request is cancelled, the server closes the stream and waits for its producer to stop before returning. A second cancellation during cleanup preserves the original error or cancellation reason. The server sends no extra completion marker. Writes that already finished remain in the workspace.

## Upload and verify a note {#transfer}

[File transfers](../../reme/services/http/transfer.py) use a separate format. For a single upload, put the destination in the URL query parameter `remefs_path` and the file bytes in the body. Use an unused name in a demo workspace. This example targets `remefs://project/http-demo.md`.

```bash
curl -sS "$base/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

Check `success` first, then `answer.files_copied` and `answer.files_skipped`. Expect `1` and `0` on the first upload. Repeating it with **identical content** succeeds and skips the file, giving `0` and `1`. Different content at the same path returns `success=false` by default and leaves the original intact. Inspect the file or choose a new path.

Send JSON to download the file. A successful download returns the original bytes. After the first upload, expect `Keep one retry`.

```bash
curl -fsS "$base/download" -H 'Content-Type: application/json' \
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
