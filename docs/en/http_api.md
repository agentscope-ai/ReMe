# HTTP API

Use HTTP from a script, web backend or existing application. These curl examples check the service, query notes and transfer a file without a model.

## Make your first request

Start `reme start config=file_system` in terminal one as described in [Installation](./installation.md). Run the commands below in terminal two against a local service without a token.

```bash
base=http://127.0.0.1:2333
curl -sS "$base/health_check" -H 'Content-Type: application/json' -d '{}'
```

Look for `"success":true` and `"answer":"healthy"`. Send an empty object `{}` even when there are no arguments. Ordinary [jobs](../../reme/services/http/routes.py) accept `POST /job_name` with arguments directly in the JSON body. Curl selects POST when you use `-d`.

```bash
curl -sS "$base/shell" -H 'Content-Type: application/json' \
  -d '{"cmd":"echo hello"}'

curl -sS "$base/list_context" -H 'Content-Type: application/json' \
  -d '{"type":"project","project_name":"mailer"}'
```

The first request returns `hello`. The second reads project summaries from `answer.project.items`. An empty array is expected in a fresh workspace. Check `GET /openapi.json` for available routes and [Job API](./reference/jobs.md) for arguments.

## Send a token

Set `REME_API_TOKEN` in your terminal. Add the [header](../../reme/services/access.py) explicitly to every curl request, including subsequent examples. Keep the token out of URLs.

```bash
curl -sS "$base/health_check" \
  -H "X-ReMe-API-Token: $REME_API_TOKEN" \
  -H 'Content-Type: application/json' -d '{}'
```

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
| 200 with `success=false` | Check `answer`, tool diagnostics or `metadata["reme.job_error"]` |

## Upload and verify a note {#transfer}

[File transfers](../../reme/services/http/transfer.py) use a separate format. For a single upload, put the destination in the URL query parameter `remefs_path` and the file bytes in the body. Use an unused name in a demo workspace. This example targets `remefs://project/http-demo.md`.

```bash
curl -sS "$base/upload?remefs_path=remefs%3A%2F%2Fproject%2Fhttp-demo.md" \
  -H 'Content-Type: application/octet-stream' \
  --data-binary 'Keep one retry'
```

Confirm that the upload succeeded and the file was copied. Send JSON to download it. A successful response contains the original bytes. Here the terminal should display `Keep one retry`.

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
