"""Loopback Responses endpoint for native Codex integration tests."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest


@pytest.fixture(name="tool_calls")
def fixture_tool_calls():
    """Optionally script a native tool call at a particular model request."""
    return {}


@pytest.fixture(name="local_responses")
def fixture_local_responses(tool_calls):
    """Serve the native Codex process a deterministic loopback model."""
    requests = []

    class LocalResponses(BaseHTTPRequestHandler):
        """Return deterministic model events and retain requests in memory."""

        def log_message(self, *_args):
            pass

        def do_POST(self):  # pylint: disable=invalid-name
            """Serve one deterministic Responses SSE stream."""
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            index = len(requests)
            item = {
                "id": f"msg-{index}",
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": "Done"}],
            }
            if index in tool_calls:
                name, arguments = tool_calls[index]
                item = {
                    "type": "function_call",
                    "namespace": "mcp__reme_jobs",
                    "name": name,
                    "call_id": f"call-{index}",
                    "arguments": json.dumps(arguments),
                }
            response = {
                "id": f"resp-{index}",
                "status": "completed",
                "output": [item],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "total_tokens": 11,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            }
            events = [
                ("response.created", {"response": {"id": f"resp-{index}"}}),
                ("response.output_item.done", {"output_index": 0, "item": item}),
                ("response.completed", {"response": response}),
            ]
            data = "".join(
                f"event: {kind}\ndata: {json.dumps({'type': kind, **payload})}\n\n" for kind, payload in events
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), LocalResponses)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
