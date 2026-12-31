"""Publish the application's visible Jobs as native MCP tools."""

import re

from mcp.types import CallToolResult, JSONRPCResponse, TextContent
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from ..core.access import Caller, bind_caller
from ..schema import FlowError
from .restart import matches_reservation, record_restart


class MCPMount:
    def __init__(self, app, access):
        from fastmcp import FastMCP

        self.access = access

        mcp = app.config.service.mcp
        caller = Caller(access.subject, "mcp")
        server = FastMCP(app.app_name)
        for name, job in app.job_manager.public(caller).items():
            server.add_tool(make_tool(app, caller, job, app.runtime_plan.mcp_tools[name]))
        self.child = server.http_app(path=mcp.path, stateless_http=True, json_response=True)

    async def enter(self, stack):
        await stack.enter_async_context(self.child.lifespan(self.child))

    async def __call__(self, scope, receive, send):
        try:
            self.access.authenticate(Headers(scope=scope), "mcp")
        except FlowError as e:
            await JSONResponse(e.detail(), status_code=401)(scope, receive, send)
            return
        await self.child(scope, receive, send)


def _mcp_receipt(body, restart_id):
    # Both JSON-RPC errors and failed tools can be sent with HTTP status 200.
    reply = JSONRPCResponse.model_validate_json(body, strict=True, extra="forbid")
    result = CallToolResult.model_validate(reply.result, strict=True)
    if result.is_error or result.result_type != "complete":
        return False
    if "structured_content" in result.model_fields_set:
        return matches_reservation(result.structured_content, restart_id)
    # Keep hyphenated IDs intact while allowing punctuation around them.
    texts = (block.text for block in result.content if isinstance(block, TextContent))
    return any(restart_id in re.findall(r"[\w-]+", text) for text in texts)


def make_tool(app, caller, job, name):
    from fastmcp.server.dependencies import get_http_request
    from fastmcp.tools import FunctionTool, ToolResult

    async def execute(**params):
        response = await app.job_manager.call(job.name, params, caller)
        if job.full_name == "builtin.manage_service":
            record_restart(get_http_request(), response, matches=_mcp_receipt)
        with bind_caller(app, caller):
            custom = app.mcp_result(job, response)
        if custom is not None:
            return custom
        obj = response.model_dump(mode="json")
        return ToolResult(content=response.model_dump_json(), structured_content=obj, is_error=not response.success)

    return FunctionTool(name=name, description=job.description, parameters=job.schema(caller), fn=execute)
