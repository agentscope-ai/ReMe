"""A single agent batch and the evidence its tools may access."""

from contextlib import asynccontextmanager, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import uuid4

from reme.core.schema.file_path import PathGrant, RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema.inbox import ExpiredSession
from reme.plugins.file_system import CallScope, ReadOnlyTree

from ..catalog import SKILL_ROOT, Skill
from .parts import InboxParts

if TYPE_CHECKING:
    from .base import ContextAgent


@dataclass(eq=False)
class ContextRun:
    """One batch, its target and the evidence authorized for its tools."""

    agent: "ContextAgent"
    refs: list
    path: RemePath
    query: str
    items: list
    allowed: list | None
    inputs: list
    skills: tuple[Skill, ...]
    long_lines: dict[str, bytes]

    def __post_init__(self):
        self.run_id = uuid4().hex
        self.inbox_read = False
        self.model_completed = False
        self.parts = InboxParts(self.agent, self.run_id, self.inputs, self.long_lines)
        self.tokens = {}
        blobs = {skill.path: skill.blob for skill in self.skills}
        self.skill_files = ReadOnlyTree(self.agent.file_system.storage, SKILL_ROOT, blobs) if blobs else None
        self.skill_paths = tuple(PathGrant(path, recursive=False) for path in blobs)
        evidence = self.parts.items if self.agent.uses_harness else ()
        self.commands = {item["reme_shell"]["cmd"]: item for item in evidence}
        self._pending_reads = self.parts.paths.keys() | self.commands.keys()
        self.image_digests = {
            RemePath.parse(image["path"]): None for item in evidence for image in item.get("reme_view_image", [])
        }
        self.viewed_images = {}
        self.image_failed = False

    @property
    def has_parts(self) -> bool:
        """Whether the inbox requires separate reads of oversized input."""
        return bool(self.parts.paths)

    @property
    def opened(self):
        """The batch listing is available, so its sources and images may be read."""
        return self.inbox_read and self._pending_reads.isdisjoint(self.parts.paths)

    @property
    def read_complete(self):
        """All required text has been returned in this attempt."""
        return self.inbox_read and not self._pending_reads

    def record_read(self, cmd, result):
        self.validate()
        if result.exit_code == 0 and result.stdout and not result.truncated:
            self._pending_reads.discard(cmd)

    async def shell_scope(self, cmd, scope):
        """Use the exact verified bytes for one permitted batch read."""
        if cmd not in self.commands:
            return scope
        item = self.commands[cmd]
        if cmd in self.parts.sources:
            scope.require(self.parts.sources[cmd])
            path = RemePath.parse(item["resource_path"])
        else:
            path = scope.require(item["resource_path"])
        blob = await self.agent.inbox.verified_blob(path, item, self.refs)
        self.validate()
        if cmd in self.parts.sources:
            # Long lines already use read-only chunks from this batch.
            return scope
        view = ReadOnlyTree(self.agent.file_system.storage, path.parent, {path: blob})
        return scope.intersect(CallScope([PathGrant(path, recursive=False)], snapshot=view))

    def validate(self):
        agent = self.agent
        control = agent.inbox.control
        if not control.enabled or control.stopping is not None or agent.active is not self or not agent.is_current():
            raise PermissionError("Inactive context task")
        if self.image_failed:
            raise PermissionError("Input image unavailable")

    async def _check_inputs(self, **options):
        self.validate()
        try:
            if self.agent.uses_harness:
                options["image_digests"] = self.image_digests
            items = await self.agent.inbox.read(self.refs, **options)
        except ExpiredSession as exc:
            raise PermissionError("Input evidence expired") from exc
        if items != self.items:
            raise PermissionError("Input evidence changed")
        self.validate()

    async def _check_images(self, call):
        # Replacing an attachment changes neither the transcript nor its metadata.
        if not self.viewed_images:
            return
        scope = CallScope([PathGrant(path, recursive=False) for path in self.viewed_images])
        async with self.agent.file_system.files(scope=scope, parent=call) as files:
            for path, digest in self.viewed_images.items():
                try:
                    await files.read_image(path, digest)
                except FileSystemError as exc:
                    if exc.code in ("source_expired", "not_found", "is_directory", "invalid_path"):
                        self.image_failed = True
                        raise PermissionError("Input image changed or expired") from exc
                    raise

    async def _refresh(self):
        # Do not read between a watcher's transcript and metadata commits.
        async with self.agent.file_system.guard_resources():
            tokens = {}
            await self._check_inputs(tokens=tokens)
            self.tokens = tokens

    async def prepare_write(self, scope):
        """Resolve the selected turns before executing the tool, without locking it."""
        if not self.agent.uses_harness:
            return scope
        await self._refresh()
        return replace(scope, write_guard=self.verified)

    @asynccontextmanager
    async def verified(self, call=None):
        """Hold the resource guard only for actual publication or acknowledgement."""
        self.validate()
        if not self.agent.uses_harness:
            yield
            return
        if call is None:
            await self._refresh()
        async with self.agent.file_system.guard_resources():
            # A new token may be a harmless append. Coarse tokens always need a reread.
            if not await self.agent.inbox.unchanged(self.tokens, call):
                await self._check_inputs(call=call)
            await self._check_images(call)
            self.validate()
            yield

    async def read(self):
        if self.agent.uses_harness:
            await self._refresh()
        else:
            await self._check_inputs()
        return deepcopy(self.parts.answer)

    def grant(self, file_system, operation, request, configured):
        """Narrow the configured file permissions to the current evidence and target."""
        if file_system is not self.agent.file_system:
            raise PermissionError("Wrong file system for this run")
        return configured.intersect(self._scope(operation, request, configured))

    def with_skills(self, scope, roots):
        if not self.skill_paths or not roots:
            return scope
        allowed = [PathGrant(path) for path in roots]
        paths = [grant for grant in self.skill_paths if any(root.covers(grant.path) for root in allowed)]
        return replace(scope, read_paths=(*scope.read_paths, *paths))

    @contextmanager
    def viewing_image(self, path, digest):
        """Keep a receipt only for an authorized image that was read successfully."""
        try:
            yield
        except FileSystemError:
            self.image_failed = True
            raise
        self.validate()
        self.viewed_images[path] = digest

    def _scope(self, operation, request, configured):
        if operation == "view_image":
            if self.opened:
                path = RemePath.parse(request.path)
                if digest := self.image_digests.get(path):
                    return CallScope([PathGrant(path, recursive=False)], image_digest=digest)
            return CallScope()
        target = self.path.parent
        writes = [target] if self.read_complete else []
        if operation == "shell":
            cmd = request.cmd
            if self.inbox_read and cmd in self.parts.paths:
                return self.parts.scope(cmd)
            if self.opened and cmd in self.commands:
                source = self.commands[cmd]["resource_path"]
                if cmd in self.parts.sources:
                    # The caller must already be allowed to read the original.
                    if not configured.allows(source) or "sed" not in configured.commands:
                        return CallScope()
                    return self.parts.scope(cmd)
                return CallScope([source], commands=["sed"], python_enabled=False)
            return CallScope([target, *self.skill_paths], writes, summary=self.path, snapshot=self.skill_files)
        if operation in ("python", "apply_patch"):
            return CallScope([target], writes, summary=self.path)
        if operation == "update_frontmatter":
            return CallScope([target], writes)
        return CallScope([target])
