"""Bound ReMe skills and the files owned by one use of a Runtime."""

from contextlib import ExitStack, asynccontextmanager, suppress
import errno
from functools import lru_cache
from hashlib import sha256
from itertools import count
from pathlib import Path

import frontmatter

from ....schema import ApplicationConfig, SkillSpec
from ....utils.async_utils import complete_in_thread
from ....utils.prompt import PromptHandler

_TEMPLATES = {path.stem.replace("_", "-"): path for path in Path(__file__).with_name("skills").glob("*.yaml")}


@lru_cache(maxsize=32)
def _template(name, language):
    prompt = PromptHandler(language=language).load_prompt_by_file(_TEMPLATES[name])
    if prompt.get_prompt("name") != name:
        raise ValueError(f"Expected skill name {name} in {_TEMPLATES[name]}")
    return prompt


class RuntimeSkills:
    """Render bound built-ins under the Runtime lease and preserve custom skill files."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.files = runtime.files
        self.directory = runtime.directory / "skills"
        self._stack = ExitStack()
        self.active_references = None

    def _memory_context(self, template):
        target = getattr(self.runtime, "memory_target", None)
        if target is None:
            return {"memory_subject": template.get_prompt("memory_subject")}
        config = self.runtime.app_context.app_config if self.runtime.app_context else ApplicationConfig()
        directory = self.files.path(target.directory(config))
        search_directory = directory if target.scope == "project" else self.files.path(config.digest_dir)
        return {
            "memory_subject": template.prompt_format(
                f"memory_subject_{target.scope}",
                project_name=target.project_name or "",
            ),
            "memory_directory": self.runtime.to_workspace_relative(directory),
            "memory_search_directory": self.runtime.to_workspace_relative(search_directory),
        }

    def references(self, *, extra_skills=()):
        """Describe the current binding without creating files."""
        if self.active_references is not None:
            return self.active_references
        specs = []
        for name in dict.fromkeys((*self.runtime.binding.skills, *extra_skills)):
            if name in _TEMPLATES:
                path = self.files.checked(self.directory / ".generated" / name / "SKILL.md")
                template = _template(name, self.runtime.prompt.language)
                description = (
                    template.prompt_format("description", **self._memory_context(template))
                    if name == "memory-dream"
                    else template.get_prompt("description")
                )
            else:
                path = self.files.checked(self.directory / name / "SKILL.md")
                manifest = frontmatter.loads(self.files.read(path))
                if manifest.get("name") != name:
                    raise ValueError(f"Expected skill name {name} in {path}")
                description = manifest.get("description")
            specs.append(
                SkillSpec(
                    name=name,
                    description=description,
                    path=path.relative_to(self.files.workspace).as_posix(),
                ),
            )
        return specs

    def _remove_generated(self, path, digest):
        marker = path.with_name(".reme-generated")
        if self.files.read_json(marker, None) != digest:
            return
        with suppress(FileNotFoundError):
            if sha256(self.files.read(path).encode()).hexdigest() != digest:
                with suppress(FileNotFoundError):
                    self.files.remove(marker)
                self.runtime.logger.warning(f"Preserving modified ReMe skill file: {path}")
                return
            self.files.remove(path)
        with suppress(FileNotFoundError):
            self.files.remove(marker)
        try:
            path.parent.rmdir()
        except OSError as error:
            if error.errno not in {errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST}:
                raise

    def recover(self):
        """Remove interrupted renders after acquiring the exclusive Inbox lease."""
        directory = self.files.checked(self.directory / ".generated")
        if directory.exists():
            for marker in directory.glob("*/.reme-generated"):
                digest = self.files.read_json(marker, None)
                if isinstance(digest, str) and len(digest) == 64:
                    self._remove_generated(marker.with_name("SKILL.md"), digest)

    def prepare(self, *, references=None, extra_skills=(), **record_context):
        """Publish each bound built-in once and roll back a partial set on error."""
        if self.active_references is not None:
            return
        specs = self.references(extra_skills=extra_skills) if references is None else references
        prepared = []
        with ExitStack() as stack:
            for spec in specs:
                if spec.name not in _TEMPLATES:
                    prepared.append(spec)
                    continue
                template = _template(spec.name, self.runtime.prompt.language)
                description = spec.description
                if spec.name in {"proactive-record", "memory-dream"}:
                    config = self.runtime.app_context.app_config if self.runtime.app_context else ApplicationConfig()
                    resource_dir = config.resource_dir or ApplicationConfig().resource_dir
                    values = {
                        **record_context,
                        "workspace_dir": self.files.workspace.as_posix(),
                        "resource_dir": self.runtime.to_workspace_relative(self.files.path(resource_dir)),
                        "max_local_search_calls": self.runtime.initial_config.max_local_search_calls,
                    }
                    if spec.name == "proactive-record":
                        if not record_context:
                            raise ValueError("proactive-record requires a background run with a record path")
                        values["recent_history_hours"] = self.runtime.initial_config.recent_history_hours
                    else:
                        memory_context = self._memory_context(template)
                        if "memory_directory" not in memory_context:
                            raise ValueError("memory-dream requires a bound memory target")
                        values.update(memory_context)
                        description = template.prompt_format("description", **values)
                    body = template.prompt_format("content", **values)
                else:
                    body = template.get_prompt("content")
                text = frontmatter.dumps(frontmatter.Post(body, name=spec.name, description=description)) + "\n"
                path = self.files.path(spec.path)
                marker = path.with_name(".reme-generated")
                for suffix in count(2):
                    if not path.exists() and not marker.exists():
                        break
                    path = self.files.checked(self.directory / ".generated" / f"{spec.name}.{suffix}" / "SKILL.md")
                    marker = path.with_name(".reme-generated")
                digest = sha256(text.encode()).hexdigest()
                stack.callback(self._remove_generated, path, digest)
                self.files.write_json(marker, digest)
                self.files.write(path, text, create_only=True)
                if self.files.read(path) != text:
                    raise FileExistsError(f"ReMe skill file was replaced: {path}")
                prepared.append(
                    spec.model_copy(
                        update={"description": description, "path": path.relative_to(self.files.workspace).as_posix()},
                    ),
                )
            self._stack = stack.pop_all()
            self.active_references = prepared

    def close(self):
        """Release the generated files and discard this use's binding."""
        self.active_references = None
        self._stack.close()

    @asynccontextmanager
    async def use(self, *, extra_skills=(), **record_context):
        """Own the generated set for one complete background execution."""
        try:
            await complete_in_thread(self.prepare, extra_skills=extra_skills, **record_context)
            yield
        finally:
            await complete_in_thread(self.close)
