"""Bound ReMe skills and the files owned by one use of a Runtime."""

from contextlib import ExitStack, asynccontextmanager, suppress
import errno
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import frontmatter

from ....schema import SkillSpec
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

    def references(self):
        """Describe the current binding without creating files."""
        if self.active_references is not None:
            return self.active_references
        specs = []
        for name in self.runtime.binding.skills:
            if name in _TEMPLATES:
                path = self.files.checked(self.directory / ".generated" / name / "SKILL.md")
                description = _template(name, self.runtime.prompt.language).get_prompt("description")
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
                raise FileExistsError(f"Preserving modified ReMe skill file: {path}")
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
                    try:
                        self._remove_generated(marker.with_name("SKILL.md"), digest)
                    except FileExistsError as exc:
                        self.runtime.logger.warning(str(exc))

    def prepare(self, *, references=None, **record_context):
        """Publish each bound built-in once and roll back a partial set on error."""
        if self.active_references is not None:
            return
        specs = self.references() if references is None else references
        with ExitStack() as stack:
            for spec in specs:
                if spec.name not in _TEMPLATES:
                    continue
                template = _template(spec.name, self.runtime.prompt.language)
                if spec.name == "proactive-record":
                    if not record_context:
                        raise ValueError("proactive-record requires a background run with a record path")
                    body = template.prompt_format(
                        "content",
                        recent_history_hours=self.runtime.initial_config.recent_history_hours,
                        max_local_search_calls=self.runtime.initial_config.max_local_search_calls,
                        **record_context,
                    )
                else:
                    body = template.get_prompt("content")
                text = frontmatter.dumps(frontmatter.Post(body, name=spec.name, description=spec.description)) + "\n"
                path = self.files.path(spec.path)
                marker = path.with_name(".reme-generated")
                if path.exists() or marker.exists():
                    raise FileExistsError(f"Preserving existing ReMe skill file: {path}")
                digest = sha256(text.encode()).hexdigest()
                stack.callback(self._remove_generated, path, digest)
                self.files.write_json(marker, digest)
                self.files.write(path, text, create_only=True)
                if self.files.read(path) != text:
                    raise FileExistsError(f"ReMe skill file was replaced: {path}")
            self._stack = stack.pop_all()
            self.active_references = specs

    def close(self):
        """Release the generated files and discard this use's binding."""
        self.active_references = None
        self._stack.close()

    @asynccontextmanager
    async def use(self, **record_context):
        """Own the generated set for one complete background execution."""
        try:
            await complete_in_thread(self.prepare, **record_context)
            yield
        finally:
            await complete_in_thread(self.close)
