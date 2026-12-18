"""Standard-library-only proxy used inside the isolated Python child."""

import sys
import json
from _host import call
import base64


class ReMeOperationError(Exception):
    def __init__(self, error):
        self.code, self.message = error["code"], error["message"]
        super().__init__(self.message)


class Result(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class CommandResult(Result):
    @property
    def text(self):
        """Only complete, successful output is suitable for a text transformation."""
        if self.exit_code:
            raise ValueError(f"Command failed with exit code {self.exit_code}. Check stderr before using stdout.")
        if self.truncated:
            raise ValueError(
                "Output truncated. Use reme.iter_lines(path) for a large text file. Check writes before retrying."
            )
        return self.stdout.decode("utf-8")


def result(value):
    if isinstance(value, dict):
        return Result({key: result(item) for key, item in value.items()})
    if isinstance(value, list):
        return [result(item) for item in value]
    return value


class RemeProxy:
    def _invoke(self, method, payload):
        request = json.dumps([method, payload], ensure_ascii=False, allow_nan=False).encode()
        response = json.loads(call(request))
        if "error" in response:
            raise ReMeOperationError(response["error"])
        return result(response["result"])

    def apply_patch(self, patch):
        return self._invoke("apply_patch", dict(patch=patch))

    def view_image(self, path, detail="high"):
        return self._invoke("view_image", dict(path=path, detail=detail))

    def ls(self, path="remefs://", *, hidden=False):
        return self._invoke("ls", dict(path=path, hidden=hidden))

    def stat(self, path):
        return self._invoke("stat", dict(path=path))

    def find(self, path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False):
        return self._invoke(
            "find",
            dict(path=path, name=name, kind=kind, max_depth=max_depth, hidden=hidden),
        )

    def grep(
        self,
        pattern,
        path="remefs://",
        *,
        glob=None,
        literal=False,
        ignore_case=False,
        limit=100,
    ):
        return self._invoke(
            "grep",
            dict(
                pattern=pattern,
                path=path,
                glob=glob,
                literal=literal,
                ignore_case=ignore_case,
                limit=limit,
            ),
        )

    def _iterate(self, method, **options):
        cursor = None
        try:
            while True:
                page = self._invoke(method, options)
                cursor = page.cursor
                yield from page["items"]
                if cursor is None:
                    return
                options = dict(cursor=cursor)
                cursor = None
        finally:
            if cursor is not None and not sys.is_finalizing():
                self._invoke(method, dict(cursor=cursor, close=True))

    def iter_find(self, path="remefs://", *, name="*", kind=None, max_depth=None, hidden=False, page_size=256):
        return self._iterate(
            "iter_find",
            path=path,
            name=name,
            kind=kind,
            max_depth=max_depth,
            hidden=hidden,
            page_size=page_size,
        )

    def iter_grep(self, pattern, path="remefs://", *, glob=None, literal=False, ignore_case=False, page_size=256):
        return self._iterate(
            "iter_grep",
            pattern=pattern,
            path=path,
            glob=glob,
            literal=literal,
            ignore_case=ignore_case,
            page_size=page_size,
        )

    def iter_lines(self, path, *, keepends=False, page_size=4096):
        return self._iterate("iter_lines", path=path, keepends=keepends, page_size=page_size)

    def read_bytes(self, path):
        return base64.b64decode(self._invoke("read_bytes", dict(path=path)))

    def write_bytes(self, path, data, *, mode="create", expected_version=None):
        return self._invoke(
            "write_bytes",
            dict(
                path=path,
                data=base64.b64encode(data).decode(),
                mode=mode,
                expected_version=expected_version,
            ),
        )

    def _command(self, name, argv, *, stdin=b""):
        data = stdin.encode() if isinstance(stdin, str) else stdin
        reply = self._invoke(name, dict(argv=argv, stdin=base64.b64encode(data).decode()))
        reply["stdout"] = base64.b64decode(reply["stdout"])
        return CommandResult(reply)

    def cat(self, path, *, number=False):
        return self._command("cat", [*(["-n"] if number else []), "--", path])

    def head(self, path, *, n=10):
        return self._command("head", ["-n", str(n), "--", path])

    def tail(self, path, *, n=10):
        return self._command("tail", ["-n", str(n), "--", path])

    def sed(self, script, path=None, *, stdin=None, quiet=False, in_place=False):
        if (path is None) == (stdin is None):
            raise ValueError("sed requires exactly one of path or stdin")
        if in_place and path is None:
            raise ValueError("sed in_place requires a file path")
        args = [*(["-i"] if in_place else []), *(["-n"] if quiet else []), "-e", script]
        if path is not None:
            return self._command("sed", [*args, "--", path])
        return self._command("sed", args, stdin=stdin)

    def tee(self, path, *, stdin, append=False, create_only=False, expected_version=None):
        args = []
        if append:
            args.append("-a")
        if create_only:
            args.append("--create-only")
        if expected_version is not None:
            args.extend(["--expected-version", expected_version])
        return self._command("tee", [*args, "--", path], stdin=stdin)

    def sort(self, *, stdin, unique=False, reverse=False, numeric=False):
        return self._command(
            "sort",
            [f for f, yes in (("-u", unique), ("-r", reverse), ("-n", numeric)) if yes],
            stdin=stdin,
        )

    def mkdir(self, path, *, parents=False):
        return self._command("mkdir", [*(["-p"] if parents else []), "--", path])

    def rm(self, path, *, recursive=False):
        return self._command("rm", [*(["-r"] if recursive else []), "--", path])

    def cp(self, src, dst, *, recursive=False, overwrite=False):
        return self._command(
            "cp",
            [
                *(["-r"] if recursive else []),
                *(["--overwrite"] if overwrite else []),
                "--",
                src,
                dst,
            ],
        )

    def mv(self, src, dst, *, overwrite=False):
        return self._command("mv", [*(["--overwrite"] if overwrite else []), "--", src, dst])

    def touch(self, path, *, create=True, atime=True, mtime=True):
        return self._command(
            "touch",
            [
                *([] if create else ["-c"]),
                *(["-a"] if atime else []),
                *(["-m"] if mtime else []),
                "--",
                path,
            ],
        )


if __name__ == "__main__":
    code = sys.argv[1]
    sys.argv = ["<reme_python>"]
    exec(
        compile(code, "<reme_python>", "exec"),
        {
            "__name__": "__main__",
            "reme": RemeProxy(),
            "ReMeOperationError": ReMeOperationError,
        },
    )
