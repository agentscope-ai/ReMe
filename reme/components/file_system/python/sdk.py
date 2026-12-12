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

    def read(self, path, start_line=1, end_line=None):
        return self._invoke("read", dict(path=path, start_line=start_line, end_line=end_line))

    def write(self, path, content, mode="create", expected_version=None):
        return self._invoke(
            "write",
            dict(path=path, content=content, mode=mode, expected_version=expected_version),
        )

    def edit(self, path, old, new, replace_all=False, count=None, expected_version=None):
        return self._invoke(
            "edit",
            dict(
                path=path,
                old=old,
                new=new,
                replace_all=replace_all,
                count=count,
                expected_version=expected_version,
            ),
        )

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

    def command(self, name, argv, *, stdin=None):
        data = stdin.encode() if isinstance(stdin, str) else stdin or b""
        result = self._invoke("command", dict(name=name, argv=argv, stdin=base64.b64encode(data).decode()))
        result.stdout = base64.b64decode(result["stdout"])
        result["stdout"] = result.stdout
        return result

    def sort(self, *, stdin, unique=False, reverse=False, numeric=False):
        return self.command(
            "sort",
            [f for f, yes in (("-u", unique), ("-r", reverse), ("-n", numeric)) if yes],
            stdin=stdin,
        )

    def mkdir(self, path, *, parents=False):
        return self.command("mkdir", [*(["-p"] if parents else []), "--", path])

    def rm(self, path, *, recursive=False):
        return self.command("rm", [*(["-r"] if recursive else []), "--", path])

    def cp(self, src, dst, *, recursive=False, overwrite=False):
        return self.command(
            "cp",
            [
                *(["-r"] if recursive else []),
                *(["-f"] if overwrite else []),
                "--",
                src,
                dst,
            ],
        )

    def mv(self, src, dst, *, overwrite=False):
        return self.command("mv", [*(["-f"] if overwrite else []), "--", src, dst])

    def touch(self, path, *, create=True, atime=True, mtime=True):
        return self.command(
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
