"""Isolated child bootstrap. This file uses only the Python standard library."""

import json
import os
import struct
import sys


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
    def __init__(self, reader, writer, bootstrap):
        self._reader, self._writer, self._bootstrap, self._sequence = reader, writer, bootstrap, 0

    def _invoke(self, method, payload):
        self._sequence += 1
        envelope = dict(
            token=self._bootstrap["token"],
            session=self._bootstrap["session"],
            sequence=self._sequence,
            method=method,
            payload=payload,
        )
        data = json.dumps(envelope, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > self._bootstrap["message_bytes"]:
            raise ValueError("RPC request is too large")
        if len(data) <= self._bootstrap["frame_bytes"]:
            self._send_frame(data)
        else:
            self._send_frame(json.dumps(dict(type="chunks", length=len(data))).encode())
            size = self._bootstrap["chunk_bytes"]
            for offset in range(0, len(data), size):
                self._send_frame(data[offset : offset + size])
        self._writer.flush()
        response = json.loads(self._read_frame(self._bootstrap["frame_bytes"]))
        if response.get("type") == "chunks":
            length = response["length"]
            if type(length) is not int or not 0 < length <= self._bootstrap["message_bytes"]:
                raise ValueError("RPC response is too large")
            data = bytearray()
            while len(data) < length:
                chunk = self._read_frame(min(self._bootstrap["chunk_bytes"], length - len(data)))
                if not chunk:
                    raise EOFError("RPC data stream ended")
                data.extend(chunk)
            response = json.loads(data)
        if response.get("sequence") != self._sequence:
            raise ValueError("RPC response sequence mismatch")
        if "error" in response:
            raise ReMeOperationError(response["error"])
        return result(response["result"])

    def _send_frame(self, data):
        self._writer.write(struct.pack("!I", len(data)) + data)

    def _read_frame(self, maximum):
        header = self._reader.read(4)
        if len(header) != 4:
            raise EOFError("ReMe RPC disconnected")
        size = struct.unpack("!I", header)[0]
        if size > maximum:
            raise ValueError("RPC response is too large")
        data = self._reader.read(size)
        if len(data) != size:
            raise EOFError("ReMe RPC disconnected")
        return data

    def read(self, path, start_line=1, end_line=None):
        return self._invoke("read", dict(path=path, start_line=start_line, end_line=end_line))

    def write(self, path, content, mode="create", expected_version=None):
        return self._invoke("write", dict(path=path, content=content, mode=mode, expected_version=expected_version))

    def edit(self, path, old, new, replace_all=False, count=None, expected_version=None):
        return self._invoke(
            "edit",
            dict(path=path, old=old, new=new, replace_all=replace_all, count=count, expected_version=expected_version),
        )

    def rg(self, pattern="", paths=None, fixed=False, globs=None, limit=100, cursor=None):
        return self._invoke(
            "rg", dict(pattern=pattern, paths=paths, fixed=fixed, globs=globs, limit=limit, cursor=cursor)
        )

    def stat(self, path):
        return self._invoke("stat", dict(path=path))

    def ls(self, path=".", hidden=False):
        return self._invoke("ls", dict(path=path, hidden=hidden))

    def find(self, path=".", pattern="*", kind=None, depth=None, hidden=False):
        return self._invoke("find", dict(path=path, pattern=pattern, kind=kind, depth=depth, hidden=hidden))

    def tree(self, path=".", depth=None, hidden=False):
        return self._invoke("tree", dict(path=path, depth=depth, hidden=hidden))

    def mkdir(self, path, parents=False):
        return self._invoke("mkdir", dict(path=path, parents=parents))

    def cp(self, src, dst, recursive=False, overwrite=False):
        return self._invoke("cp", dict(src=src, dst=dst, recursive=recursive, overwrite=overwrite))

    def mv(self, src, dst, overwrite=False):
        return self._invoke("mv", dict(src=src, dst=dst, overwrite=overwrite))

    def rm(self, path, recursive=False, force=False):
        return self._invoke("rm", dict(path=path, recursive=recursive, force=force))

    def head(self, path, n=10, unit="lines"):
        return self._invoke("head", dict(path=path, n=n, unit=unit))

    def tail(self, path, n=10, unit="lines", from_start=False):
        return self._invoke("tail", dict(path=path, n=n, unit=unit, from_start=from_start))

    def diff(self, left, right):
        return self._invoke("diff", dict(left=left, right=right))


def main():
    bootstrap = json.loads(sys.stdin.buffer.readline())
    with os.fdopen(int(sys.argv[1]), "rb") as reader, os.fdopen(int(sys.argv[2]), "wb") as writer:
        proxy = RemeProxy(reader, writer, bootstrap)
        code = compile(bootstrap["code"], "<reme_python>", "exec")
        sys.argv = ["<reme_python>"]
        exec(code, {"reme": proxy, "ReMeOperationError": ReMeOperationError, "__name__": "__main__"})


if __name__ == "__main__":
    main()
