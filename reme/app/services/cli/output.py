import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ...schema import FlowError


async def save_output(output, call):
    path = output.expanduser()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise FlowError("invalid_request", f"Expected a regular output file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete results, including streams too large to buffer in memory.
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "result"
        with temp.open("w", encoding="utf-8") as stream:
            result = await call(stream)
            if result is not None:
                if not result["success"]:
                    return result
                answer = result["answer"]
                text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=2)
                stream.write(text)
        temp.replace(path)
    return result
