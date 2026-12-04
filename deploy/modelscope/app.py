"""ModelScope Docker entry point. The image serves ReMe directly on port 7860."""

import os
import re

if __package__:
    from .hosted import SPACE_ID, serve
else:
    from hosted import SPACE_ID, serve

TEMPLATE = "https://modelscope.cn/openapi/v1/studios/AgentScope/ReMe"


def instance():
    """Identify this Studio from the platform environment, without consulting request headers."""
    studio = os.getenv("STUDIO_ID", "")
    function = os.getenv("FC_FUNCTION_NAME", "")
    if studio:
        if not SPACE_ID.fullmatch(studio):
            return None
        if function and not re.fullmatch(
            r"studio_" + re.escape(studio.lower().replace("/", "_")) + r"_\d+_[a-f0-9]+",
            function.lower(),
        ):
            return None
    else:
        # A Docker build has no Git checkout. FC supplies the running copy's owner, repo and build suffix.
        match = re.fullmatch(r"studio_([a-z0-9.-]+)_([a-z0-9.-]+)_\d+_[a-f0-9]+", function.lower())
        if not match:
            return None
        studio = "/".join(match.groups())
    host = studio.lower().replace("/", "-").replace("_", "-") + ".ms.show"
    if os.getenv("STUDIO_HOST", host).removeprefix("https://").rstrip("/") != host:
        return None
    return f"https://modelscope.cn/openapi/v1/studios/{studio}", f"https://{host}", "/mnt/workspace/reme-data"


if __name__ == "__main__":
    serve(instance(), template=TEMPLATE)
