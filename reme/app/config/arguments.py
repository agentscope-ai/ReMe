import json


def parse(values, *, deployment=False):
    root = {}
    for arg in values:
        k, sep, v = arg.partition("=")
        if not sep or not all(k.split(".")):
            raise ValueError(f"expected name=value: {k}")
        node = root
        parts = k.split(".")
        offset = 1 if parts[0] == "cli_args" else 0
        if deployment or offset:
            path = parts[offset:]
            if len(path) >= 4 and path[0] in {"jobs", "schedules"} and path[2] not in {"params", "defaults", "steps"}:
                parts[offset + 1 : offset + 3] = [".".join(path[1:3])]
            elif len(path) >= 5 and path[0] == "components" and path[3] not in {"settings", "refs"}:
                parts[offset + 2 : offset + 4] = [".".join(path[2:4])]
        *parents, key = parts
        for name in parents:
            node = node.setdefault(name, {})
            if not isinstance(node, dict):
                raise ValueError(f"conflicting argument: {k}")
        if key in node:
            raise ValueError(f"duplicate argument: {k}")
        try:
            node[key] = json.loads(v)
        except ValueError:
            node[key] = v
    return root
