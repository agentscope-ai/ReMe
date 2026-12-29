"""Parse deployment YAML with strict mapping keys and line-aware errors."""

import yaml

from ..schema import FlowError


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            if not isinstance(key, yaml.ScalarNode):
                raise FlowError("invalid_config", f"expected a scalar key at line {key.start_mark.line + 1}")
            value = self.construct_object(key)
            if value in keys:
                raise FlowError("invalid_config", f"duplicate YAML key at line {key.start_mark.line + 1}")
            keys.add(value)
        return super().construct_mapping(node, deep=deep)


def load_mapping(text: str) -> dict:
    try:
        data = yaml.load(text, Loader=_ConfigLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark else ""
        raise FlowError("invalid_config", f"invalid YAML{where}") from None
    if data is not None and not isinstance(data, dict):
        raise FlowError("invalid_config", "expected a YAML mapping")
    return data or {}
