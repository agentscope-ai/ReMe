from pydantic import ValidationError

from ..schema import FlowError


class TaskCatalog:
    def __init__(self, registry):
        self.types = registry.backends("task")

    def get(self, name):
        if name not in self.types:
            raise FlowError("not_found")
        return self.types[name]

    def validate(self, name, args, direct=False):
        cls = self.get(name)
        if direct and not cls.direct:
            raise FlowError("forbidden")
        try:
            return cls.input_model.model_validate(args).model_dump(mode="json")
        except ValidationError:
            raise FlowError("invalid_request", "invalid task arguments") from None

    def describe(self, name):
        cls = self.get(name)
        return {
            "name": name,
            "parameters": cls.input_model.model_json_schema(),
            "direct": cls.direct,
        }
