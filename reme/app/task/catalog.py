from pydantic import ValidationError

from ..schema import FlowError


class TaskCatalog:
    def __init__(self, registry, sequences=None):
        self.types = registry.backends("task")
        self.sequences = sequences or {}
        for name, members in self.sequences.items():
            if name == "help" or name in self.types:
                raise ValueError(f"Task sequence {name} conflicts with a task or reserved command")
            if not members:
                raise ValueError(f"Empty task sequence: {name}")
            for member in members:
                if member not in self.types or not self.types[member].direct:
                    raise ValueError(f"{name}: unknown or non-direct task {member}")

    def _parameters(self, name):
        schemas = [self.describe(member)["parameters"] for member in self.sequences[name]]

        # Model titles can differ even when the CLI accepts the same inputs.
        def fields(schema):
            return {key: value for key, value in schema.items() if key != "title"}

        if any(fields(schema) != fields(schemas[0]) for schema in schemas[1:]):
            raise ValueError(f"{name}: tasks must share an input schema")
        return schemas[0]

    def commands(self):
        entries = {n: self.describe(n) for n, t in self.types.items() if t.direct}
        for name, members in self.sequences.items():
            entries[name] = {"name": name, "tasks": list(members), "parameters": self._parameters(name)}
        return entries

    def sequence(self, name, args):
        self._parameters(name)
        members = self.sequences[name]
        for member in members:
            self.validate(member, args, direct=True)
        return members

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
