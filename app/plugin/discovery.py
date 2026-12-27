from importlib.metadata import entry_points


def discover(group):
    """Do not import plugins or reject unrelated duplicate names."""
    result = {}
    for entry in entry_points(group=group):
        result.setdefault(entry.name, []).append(entry)
    return result
