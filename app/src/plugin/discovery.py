from importlib.metadata import PackageNotFoundError, entry_points, version


def discover(group):
    """Do not import plugins or reject unrelated duplicate names."""
    result = {}
    for entry in entry_points(group=group):
        result.setdefault(entry.name, []).append(entry)
    return result


def plugin_source(entry):
    return {"distribution": entry.dist.name, "module": entry.module, "version": entry.dist.version}


def check_requirements(dist):
    """Check the selected provider's direct dependencies without importing them."""
    from packaging.requirements import Requirement

    for raw in dist.requires or ():
        req = Requirement(raw)
        if req.marker and not req.marker.evaluate():
            continue
        try:
            installed = version(req.name)
        except PackageNotFoundError:
            raise ValueError(f"{dist.name} requires {req.name}{req.specifier}, package not installed") from None
        if not req.specifier.contains(installed, prereleases=True):
            raise ValueError(f"{dist.name} requires {req.name}{req.specifier}, installed {installed}")
