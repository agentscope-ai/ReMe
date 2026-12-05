"""Hugging Face's repository and free ZeroGPU lifecycle."""

import re
from urllib.parse import urlsplit

import httpx

from deploy.space_cli import parse_space_url, resolve_slug

OFFICIAL = "jinliyl/ReMe"
TOKEN = "HF_TOKEN"


def resolve_url(url, token):
    """Resolve a Hub repository URL or a provider-verified hf.space hostname."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    host, name = parse_space_url(url, {"huggingface.co"}, "/spaces/")
    if name:
        return name
    match = re.fullmatch(r"([a-z0-9-]+)\.hf\.space", host)
    if not match:
        raise ValueError("Expected a Hugging Face Space URL")
    api = HfApi(endpoint="https://huggingface.co", token=token)

    def lookup(candidate):
        try:
            info = api.space_info(candidate)
        except RepositoryNotFoundError as error:
            if error.response.status_code in {401, 404}:
                return None
            raise
        if urlsplit(info.host or "").hostname == host:
            return info.id
        return None

    return resolve_slug(match.group(1), lookup)


def set_secret(name, token, key, value):
    """Add or replace a runtime secret on a private Space."""
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co", token=token)
    info = api.space_info(name)
    if not info.private or getattr(info, "protected", False):
        raise ValueError("Set runtime secrets on a private Space")
    api.add_space_secret(name, key, value)


def prepare(name, token, *, public, **_options):
    """Create or check a Gradio Space on ZeroGPU."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(endpoint="https://huggingface.co", token=token)
    try:
        info = api.space_info(name)
    except RepositoryNotFoundError as error:
        if error.response.status_code not in {401, 404} or not public:
            raise
        api.create_repo(name, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=False)
        info = api.space_info(name)
    if info.sdk != "gradio" or info.private == public or getattr(info, "protected", False):
        raise ValueError("Expected a public Gradio template or a private Gradio copy")
    hardware = (info.runtime.requested_hardware or info.runtime.hardware) if info.runtime else None
    if hardware != "zero-a10g":
        raise ValueError("Select the free ZeroGPU hardware on the target Space")
    return f"https://huggingface.co/spaces/{name}", "main"


def start(name, token, *, changed, **_options):
    """Restart a failed existing deployment when no new push will trigger a build."""
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co", token=token)
    stage = api.get_space_runtime(name).stage
    if not changed and stage in {"PAUSED", "BUILD_ERROR", "RUNTIME_ERROR"}:
        api.restart_space(name, factory_reboot=stage == "BUILD_ERROR")


def ready(name, token, revision, fingerprint, _committed_at):
    """Verify the serving commit and, for a public template, its release probe."""
    from huggingface_hub import HfApi

    info = HfApi(endpoint="https://huggingface.co", token=token).space_info(name)
    if info.sha != revision:
        raise RuntimeError(f"{name} was updated by another publisher")
    runtime = info.runtime
    if not runtime or runtime.stage != "RUNNING" or runtime.raw.get("sha") != revision:
        return False
    if info.private:
        return True
    if not info.host:
        return False
    try:
        response = httpx.get(info.host.rstrip("/") + "/reme-release", timeout=8)
        return response.status_code == 200 and response.text == fingerprint
    except httpx.TransportError:
        return False
