"""ModelScope's repository and free CPU Studio lifecycle."""

import json
import re
from urllib.parse import urlsplit

import httpx

from deploy.space_cli import parse_space_url, resolve_slug

OFFICIAL = "AgentScope/ReMe"
TOKEN = "MODELSCOPE_API_KEY"
API = "https://modelscope.cn/openapi/v1/studios"


def request(method, path, token, **kwargs):
    """Call the authenticated Studio control plane."""
    response = httpx.request(method, API + path, headers={"Authorization": f"Bearer {token}"}, timeout=30, **kwargs)
    response.raise_for_status()
    result = response.json()
    if not result["success"]:
        raise RuntimeError(f"ModelScope {method} {path}: {result.get('code')}")
    return result.get("data")


def resolve_url(url, token):
    """Resolve repository URLs and the two ModelScope-hosted app domains."""
    host, name = parse_space_url(url, {"modelscope.cn", "www.modelscope.cn"}, "/studios/")
    if name:
        return name
    direct = re.fullmatch(r"studio-([a-z0-9-]+)\.api-inference\.modelscope\.net", host)
    web = re.fullmatch(r"([a-z0-9-]+)\.ms\.show", host)
    if not (direct or web):
        raise ValueError("Expected a ModelScope Studio URL")
    slug = (direct or web).group(1)

    def lookup(candidate):
        try:
            info = request("GET", f"/{candidate}", token)
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return None
            raise
        if urlsplit(info.get("host") or "").hostname in {host, f"{slug}.ms.show"}:
            return info["id"]
        return None

    return resolve_slug(slug, lookup)


def set_secret(name, token, key, value):
    """Add or replace a runtime secret on a private Studio."""
    info = request("GET", f"/{name}", token)
    if info["visibility"] != "private":
        raise ValueError("Set runtime secrets on a private Studio")
    path = f"/{name}/secrets"
    existing = request("GET", path, token)["secrets"]
    method = "PUT" if any(secret["key"] == key for secret in existing) else "POST"
    request(method, path, token, json={"key": key, "value": value})


def prepare(name, token, *, public):
    """Create or verify a Docker Studio using a free CPU allocation."""
    try:
        info = request("GET", f"/{name}", token)
    except httpx.HTTPStatusError as error:
        if not public or error.response.status_code != 404:
            raise
        choices = request("GET", "/hardware?sdk_type=docker", token)["hardware"]
        hardware = next((h["name"] for h in choices if h["resource_type"] == "free" and "cpu" in h["name"]), None)
        if not hardware:
            raise ValueError("No free CPU Studio is available") from error
        owner, repo = name.split("/")
        request(
            "POST",
            "",
            token,
            json={
                "owner": owner,
                "repo_name": repo,
                "sdk_type": "docker",
                "visibility": "public",
                "hardware": hardware,
            },
        )
        info = request("GET", f"/{name}", token)
    if info["visibility"] != ("public" if public else "private"):
        raise ValueError("Expected a public template or a private copy")
    choices = request("GET", "/hardware?sdk_type=docker&studio=" + name, token)["hardware"]
    free = {item["name"] for item in choices if item["resource_type"] == "free" and "cpu" in item["name"]}
    if info["hardware"] not in free:
        raise ValueError("Select free CPU hardware on the target Studio")
    return f"https://www.modelscope.cn/studios/{name}.git", "master"


def start(name, token, **_options):
    """Activate the Docker SDK only after the verified bundle is in the target repository."""
    if request("GET", f"/{name}", token)["sdk_type"] != "docker":
        request("PATCH", f"/{name}/settings", token, json={"sdk_type": "docker"})
    request("POST", f"/{name}/deploy", token)


def ready(name, token, _revision, fingerprint, committed_at):
    """Require this bundle to have finished startup after the Git commit."""
    # Read the platform's runtime logs; the publishing token never enters the hosted application.
    info = request("GET", f"/{name}", token)
    if info["sdk_type"] != "docker" or info["status"].lower() != "running":
        return False
    if info["visibility"] == "public":
        # The Studio can report the desired SDK while an older image still serves traffic.
        try:
            response = httpx.get(
                info["host"].rstrip("/") + "/reme-release",
                headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html", "Sec-Fetch-Mode": "navigate"},
                timeout=8,
            )
        except httpx.TransportError:
            return False
        if response.status_code != 200 or response.text != fingerprint:
            return False
    logs = request("GET", f"/{name}/logs/run", token)["logs"]
    markers = re.findall(r"ReMe Space ready (\d+) ([a-f0-9]{64})", json.dumps(logs))
    latest = max(((int(stamp), digest) for stamp, digest in markers), default=(0, ""))
    return latest[0] >= committed_at and latest[1] == fingerprint
