"""Hugging Face Gradio and ZeroGPU entry point."""

import hashlib
import json
import os
from pathlib import Path
import re
import site
import subprocess
import sys
import tempfile
import venv

import gradio as gr

if __package__:
    from .hosted import HERE, SPACE_ID, serve
else:
    from hosted import HERE, SPACE_ID, serve

TEMPLATE = "https://huggingface.co/api/spaces/jinliyl/ReMe"


def instance():
    """Identify this checkout from its platform environment, independently of incoming requests."""
    hf = os.getenv("SPACE_ID") or os.getenv("HF_SPACE_ID", "")
    host = (os.getenv("SPACE_HOST") or os.getenv("HF_SPACE_HOST", "")).split(",")[0].strip()
    if not SPACE_ID.fullmatch(hf) or not re.fullmatch(r"[a-z0-9-]+\.hf\.space", host):
        return None
    if os.getenv("HF_SPACE_ID", hf) != hf or os.getenv("HF_SPACE_HOST", host).split(",")[0].strip() != host:
        return None
    volume = Path("/data")
    workspace = volume / "reme" if volume.is_dir() and os.access(volume, os.W_OK) else Path.home() / ".local/share/reme"
    return f"https://huggingface.co/api/spaces/{hf}", f"https://{host}", str(workspace)


def mount(api, *, preview=False):
    """Register the Gradio SDK alongside the React homepage and HTTP API."""
    with gr.Blocks(analytics_enabled=False, title="ReMe Studio") as page:
        if preview:
            gr.HTML(
                '<iframe src="/studio-preview" title="Remy Chat"></iframe>',
                css_template="iframe { display: block; width: 100%; height: 100dvh; border: 0; }",
                apply_default_css=False,
                js_on_load=None,
            )
        else:
            gr.Button("Open ReMe Studio", link="/", link_target="_self")
        if os.getenv("ACCELERATOR") == "zero" or os.getenv("SPACES_ZERO_GPU") == "1":
            import spaces

            @spaces.GPU
            def check_gpu():
                return "Ready"

            gr.Button(visible=False).click(check_gpu, outputs=gr.Textbox(visible=False), api_visibility="private")
    # Registering the first GPU handler installs the Spaces SDK mount hook.
    gr.mount_gradio_app(api, page, path="/" if preview else "/gradio", ssr_mode=False, footer_links=[])


def workspace_python(release, directory):
    """Install the workspace wheels in their own environment and reuse the platform's Gradio SDK."""
    metadata = json.loads(release.read_bytes())
    wheels = [HERE / f"{name}-{metadata['version']}-py3-none-any.whl" for name in ("reme_ai", "reme_studio")]
    for wheel in wheels:
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != metadata["files"][wheel.name]:
            raise ValueError(f"Release checksum mismatch for {wheel.name}")
    python = directory / "bin" / "python"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(directory)
    # Some platforms install Gradio, torch and spaces in a virtual environment of their own.
    library = directory / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    (library / "host-gradio.pth").write_text("\n".join(site.getsitepackages()) + "\n", encoding="utf-8")
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheels[0]) + "[as,web]",
            wheels[1],
        ],
        check=True,
    )
    return python


def prepare():
    """Run the private worker with its bundled wheels and the platform SDK."""
    release = HERE / "reme-space.json"
    digest = hashlib.sha256(release.read_bytes()).hexdigest()
    directory = Path(tempfile.gettempdir()) / f"reme-space-{os.getuid()}-{digest}"
    if Path(sys.prefix) != directory:
        python = workspace_python(release, directory)
        env = {**os.environ, "VIRTUAL_ENV": str(directory), "PATH": f"{python.parent}:{os.environ['PATH']}"}
        os.execve(python, [str(python), str(HERE / "app.py")], env)


if __name__ == "__main__":
    serve(instance(), template=TEMPLATE, mount=mount, prepare=prepare)
