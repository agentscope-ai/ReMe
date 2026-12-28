"""Render the installed presets without opening a workspace or starting any connectors."""

import json
import sys

from reme import ReMe


def reference(preset, language):
    app = ReMe(config=preset, language=language)
    jobs = {}
    mcp_tools = app.runtime_plan.mcp_tools
    for name, job in app.job_manager.jobs.items():
        if not job.config.enabled:
            continue
        jobs[name] = {
            "description": job.description,
            "parameters": job.schema(),
            "expose": job.config.expose,
            "mcp": mcp_tools.get(name),
        }
    # Export only prompt inputs. Other component settings can contain credentials.
    agents = {
        name: {
            "backend": binding.backend.rsplit(".", 1)[-1],
            "skills": binding.settings.get("skills", []),
            "job_tools": binding.settings["job_tools"],
        }
        for name, binding in app.config.components.get("context_agent", {}).items()
    }
    return {"jobs": jobs, "agents": agents}


if __name__ == "__main__":
    print(
        json.dumps(
            {language: reference("default", language) for language in sys.argv[1:]}
            | {"file_system": list(reference("file_system", "en")["jobs"])}
        )
    )
