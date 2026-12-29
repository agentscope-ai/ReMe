"""Export public reference data from configured components without starting services or opening user files."""

import json
import sys
from urllib.parse import unquote

from reme_app.utils import PromptHandler

from reme import ReMe
from reme.core.schema.file_transfer import FILE_TRANSFER_JOBS
from reme.core.workspace import BUILTIN_SKILLS, load_skill
from reme.plugins.context.components.agent.context import ContextAgent
from reme.plugins.context.components.agent.project import ProjectContextAgent
from reme.plugins.context.components.skill_catalog.base import BUILTIN, skill_paths
from reme.plugins.context.components.skill_catalog.local import skill_metadata
from reme.plugins.context.steps.read_inbox import ReadInboxStep, inbox_description
from reme.plugins.file_system.documents.summary import SUMMARY
from reme.plugins.file_system.transfer.client import TransferTool, transfer_schema


def builtin_skills(language):
    skills = {}
    for path in skill_paths(BUILTIN_SKILLS):
        name = path.parent.name
        data = load_skill(name, language)
        skills[name] = {"source": data.decode(), "frontmatter": skill_metadata(path, data)}
    return skills


def agent_reference(agent, skills):
    # A real project is selected by matching a working directory. The site uses placeholders.
    if isinstance(agent, ProjectContextAgent):
        directory = agent.project_dir("{project_name}")
    else:
        directory = agent.memory_dir({"session_key": "{harness}/{session_id}"})
    for path in agent.skills:
        if not path.is_within(BUILTIN) or path.parent.name not in skills:
            raise ValueError(f"Unexpected Skill in the public reference: {path}")
    if not agent.prompt.data.get("task", "").strip():
        raise ValueError(f"Missing default task for {agent.name}")
    return {
        "target": unquote(str(directory.child(SUMMARY))),
        "panels": {"query": agent.prompt.get_prompt("task"), "system": agent.system_prompt},
        "skills": [path.parent.name for path in agent.skills],
        "tools": agent.job_tools,
    }


def tool_panels(job, readonly, finance):
    language = job.app.config.language
    if job.full_name in {"file-system.shell", "file-system.python"}:
        step = job.app.registry.get("step", job.config.steps[0]["backend"])
        prompt = PromptHandler.for_class(step, language)
        return {
            "writable": job.description,
            "readonly": readonly.job_manager.jobs[job.name].description,
            "template": prompt.get_prompt(f"{job.name}_description"),
        }
    if job.full_name == "app.read_inbox":
        prompt = PromptHandler.for_class(ReadInboxStep, language)
        return {
            "harness": inbox_description(prompt, harness=True),
            "message": inbox_description(prompt, harness=False),
            "template": prompt.get_prompt("read_inbox_description"),
            "finance": inbox_description(prompt, harness=finance.inbox_class.uses_harness, agent_prompt=finance.prompt),
        }
    return {"description": job.description}


def reference(language):
    app = ReMe(language=language, config="default", plugins=["auto-finance"])
    readonly = ReMe(
        language=language,
        plugins=["file-system"],
        components={"file_system": {"default": {"settings": {"read_only": True}}}},
    )
    skills = builtin_skills(language)
    # Export just the compiled role and packaged defaults. Component settings can contain credentials.
    roles = {
        name: agent
        for name in app.component_names("context_agent")
        if isinstance(agent := app.loaded_component("context_agent", name), ContextAgent)
    }
    # Keep the preset agents ahead of separately installed examples in the explorer.
    names = sorted(roles, key=lambda name: app.registry.full_name("components.context_agent", name) != f"app.{name}")
    agents = {name: agent_reference(roles[name], skills) for name in names}
    bound = {tool for agent in agents.values() for tool in agent["tools"]}
    transfer = transfer_schema(PromptHandler.for_class(TransferTool, language))
    jobs = {}
    for name, job in app.job_manager.jobs.items():
        if not job.config.enabled or not (job.config.expose or name in bound):
            continue
        local = job.full_name in FILE_TRANSFER_JOBS
        jobs[name] = {
            "panels": tool_panels(job, readonly, roles["auto-finance"]),
            "parameters": transfer if local else job.schema(),
            "access": "local" if local else "public" if job.config.expose else "batch",
            "expose": job.config.expose,
            "mcp": app.runtime_plan.mcp_tools.get(name),
        }
    if missing := bound - jobs.keys():
        raise ValueError(f"Missing tool definitions: {sorted(missing)}")
    return {"agents": agents, "skills": skills, "jobs": jobs}


if __name__ == "__main__":
    data = {language: reference(language) for language in sys.argv[1:]}
    jobs = ReMe.plan({"plugins": ["file-system"]}).config.jobs
    data["fileJobs"] = [name for name, job in jobs.items() if job.enabled]
    print(json.dumps(data, ensure_ascii=False))
