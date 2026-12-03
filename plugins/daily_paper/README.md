# Daily Paper

[中文](README_ZH.md)

Daily Paper runs an event-driven paper research task. On startup and then hourly, its Connector reads up to 100 recent Hugging Face Daily Papers and publishes new or changed source records. The task reads the batch, checks related daily notes, and uses `read_paper` to inspect arXiv PDF pages when needed. It may recommend zero or more papers. `proactive-record` writes findings and hands requested reminders to Remy.

## Start a service

Use this checkout of ReMe 0.4.3 or a release containing plugin YAML skill discovery. Install the plugin in the same Python environment as ReMe. The profile uses the proactive Codex wrapper and its `LLM_API_KEY`, `LLM_BASE_URL` and optional `REME_MODEL_NAME` settings. The feed and PDF reader need outbound HTTPS to Hugging Face and arXiv.

```bash
python -m pip install -e reme_studio/web/python -e ".[core]"
reme plugins install plugins/daily_paper
reme start config=daily-paper
```

The dedicated profile uses `.reme-paper` relative to the launch directory. It enables the paper feed and turns off the inherited personal, desktop and finance collectors. The service can collect papers while the browser is closed. Inspect the paper task from a second terminal.

```bash
reme list_agent_inbox agent_name=paper
reme manage_proactive_runtime action=status agent_name=paper
reme list_task_reminders agent_name=paper
```

Edit `reme_agents/paper/TASK.md` in the workspace to change interests or reminder conditions. Each round reads this file. Source batches live in `resource/hf_papers/`. The Connector compares against published packages after restart. Identical papers, including changes only in votes, generate no event. Changes to the observed title, abstract, authors, publication date or project links are eligible for another review. The feed covers recent entries and can miss papers during extended downtime.

The packaged `paper-review` YAML skill guides the reading. The private `read_paper` tool accepts an arXiv ID and an optional one-based starting page. It returns up to three numbered excerpts of 4,000 characters each and marks clipped text. The default PDF download limit is 20 MiB. When only the abstract is available, the skill asks the agent to state that limitation. Records accumulate in `daily/YYYY-MM-DD/paper_*.md`. A batch with no key information can finish without a note. Once a native session exists, use `reme ask_agent agent_name=paper 'query=Why did you recommend this paper?'` to follow up.

## Live dashboard

After installation, run `reme start config=live` from the repository root and open `http://127.0.0.1:2333/`. ReMe serves `live/` and uses a dedicated `.reme-live` workspace. Paper collection and research continue while the browser is closed. The paper tab shows committed Markdown notes by round. News and BTC use local simulations.

The page subscribes to `POST /watch_proactive_overview` and reads eight notes per page from `POST /list_paper_records`. Pass the returned `next_cursor` as `before` to read the next page. The list covers the task's retained inbox receipts. Original notes remain in the workspace's `daily/` directory. For a public deployment, forward only the homepage, `/assets/`, and the two read-only POST routes through the same origin. Keep model credentials and service management endpoints on the backend. When `REME_API_TOKEN` is set, have the ingress attach `X-ReMe-API-Token` to the two upstream POST requests.

## Migration from 0.1

Start the `daily-paper` profile for the new workflow. The former `daily_paper` and `daily_paper_cron` jobs, fixed-size ranking pipeline and Cookbook DingTalk digest route have been removed. Earlier Markdown notes remain ordinary workspace files.
