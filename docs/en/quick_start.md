# Make a handoff in ten minutes

Use two fictional mail incident notes to merge repeated tasks while preserving their sources. No model key is required.

## Start a file service

Open two Bash terminals at the ReMe source root with the same Python 3.11+ virtual environment and a Rust toolchain. Choose a fresh workspace to avoid overwriting notes. Leave the first terminal running.

```bash
python -m pip install ./rust -e .
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

## Write two notes {#notes}

In the second terminal, check `reme health_check` and run the following commands.

```bash
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: project/mon.md
+Mail 42 arrived twice after a timeout.
+TODO trace message 42
*** Add File: project/tue.md
+The server accepted mail 42 before the client timed out.
+TODO trace message 42
+TODO test retry with the same message ID
*** End Patch
PATCH
reme shell cmd="grep -n TODO remefs://project/*.md"
```

The search prints three lines. Two mention `trace message 42`. If you are following the [launch article](./blog/reme5.md), return to it now.

## Merge tasks and retain evidence

```bash
reme python <<'PY'
tasks = {}
for hit in reme.iter_grep("^TODO ", "remefs://project", glob="*.md"):
    tasks.setdefault(hit.text.strip(), []).append(f"{hit.path}#{hit.line}")
lines = [f"{task} ({', '.join(refs)})" for task, refs in tasks.items()]
reme.tee("remefs://project/handoff.md", stdin="\n".join(lines), create_only=True)
print(len(tasks))
PY
reme shell cmd="cat remefs://project/handoff.md"
```

The count is `2`. One task references both `mon.md#2` and `tue.md#2`. The script uses `#` for the original line number. Run the last command in a new terminal to pick up the handoff.

## Stop and resume

Press Ctrl+C in the first terminal. The files remain in `.reme-shell-demo/mailer`. Restart with the same workspace to read them. The script uses `create_only=True` to protect the existing handoff. Use a fresh workspace to repeat the experiment. Next, [connect an agent](./integration.md) or [enable context processing](./configuration.md).
