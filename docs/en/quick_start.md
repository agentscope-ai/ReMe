# Explore project notes with Shell and Python

Create two sample notes in the `mailer` project, count distinct tasks and check the original observation. No model key is required.

## Start a file service

Use Python 3.11 or newer. Open two terminals with the same virtual environment. Choose a new demo directory to avoid replacing existing notes. In terminal one, install ReMe and leave the service running.

```bash
python -m pip install "reme-ai[core]"
reme start config=file_system workspace_dir=.reme-shell-demo/mailer
```

For a source install, replace the first command with `python -m pip install -e ".[core]"` at the repository root. The `file_system` preset keeps this exercise local to your files. Running `reme start` alone selects [default](./configuration.md) and enables session watchers.

## Write two notes {#notes}

Run `reme health_check` in terminal two. Once it returns `healthy`, create the two notes. Use `remefs://` for all workspace paths, including patch headers.

```bash
reme shell cmd="mkdir -p remefs://project/mailer"
reme apply_patch <<'PATCH'
*** Begin Patch
*** Add File: remefs://project/mailer/mon.md
+Mail 42 arrived twice after a timeout.
+TODO trace message 42
*** Add File: remefs://project/mailer/tue.md
+The server accepted mail 42 before the client timed out.
+TODO trace message 42
+TODO test retry with the same message ID
*** End Patch
PATCH
```

Find all tasks with their paths and line numbers.

```bash
reme shell cmd="grep -n TODO remefs://project/mailer/*.md"
```

**Output**

```text
remefs://project/mailer/mon.md:2:TODO trace message 42
remefs://project/mailer/tue.md:2:TODO trace message 42
remefs://project/mailer/tue.md:3:TODO test retry with the same message ID
```

The search prints three lines. Two mention `trace message 42`. If you are following the [launch article](./blog/reme5.md), return to it now.

## Count distinct tasks

```bash
reme python <<'PY'
notes = reme.iter_grep("^TODO ", "remefs://project/mailer", glob="*.md")
print(len({hit.text.strip() for hit in notes}))
PY
```

**Output**

```text
2
```

Python counts identical task lines once. Both notes remain unchanged.

## Check Tuesday’s observation

```bash
reme shell cmd="head -n 1 remefs://project/mailer/tue.md"
```

**Output**

```text
The server accepted mail 42 before the client timed out.
```

The server accepted the email before the timeout. Next, check whether retrying with the same message ID causes duplicate delivery.

Here `mailer` names a sample folder. For automatic project context, [map the source working directories](./context.md) separately. Stop the service with Ctrl+C in the first terminal. Restart with the same workspace to read the notes again or [connect your agent](./integration.md).
