# Backup and recovery

Back up the entire workspace to preserve notes, project bindings and processing progress. For remote storage, back up the remote directory during the same pause in writes.

## 1. Locate the data {#scope}

Look up the last working start command, working directory and config file. The workspace defaults to `.reme` under the startup directory unless you set `workspace_dir`. For Docker Compose, find the host path mounted at `/data`, normally `.reme` in the checkout.

| Storage | Back up | Common restore mistake |
| --- | --- | --- |
| Local | Entire workspace, including hidden files and subdirectories | Copying only project notes loses sessions, bindings and pending work |
| SQLite | Whole workspace after shutdown, including database and side files | A different storage name opens a new database |
| SSH or SFTP | Local workspace and configured remote root during the same pause in writes | A new local workspace still points to production remote storage |

The [storage example](./file_system.md) names its SQLite instance `notes`, giving `storage/sqlite/notes.db` by default. A different name changes the filename. Copying just a live `.db` file is insufficient for a full backup.

### What else belongs in the backup?

- `project/`, `session/`, `global/` and `plugin/` contain summaries and topic notes. Keep relative paths so links still resolve.
- `resource/` holds captured copies, images, source versions and read positions. `agents/` holds inboxes, bindings, custom tasks and reminder archives. Restore the capture and processing records together to reconcile progress.
- Preserve external YAML, launch scripts, environment settings and custom plugins. Record `reme version`, the image and actual mount paths. Secure tokens, model keys and remote credentials separately.

[Index snapshots](../../reme/components/index/snapshot.py) can be rebuilt from source files. Search snippets cannot restore original notes. Default [capture cleanup](./connector.md) can expire copies before the backup. For those, check for authorized originals.

## 2. Stop writes and archive {#archive}

Record a known note path, keyword and project. This Bash example backs up the [quick start workspace](./quick_start.md#notes). Set `src` to your actual directory. The default is `$PWD/.reme` and the SQLite exercise uses `$PWD/.reme-shell-demo/db`.

Pause writes and sync tasks. Stop a local service with Ctrl+C or use Compose [`down`](./deployment.md#docker-compose). Wait for shutdown, then check the source from the original launch directory.

```bash
src="$PWD/.reme"
ls -la "$src"
```

Keep the backup outside the workspace. Stay in the same terminal. Stop on any errors, especially unreadable files or a full disk.

```bash
umask 077
mkdir -p "$HOME/reme-backups" &&
backup=$(mktemp -d "$HOME/reme-backups/copy.XXXXXXXX") &&
tar -czf "$backup/workspace.tar.gz" -C "$src" . &&
tar -tzf "$backup/workspace.tar.gz" > /dev/null &&
echo "$backup"
```

`-C "$src" .` includes hidden files. Save the printed path. Compression does not encrypt private conversations. Store another verified copy on a protected separate disk or backup service in case the original disk fails.

## 3. Restore into a new directory {#restore}

Restore only a trusted archive. In a new terminal, set `backup` to the saved directory. This prints the new path only after extraction succeeds.

```bash
mkdir -p "$HOME/reme-backups" &&
restored=$(mktemp -d "$HOME/reme-backups/check.XXXXXXXX") &&
tar -xzf "$backup/workspace.tar.gz" -C "$restored" &&
echo "$restored"
```

If the original is still available and unchanged, check the paths in `src` and `restored` before comparing files.

```bash
diff -qr "$src" "$restored"
```

A silent `diff` with exit code 0 means the file contents match. Check ownership and access separately as the service user. If the original is gone, skip `diff` and use the note and query results you recorded.

## 4. Read a note and search for it {#verify}

Use `file_system` on a free port to check the copy without capture or model processing. Match the original storage. The SQLite example assumes the instance was named `notes`.

::: code-group

```bash [Local]
reme start config=file_system workspace_dir="$restored" service.port=2444
```

```bash [SQLite]
reme start config=file_system workspace_dir="$restored" service.port=2444 \
  components.storage.notes.backend=sqlite \
  components.file_system.default.storage=notes
```

:::

For remote storage, restore remote files into a **separate test directory**, then set the test host and path as in [Workspace and storage](./file_system.md). Keep custom directory names consistent.

In terminal two, substitute your note, keyword and project. Keep `port=2444` on every command to check the restored instance.

```bash
reme health_check port=2444 cli_json=true
reme shell port=2444 cmd="cat remefs://project/mailer/mon.md"
reme search port=2444 query=timeout path=remefs://project/mailer
reme list_context port=2444 type=project project_name=mailer
```

- Look for `Mail 42 arrived twice after a timeout.`. For missing files, check the path and backend first.
- Search should include `mon.md`. If rebuilding, wait for [index readiness](./memory_search.md#refresh) and retry.
- If a summary existed before backup, compare the decision in `project.items`. Two notes without `SUMMARY.md` can legitimately yield an empty list.

If you have a [session citation](./context.md#evidence), verify it with its original `expected_generation`. Restoring an unchanged copy or reconnecting to SFTP can change the storage version. ReMe checks the saved length and digest before accepting that copy. Changed or retired sources still return `source_expired`.

## 5. Switch over and keep a fallback {#switch}

Stop the test service. Restore the verified backup into a fresh production directory. Start with the original storage settings, port and permissions. For Compose, recreate the container with the new `REME_DATA_DIR`. Read a known note before allowing writes.

If capture was enabled, check the new machine’s log roots and [project bindings](./project_memory.md). After starting the original preset, check `reme manage_agent action=list` and `reme manage_reminder action=list`. Keep [read positions](../../reme/components/connector/harness/journal.py) and [pending batches](../../reme/components/inbox/batch.py) intact.

If checks fail, stop the new service and retain both copies. Reconcile any writes made after the switch before rolling back.
