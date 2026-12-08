# ReMe Studio for desktop

Desktop opens Remy and restores the selected connection. The default is `http://127.0.0.1:2333`. Use
**Settings → Connection** to select **Local service** or manage connections under **Remote service**. Use
**Settings → Data reporting** to enable local dialogue uploads to the active remote workspace. To run the workbench from a checkout, use
`npm run dev:desktop` in `reme_studio/`. See the [Studio guide](../README.md) for setup.

When the local port is free, Desktop starts the bundled `setup` preset, then launches its configured backend once the
required model fields are available. Setup offers local configuration and remote connections. An existing listener is
managed by its original process. The default `proactive` preset enables scheduled screen capture and collection of local
Codex and Claude Code dialogues.
[Proactive runtime jobs](../../docs/en/proactive_runtime.md)

Choose **Quit and stop local backend** from the tray or companion menu to stop a Desktop-owned service.

## Settings and startup

The desktop stores connections, preferences, and `localBackend` in one `desktop/settings.json` under Electron’s
user-data directory. On macOS the default root is `~/Library/Application Support/ReMe Studio`, and on Windows it is
`%APPDATA%\ReMe Studio`. `localBackend` records the Desktop-owned listener, CLI arguments, and explicit environment
overrides. Electron protects model, speech, and connection credentials with the system credential store.

On first launch, the built-in local connection is selected. Local setup defaults to Codex, the host time zone, and
`~/.reme/` on a new installation. Existing launches keep their workspace. Set the model API address, model ID, and API
key before starting. The top-right language control defaults to English and seeds the local backend language during
setup. The backend reads `.env` from `desktop/backend`. Saved overrides take precedence over the process environment
and `.env`. A remote or separately launched local service uses its own startup settings.

**Save and restart** commits the Desktop-owned launch to `settings.json` after the replacement worker is ready.
Reopening or upgrading the app restores the selected connection and saved local launch. Invalid settings can be reset
from **Settings → Advanced** or the setup screen. Reset clears Desktop configuration and stops its owned worker.
You can also quit Studio, remove `desktop/settings.json`, and reopen Studio to start with fresh settings.
ReMe keeps the workspace files and conversations.

For example, this desktop profile keeps a local launch and three remote connections, with Hugging Face selected.
The token and key placeholders represent values protected by Studio after connection verification or backend setup.

```json
{
  "language": "zh",
  "activeEndpoint": "https://example-reme.hf.space",
  "connections": [
    { "endpoint": "http://127.0.0.1:2333", "mode": "local" },
    {
      "endpoint": "https://studio-example-reme.api-inference.modelscope.net",
      "mode": "modelscope",
      "platformToken": "<protected ModelScope token>"
    },
    {
      "endpoint": "https://example-reme.hf.space",
      "mode": "huggingface",
      "platformToken": "<protected Hugging Face token>"
    },
    {
      "endpoint": "https://reme.example.com",
      "mode": "selfHosted",
      "apiToken": "<protected ReMe API token>"
    }
  ],
  "localBackend": {
    "endpoint": "http://127.0.0.1:2333",
    "cli_args": {
      "config": "proactive",
      "workspace_dir": "~/.reme/",
      "language": "en",
      "service": { "host": "127.0.0.1", "port": 2333 }
    },
    "env": {
      "LLM_API_KEY": "<protected model API key>",
      "LLM_BASE_URL": "https://models.example.com/v1",
      "REME_MODEL_NAME": "qwen4-max"
    }
  }
}
```

The main process owns the service connection, notifications, and companion state. The sandboxed preload exposes typed
IPC to the windows. Remy, Proactive Intelligence, Notebook, and Knowledge render through the shared workbench.

On macOS, closing the workbench hides its window. Click the ReMe Studio icon in the Dock or choose **Chat with Remy**
from the ReMe menu bar icon to reopen it.

From `reme_studio/`:

```bash
npm exec -w desktop -- install-electron
npm test -w desktop
npm run dist -w desktop
```

Packaging requires Python and uv on the build host. The installer includes the local service, the dialogue collector, and their Python runtime. For these features in a development checkout, run `npm run bundle:backend -w desktop` before `npm run dev:desktop`.

Building a desktop installer requires the host platform. The Electron app uses the ReMe release version.

`pack` and `dist` reuse `dist.noindex/`, keeping generated apps out of macOS Spotlight. Use `npm run dev:desktop`
for previews instead of creating a separate packaged app for every change. Custom preview output directories should
also end in `.noindex`.

For repeated local macOS installs, run `bash reme_studio/desktop/scripts/install-macos.sh` from the repository root
(add `--conda` to reuse the active ReMe Conda environment). The script creates and reuses **ReMe Studio Local Signing**
in your default user keychain, trusted for code signing only. macOS may ask you to approve keychain access during setup.
The certificate and private key stay outside the repository; keep them to preserve the app's identity across builds.
Set `CSC_NAME` to select an existing signing identity instead. Local builds are not notarized.
When switching from an ad-hoc build, quit Studio, remove its old Screen & System Audio Recording entry, add
`/Applications/ReMe Studio.app` again, enable it, and relaunch. Reusing the signing identity avoids the signature mismatch
caused by rebuilding with ad-hoc signing; it does not bypass macOS permission prompts.

To upgrade on macOS, quit ReMe Studio and replace `/Applications/ReMe Studio.app` with the new app from the DMG.
On Windows, run the new installer with the existing installation directory and user scope, or use the in-app updater.
Windows and Linux AppImage in-app updates replace the installed app and restart it without an installation wizard.
Upgrades preserve Desktop settings and the ReMe workspace. GitHub preview releases do not require platform signing
credentials; macOS uses the downloads page. See the [release guide](../README.md#release) for distribution details.
