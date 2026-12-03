# ReMe Studio for desktop

Desktop opens Remy and restores the selected connection. The default is `http://127.0.0.1:2333`. Use
**Settings → Connection** to add or switch services. To run the workbench from a checkout, use
`npm run dev:desktop` in `reme_studio/`. See the [Studio guide](../README.md) for setup.

When the local port is free, Desktop runs `reme start config=proactive exit_on_stdin_eof=true` with its bundled Python.
The CLI reads `.env` from the backend directory and uses `desktop/backend/workspace` under Electron’s user-data directory.
The preset enables scheduled screen capture and collection of local Codex and Claude Code dialogues.
[Proactive runtime jobs](../../docs/en/proactive_runtime.md)

Closing the workbench window keeps the service running. Quitting Desktop closes the CLI’s input pipe so the HTTP worker
can finish requests and close the application. Desktop gives its processes up to five seconds to exit. Services started
from a terminal keep running.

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

To upgrade on macOS, quit ReMe Studio and replace `/Applications/ReMe Studio.app` with the new app from the DMG.
On Windows, run the new installer with the existing installation directory and user scope, or use the in-app updater.
Windows and Linux AppImage in-app updates replace the installed app and restart it without an installation wizard.
Upgrades preserve Desktop settings and the ReMe workspace. GitHub preview releases do not require platform signing
credentials; macOS uses the downloads page. See the [release guide](../README.md#release) for distribution details.
