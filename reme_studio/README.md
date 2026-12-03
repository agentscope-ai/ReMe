# ReMe Studio

[中文](README_ZH.md)

ReMe Studio shares one workbench across the web, desktop, Android and iOS, with Remy, Proactive Intelligence, Notebook,
and Knowledge.
Use Proactive Intelligence to manage background tasks and Notebook to capture todos and ideas.
On phones, Proactive Intelligence opens a directory. Tap **Overview** for the flow diagram or expand **Sources** or **Proactive Runtime** to open an item.
Desktop adds the Remy companion, tray, and native notifications. ReMe owns the sessions, task state, and workspace files.

## Run

Install `reme-ai[core]`, configure the model in the backend environment, and start ReMe in one terminal:

```bash
reme start config=proactive
```

Open <http://127.0.0.1:2333/> for Studio. Desktop opens Remy and restores the selected service. With no selection it uses the local address above. If the local port is free, Desktop starts the bundled Python runtime with the `proactive` service, including its scheduled screen capture and local Codex and Claude Code dialogue collection. Closing the window keeps it running. Quitting allows up to ten seconds to close processes started by Desktop. Independently started services continue running. Android and iOS open the connection screen on first launch and restore the selected service on subsequent launches.
Open **Settings → Connection** and select **＋** to add a service. Choose a local port (default 2333), a ModelScope Docker Studio, a Hugging Face Gradio Space, or a self-hosted HTTP(S) URL. For ModelScope, paste the HTTPS app root (`.ms.show`) or dedicated API root. The hosted web app uses its same-origin session. Desktop and mobile use the dedicated API and a ModelScope token. For a private Hugging Face Space, use its `.hf.space` root and a read token. If the instance sets `REME_API_TOKEN`, enter it in the ReMe API token field. On a phone, choose Self-hosted service to connect to a computer. Web defaults to the current site.
Give each connection an optional name. **Save and connect** selects the first service. With a service selected, **Save** adds a standby and **Connect** switches after verification. Each row has a menu to edit the name or credentials and to forget the connection. After forgetting the current service, mobile opens connection setup. Desktop uses its local service on the next launch.

If Studio finds an old or damaged settings file, it keeps the file and shows a warning. Saving a verified connection replaces the file. Choose **Settings → Advanced → Reset device settings** to clear saved connections, credentials and preferences in that file. If Studio opens the connection setup screen while offline, the same action is available under **Advanced**. ReMe stores workspace files and conversations on the service.

### Settings ownership

| Scope | Settings and behavior |
| --- | --- |
| Connection on this device | `connections` is a list of records. Each has a unique normalized `endpoint`, a `mode`, and optional `name`, `apiToken`, and `platformToken` fields. A single `activeEndpoint` selects the service. Desktop protects tokens with Electron safe storage, Android with Keystore, and iOS with Keychain references. Web uses the site's IndexedDB. Desktop watches `desktop/settings.json` for external edits and preserves unknown fields. |
| Studio on this device | UI language, theme, transparency, notifications, quiet time, voice interaction and volume, companion visibility, scale, activity, sleep, and window geometry apply across services. Sidebar layout is a separate frontend preference. |
| Service and workspace on this device | Desktop Codex / Claude Code collection choices belong to the endpoint and workspace. Presentation and read receipts also include the session. Drafts, file selections, subscriptions, and playback belong to the current view or session. |
| ReMe service and its workspace | The launch preset, workspace path, time zone, backend language, model providers and keys, ASR/TTS service and voice, tasks, connectors, sessions, notes, and memory files come from the selected backend. Forgetting a connection removes its local record and credentials. |

## Develop

From the repository root with Node.js 22.13+:

```bash
npm ci --prefix reme_studio
npm run dev --prefix reme_studio
npm run dev:desktop --prefix reme_studio
```

The Web dev server proxies requests to ReMe at port 2333. Build with `npm run build:static --prefix reme_studio`
to serve directly from ReMe. Run `npm test --prefix reme_studio` to run the shared and app-specific tests.

- `client/` owns the HTTP/SSE contract, session state, and request handling.
- `workbench/` owns the shared React views and interactions.
- `desktop/` owns the Electron app, IPC, desktop integration and Remy animation for Windows, macOS and Linux.
- `web/` owns the browser entry point and static packaging.
- `mobile/` owns the shared mobile entry point and native bridge. Build and run the native hosts using their
  [Android](mobile/android/README.md) and [iOS](mobile/ios/README.md) guides.

Run `npm run build:mobile --prefix reme_studio` for the Android web assets and add `-- --mode ios` for iOS.

## Release

Run `python scripts/bump_version.py X.Y.Z` to update the shared version. Publishing a GitHub Release distributes
the PyPI packages, the npm package, the desktop installers, and the Docker image from the same tag.

To publish selected outputs, run **Release / ReMe** from the release tag, for example
`gh workflow run release-python.yml --ref vX.Y.Z`. Select PyPI, npm, desktop, or Docker. All four are selected by
default. Desktop uploads Windows, macOS, and Linux installers to the matching release and creates one if needed.
Mark that release as **Latest** in GitHub when it is
ready for Desktop's update channel. Manual Docker runs publish the versioned tag. Android and iOS releases are disabled.

PyPI and npm Trusted Publishing use `release-python.yml`. The GitHub `pypi` and `npm` environments must allow release
tags such as `v*`.

Desktop preview releases are distributed through GitHub Releases without Apple or Windows release certificates.
macOS builds use an ad-hoc signature without Apple notarization; Windows installers are unsigned. On first launch,
the operating system may ask you to approve running the downloaded app.

In Desktop, **Check for updates** sits above Settings. Windows and Linux AppImage release builds check GitHub Releases,
download the update on request, and replace the installed app when the user chooses **Restart to install**. Downloads
are checked against the release metadata's SHA-512 checksum. macOS and local preview builds open the GitHub downloads
page because the native macOS updater requires a release signing identity.

On macOS, quit Desktop and replace `/Applications/ReMe Studio.app` with the new app from the DMG. On Windows,
you can also run the new installer with the existing installation directory and user scope. These upgrades preserve
Desktop settings and the ReMe workspace. Upgrade the ReMe service separately if needed.

Local `pack` and `dist` builds reuse `desktop/dist.noindex/` to keep generated apps out of Spotlight. Use
`npm run dev:desktop` for routine previews; custom preview output directories should also end in `.noindex`.
