# ReMe Studio

[中文](README_ZH.md)

ReMe Studio provides Remy, Proactive Intelligence, Notebook, and Knowledge on web, desktop, Android, and iOS.
Desktop and web use a workbench with a navigation rail, module sidebars, and a content area. Desktop adds the Remy companion, tray, and native notifications.
Android and iOS use a drawer and full-screen pages. In Proactive Intelligence, **Overview** shows a list of data sources and task states. ReMe owns the sessions, task state, and workspace files.

Desktop saves connections, preferences, and its owned backend's `localBackend` launch settings in `desktop/settings.json`.
On first launch it tries the local service and offers setup or a remote connection when configuration is needed.
**Save and restart** saves the launch after the replacement worker is ready, so the configuration survives relaunch and upgrades.
Android and iOS save their connections and preferences in their own app data. Reset is available from settings or connection
setup and leaves workspace data with ReMe. [Desktop settings and startup](desktop/README.md#settings-and-startup)

## Run

Install `reme-ai[core]`, configure the model in the backend environment, and start ReMe in one terminal:

```bash
reme start config=proactive
```

Open <http://127.0.0.1:2333/> for Studio. Desktop restores the selected service or uses the local address above by default. If the local port is free, Desktop starts the bundled setup service and applies the local launch settings once the required configuration is available. The default `proactive` preset enables scheduled screen capture and local Codex and Claude Code dialogue collection. Closing the window keeps the service running. Quitting allows up to ten seconds to close processes started by Desktop. Independently started services continue running. Android and iOS open the connection screen on first launch and restore the selected service on subsequent launches.
On first launch, Desktop shows **Local service** and **Remote service**, with the local service selected. The same options are in **Settings → Connection**. Local setup defaults to Codex and `~/.reme/` on a new installation. It uses the host time zone and requires a model API URL, model ID, and API key. The top-right language control defaults to English and also sets the language of a newly configured local backend. Select **Remote service** to add or switch to a ModelScope Docker Studio, a Hugging Face Gradio Space, or a self-hosted HTTP(S) service. Android and iOS offer the same three choices in their connection screen. To reach a computer from a phone, choose **Self-hosted service** and enter its reachable address. Web defaults to the current site.

For ModelScope, paste the HTTPS app root (`.ms.show`) or dedicated API root. The hosted web app uses its same-origin session. Desktop and mobile use the dedicated API and a ModelScope token. For a private Hugging Face Space, use its `.hf.space` root and a read token. Studio asks for a ReMe API token on these hosted services only when the instance requires it. The self-hosted form always shows an optional ReMe API token field.

On desktop, **Settings → Data reporting** enables new local Codex and Claude Code dialogues for the connected remote workspace. Each source is off by default and becomes configurable when the service supports receiving uploads.

On desktop, the Settings gear and the **Settings** breadcrumb open the settings home. The breadcrumb goes to the parent page. The arrows step through visited pages, and the sidebar button controls the layout.

**Connect and continue** verifies the service, saves its credentials, and switches to it. Connection labels come from the Space name or host. The connection menu supports editing credentials. Saved remote connections can also be forgotten. After forgetting the current remote service, mobile opens connection setup and Desktop switches to its local service.

If Studio finds an old or damaged settings file, it keeps the file and shows a warning. Saving a verified connection replaces the file. Choose **Settings → Advanced → Reset device settings** to clear saved connections, credentials and preferences in that file. On mobile, connection setup offers **Recovery options** when device settings need repair or the saved service cannot connect. The web connection screen offers the same action under **Advanced**. ReMe stores workspace files and conversations on the service.

### Access over LAN HTTP

For self-hosted Web Studio, HTTP on a LAN IP or VPN hostname is not a browser secure context.
Current Studio can generate conversation IDs without `crypto.randomUUID`, but microphone recording and browser
location still require a secure context and user permission. Use HTTPS with a certificate trusted by the device
for these features. See [LAN HTTP troubleshooting](../docs/en/operations.md#studio-works-on-localhost-but-fails-over-lan-http)
for the older conversation error, rebuilding static assets, and permission checks.

### Settings ownership

| Scope | Settings and behavior |
| --- | --- |
| Connection on this device | `connections` is a list of records. Each has a unique normalized `endpoint`, a `mode`, and optional `name`, `apiToken`, and `platformToken` fields. A single `activeEndpoint` selects the service. Desktop protects tokens with Electron safe storage, Android with Keystore, and iOS with Keychain references. Web uses the site's IndexedDB. Desktop watches `desktop/settings.json` for external edits and preserves unknown fields. |
| Studio on this device | UI language, theme, transparency, notifications, quiet time, voice interaction and volume, companion visibility, scale, activity, sleep, and window geometry apply across services. Sidebar layout is a separate frontend preference. |
| Service and workspace on this device | Desktop Codex / Claude Code collection choices belong to the endpoint and workspace. Presentation and read receipts also include the session. Drafts, file selections, subscriptions, and playback belong to the current view or session. |
| ReMe service and its workspace | The launch preset, workspace path, time zone, backend language, model providers and keys, ASR/TTS service and voice, tasks, connectors, sessions, notes, and memory files come from the selected backend. Forgetting a connection removes its local record and credentials. |

### Reminders

Open **Settings → Notifications** to manage system notifications and quiet mode. Desktop also has a separate switch for
companion reminder bubbles. Reminders appear directly in an open Remy conversation. On other Studio pages the companion
can show a bubble, and in the background Studio prefers system notifications when enabled.
Click a notification or bubble to find its message in Remy, then choose **Explain in detail** to ask about it.
System notifications require the Studio desktop process or browser page to stay running and connected to ReMe.
On Android and iOS, reminders are available inside Remy.

### Message times

Every user message, reply, and proactive reminder shows a time on Desktop, Web, and mobile, with date separators
between days. Companion bubbles and reminder details retain the original message or delivery timestamp. Hover or
click a time to see the full date, seconds, and timezone; click again to collapse it. Each device displays its local
time. Streaming messages retain their start time, and persisted provider timestamps take precedence after reload.
Reopening or presenting a reminder again does not change its time to the current time.

Historical timestamps are recovered from native sessions without rewriting their files. Legacy local timestamps
without an offset use the service host's timezone. Missing or invalid timestamps display **Date unknown**.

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
- `workbench/src/desktop/` owns the desktop and web workbench, and `workbench/src/mobile/` owns the Android and iOS interface. Feature state, forms, and document rendering sit in shared modules.
- `desktop/` owns the Electron app, IPC, desktop integration and Remy animation for Windows, macOS and Linux.
- `web/` owns the browser entry point and static packaging.
- `mobile/` owns the shared mobile entry point and native bridge. Build and run the native hosts using their
  [Android](mobile/android/README.md) and [iOS](mobile/ios/README.md) guides.

Run `npm run build:mobile --prefix reme_studio` for the Android web assets and add `-- --mode ios` for iOS.

With the platform tools from the guides above, build and serve downloads over the LAN from the repository root:

```bash
bash reme_studio/mobile/scripts/install-mobile.sh
bash reme_studio/mobile/scripts/install-mobile.sh android
bash reme_studio/mobile/scripts/install-mobile.sh ios
```

With no arguments, the script builds both platforms on macOS and Android elsewhere. `android ios` also selects both.
Open the printed download URL on the same network for the Android debug APK or iOS Simulator ZIP. Press `Ctrl+C` to stop serving.

Pass `--build-only` after a platform to print its artifact path and exit. To install directly, pass `--install` to use
the authorized ADB device or booted iPhone simulator, or pass its ADB serial or simulator UDID explicitly.
These clients connect to a separate ReMe service. For a physical iPhone, select a signing team and run the project on the device from Xcode.

## Release

Run `python scripts/bump_version.py X.Y.Z` to update the shared version. Publishing a GitHub Release distributes
the PyPI packages, the npm package, the desktop installers, and the Docker image from the same tag.

Studio displays `X.Y.Z (<short-commit>)` in Settings on Web, Desktop, Android and iOS. The suffix comes from the first
seven characters of the build's Git commit. For builds outside a Git checkout, pass the full commit as
`REME_STUDIO_REVISION` (a build argument for Docker). When no commit is available, Studio displays `X.Y.Z`.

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
