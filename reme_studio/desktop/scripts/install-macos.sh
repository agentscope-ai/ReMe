#!/bin/bash
set -euo pipefail

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

[[ $(uname -s) == Darwin ]] || fail 'This script requires macOS.'
mac_flags=(--config.mac.notarize=false --config.mac.timestamp=none)
case ${1:-} in
  --conda)
    [[ -n ${CONDA_PREFIX:-} && -x $CONDA_PREFIX/bin/python ]] || fail 'Activate the ReMe Conda environment first.'
    export REME_STUDIO_CONDA_PYTHON="$CONDA_PREFIX/bin/python"
    mac_flags+=("--config.mac.artifactName=ReMe-Studio-\${version}-\${arch}-mac-conda.\${ext}")
    shift
    ;;
esac
[[ $# -eq 0 ]] || fail 'Usage: install-macos.sh [--conda]'
for tool in node npm python uv; do
  command -v "$tool" >/dev/null || fail "Required command missing: $tool"
done
node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || major === 22 && minor >= 13 ? 0 : 1)' || fail 'Node.js 22.13 or newer is required.'

studio_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
signing_identity=${CSC_NAME:-$(bash "$studio_dir/desktop/scripts/setup-macos-signing.sh")}
[[ $signing_identity != - ]] || fail 'CSC_NAME must select a certificate, not ad-hoc signing.'
mac_flags+=("--config.mac.identity=$signing_identity" --config.forceCodeSigning=true)
dist_dir="$studio_dir/desktop/dist.noindex"
install_dir=/Applications
installed_app="$install_dir/ReMe Studio.app"
[[ -w $install_dir ]] || fail "Write access is required for $install_dir."

mkdir -p "$dist_dir"
build_dir=$(mktemp -d "$dist_dir/.macos.XXXXXX")
mount_dir="$build_dir/mount"
mounted=false
stage_dir=
swapped=false

# shellcheck disable=SC2329 # Called by the EXIT trap.
cleanup() {
  local status=$?
  if [[ -n $stage_dir ]]; then
    if [[ $status -ne 0 ]]; then
      if $swapped && ! mv "$installed_app" "$staged_app"; then
        printf 'Could not move the failed installation at %s\n' "$installed_app" >&2
      fi
      if [[ -e $stage_dir/previous.app ]]; then
        if [[ -e $installed_app ]] || ! mv "$stage_dir/previous.app" "$installed_app"; then
          printf 'Previous app saved at %s\n' "$stage_dir/previous.app" >&2
          stage_dir=
        fi
      fi
    fi
    if [[ -n $stage_dir ]]; then rm -rf -- "$stage_dir"; fi
  fi
  if $mounted; then hdiutil detach "$mount_dir" >/dev/null || return; fi
  rm -rf -- "$build_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$studio_dir"
npm ci --no-audit --no-fund --prefer-offline
npm exec --workspace desktop -- install-electron
electron_dist=$(cd desktop && node -p 'require("node:path").join(require.resolve("electron/package.json"), "..", "dist")')
CSC_IDENTITY_AUTO_DISCOVERY=false npm run dist --workspace desktop -- --mac dmg \
  "${mac_flags[@]}" \
  "--config.electronDist=$electron_dist" "--config.directories.output=$build_dir"

images=("$build_dir"/*.dmg)
[[ ${#images[@]} -eq 1 && -f ${images[0]} ]] || fail 'Expected a single macOS DMG.'
dmg="$dist_dir/${images[0]##*/}"
mv -f "${images[0]}" "$dmg"
printf 'Built %s\n' "$dmg"

mkdir "$mount_dir"
hdiutil attach -readonly -nobrowse -mountpoint "$mount_dir" "$dmg" >/dev/null
mounted=true
stage_dir=$(mktemp -d "$install_dir/.reme-studio-install.XXXXXX")
staged_app="$stage_dir/ReMe Studio.app"
ditto "$mount_dir/ReMe Studio.app" "$staged_app"
codesign --verify --deep --strict "$staged_app"

app_pids() {
  pgrep -f "^$install_dir/ReMe Studio[.]app/Contents/MacOS/ReMe Studio( |$)"
}

wait_until_stopped() {
  local seconds=$1 attempt
  for ((attempt = 0; attempt < seconds; attempt++)); do
    app_pids >/dev/null || return 0
    sleep 1
  done
  ! app_pids >/dev/null
}

if pids=$(app_pids); then
  printf 'Quitting ReMe Studio…\n'
  while IFS= read -r pid; do
    osascript -l JavaScript -e "ObjC.import('AppKit'); \
      $.NSRunningApplication.runningApplicationWithProcessIdentifier($pid).terminate;" >/dev/null 2>&1 || true
  done <<< "$pids"
  if ! wait_until_stopped 12 && pids=$(app_pids); then
    while IFS= read -r pid; do kill -KILL "$pid" 2>/dev/null || true; done <<< "$pids"
    wait_until_stopped 5 || fail 'Could not stop the running ReMe Studio app.'
  fi
fi

if [[ -e $installed_app ]]; then mv "$installed_app" "$stage_dir/previous.app"; fi
mv "$staged_app" "$installed_app"
swapped=true
open "$installed_app"
for ((attempt = 0; attempt < 15; attempt++)); do
  if app_pids >/dev/null; then
    printf 'Installed and launched %s\n' "$installed_app"
    exit 0
  fi
  sleep 1
done
fail 'ReMe Studio did not start.'
