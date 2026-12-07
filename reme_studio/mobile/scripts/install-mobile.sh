#!/bin/bash
set -euo pipefail

usage() {
  printf '%s\n' \
    'Usage: install-mobile.sh [android | ios | android ios]' \
    '       install-mobile.sh android [--build-only | --install | adb-serial]' \
    '       install-mobile.sh ios [--build-only | --install | simulator-udid]' \
    'Builds are served over the LAN until Ctrl+C by default.' \
    'With no arguments, build both on macOS and Android elsewhere.'
}

fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

release_build_lock() {
  if [[ -n $build_lock ]]; then
    rm -f -- "$build_lock/pid"
    rmdir -- "$build_lock"
    build_lock=
  fi
}

cleanup() {
  release_build_lock
  if [[ -n $server_pid ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
  fi
  if [[ -n $download_dir ]]; then
    rm -rf -- "$download_dir"
  fi
}

host_os=$(uname -s)
platform=${1:-android}
target=${2:-}
if [[ $# -eq 0 && $host_os == Darwin ]]; then
  target=ios
fi
build_android=false
build_ios=false
case $platform in
  -h|--help) usage; exit 0 ;;
  android) build_android=true ;;
  ios) build_ios=true ;;
  *) usage >&2; exit 1 ;;
esac
if [[ $# -gt 2 ]]; then
  usage >&2
  exit 1
fi

if [[ $platform:$target == android:ios || $platform:$target == ios:android ]]; then
  build_android=true
  build_ios=true
  target=
fi
serve_downloads=false
install=false
case $target in
  '') serve_downloads=true ;;
  --build-only) ;;
  --install) install=true; target= ;;
  -*) usage >&2; exit 1 ;;
  *) install=true ;;
esac

for tool in node npm; do
  command -v "$tool" >/dev/null || fail "Required command missing: $tool"
done
node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || major === 22 && minor >= 13 ? 0 : 1)' || fail 'Node.js 22.13 or newer is required.'

mobile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
studio_dir=$(dirname -- "$mobile_dir")
if $build_android; then
  tools_dir="${XDG_DATA_HOME:-$HOME/.local/share}/reme-android-tools"
  if [[ -z ${JAVA_HOME:-} && -x $tools_dir/jdk/bin/java ]]; then
    export JAVA_HOME="$tools_dir/jdk"
  fi
  sdk_dir=${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}
  if [[ -z $sdk_dir ]]; then
    for candidate in "$HOME/Library/Android/sdk" "$HOME/Android/Sdk" "$tools_dir/sdk"; do
      if [[ -d $candidate/platforms ]]; then
        sdk_dir=$candidate
        export ANDROID_HOME="$sdk_dir"
        break
      fi
    done
  fi

  install_android=false
  if $install; then
    adb=(adb)
    if [[ -n $sdk_dir && -x $sdk_dir/platform-tools/adb ]]; then
      adb=("$sdk_dir/platform-tools/adb")
    fi
    if [[ -n $target ]]; then adb+=(-s "$target"); fi
    if command -v "${adb[0]}" >/dev/null && [[ $("${adb[@]}" get-state 2>/dev/null) == device ]]; then
      install_android=true
    elif [[ -n ${target:-${ANDROID_SERIAL:-}} ]]; then
      fail 'Cannot connect to the selected Android device. Check ADB platform-tools and device authorization.'
    else
      printf '%s\n' 'No single authorized Android device selected. Building the APK only.'
    fi
  fi
fi

if $build_ios; then
  [[ $host_os == Darwin ]] || fail 'Building for iOS requires macOS.'
  xcodebuild -version >/dev/null || fail 'Select a full Xcode installation before building for iOS.'
  destination='generic/platform=iOS Simulator'
  if $install; then
    if [[ -z $target ]]; then
      target=$(xcrun simctl list devices available --json | node -e '
        const devices = Object.values(JSON.parse(require("node:fs").readFileSync(0, "utf8")).devices).flat();
        const booted = devices.filter(device => device.state === "Booted" &&
          device.deviceTypeIdentifier?.startsWith("com.apple.CoreSimulator.SimDeviceType.iPhone"));
        if (booted.length === 1) process.stdout.write(booted[0].udid);
      ')
      [[ -n $target ]] || fail 'Start one iPhone simulator, pass its UDID from xcrun simctl list devices available, or use --build-only.'
    fi
    destination="platform=iOS Simulator,id=$target"
  fi
fi

build_lock=
download_dir=
server_pid=
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

lock_dir="$studio_dir/.mobile-build.lock"
waiting=false
while :; do
  if node -e '
    try {
      require("node:fs").mkdirSync(process.argv[1]);
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      process.exitCode = 17;
    }
  ' "$lock_dir"; then
    break
  elif [[ $? -ne 17 || -L $lock_dir ]]; then
    fail "Could not create the mobile build lock at $lock_dir."
  fi
  owner=$(cat "$lock_dir/pid" 2>/dev/null || true)
  if [[ $owner =~ ^[1-9][0-9]*$ ]] && ! kill -0 "$owner" 2>/dev/null &&
    [[ $(cat "$lock_dir/pid" 2>/dev/null || true) == "$owner" ]]; then
    fail "Previous mobile build (PID $owner) exited without releasing $lock_dir. Remove that lock directory and retry."
  fi
  if ! $waiting; then
    printf '%s\n' 'Another mobile build is running in this checkout. Waiting for it to finish.'
    waiting=true
  fi
  sleep 1
done
build_lock=$lock_dir
printf '%s\n' "$$" > "$build_lock/pid"

cd "$studio_dir"
npm ci --no-audit --no-fund --prefer-offline

if $build_android; then
  cd "$mobile_dir/android"
  ./gradlew :app:assembleDebug --console=plain
  apk="$PWD/app/build/outputs/apk/debug/app-debug.apk"
  [[ -f $apk ]] || fail "APK missing at $apk"
  printf 'Built %s\n' "$apk"
  if $install_android; then
    "${adb[@]}" install -r "$apk"
    "${adb[@]}" shell am start -W -n io.agentscope.reme.studio/.MainActivity
  fi
fi

if $build_ios; then
  ios_dir="$mobile_dir/ios"
  derived_data="$ios_dir/DerivedData"
  xcodebuild -quiet -project "$ios_dir/ReMeStudio.xcodeproj" -scheme ReMeStudio -configuration Debug \
    -destination "$destination" -derivedDataPath "$derived_data" \
    CODE_SIGNING_ALLOWED=NO "NODE_BINARY=$(command -v node)" build
  app="$derived_data/Build/Products/Debug-iphonesimulator/ReMeStudio.app"
  [[ -d $app ]] || fail "Simulator app missing at $app"
  printf 'Built %s\n' "$app"
  if $install; then
    bundle_id=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Info.plist")
    xcrun simctl bootstatus "$target" -b
    xcrun simctl install "$target" "$app"
    xcrun simctl launch --terminate-running-process "$target" "$bundle_id"
  fi
fi

if $serve_downloads; then
  download_dir=$(mktemp -d "${TMPDIR:-/tmp}/reme-mobile-downloads.XXXXXXXX")
  if $build_android; then
    cp "$apk" "$download_dir/ReMe-Studio-Android.apk"
  fi
  if $build_ios; then
    ditto -c -k --keepParent "$app" "$download_dir/ReMe-Studio-iOS-Simulator.zip"
  fi
  release_build_lock
  node "$mobile_dir/scripts/serve-mobile.mjs" "$download_dir" &
  server_pid=$!
  status=0
  wait "$server_pid" || status=$?
  server_pid=
  exit "$status"
fi
