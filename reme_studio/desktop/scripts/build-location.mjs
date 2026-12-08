import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const output = path.join(root, "location.noindex");
const source = path.join(root, "location");
mkdirSync(output, { recursive: true });
const run = (command, args, options = {}) =>
  execFileSync(command, args, { stdio: "inherit", ...options });

if (process.platform === "darwin") {
  const bundle = path.join(output, "ReMe Location.app");
  const contents = path.join(bundle, "Contents");
  const executable = path.join(contents, "MacOS", "ReMeLocation");
  const input = path.join(source, "macos");
  mkdirSync(path.dirname(executable), { recursive: true });
  copyFileSync(
    path.join(input, "Info.plist"),
    path.join(contents, "Info.plist"),
  );
  const architectures = ["arm64", "x86_64"];
  for (const arch of architectures)
    run("xcrun", [
      "swiftc",
      "-O",
      "-target",
      arch + "-apple-macos11.0",
      path.join(input, "ReMeLocation.swift"),
      "-o",
      executable + "." + arch,
    ]);
  run("xcrun", [
    "lipo",
    "-create",
    ...architectures.map((arch) => executable + "." + arch),
    "-output",
    executable,
  ]);
  for (const arch of architectures) rmSync(executable + "." + arch);
  run("codesign", [
    "--force",
    "--sign",
    "-",
    "--options",
    "runtime",
    "--entitlements",
    path.join(root, "scripts", "entitlements.mac.plist"),
    bundle,
  ]);
} else if (process.platform === "win32") {
  const vswhere = path.join(
    process.env["ProgramFiles(x86)"] ?? "",
    "Microsoft Visual Studio",
    "Installer",
    "vswhere.exe",
  );
  const installation = existsSync(vswhere)
    ? execFileSync(
        vswhere,
        [
          "-latest",
          "-products",
          "*",
          "-requires",
          "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
          "-property",
          "installationPath",
        ],
        { encoding: "utf8" },
      ).trim()
    : "";
  const setup =
    installation && path.join(installation, "Common7", "Tools", "VsDevCmd.bat");
  const batch = path.join(output, "build-location.cmd");
  const arch = process.arch === "arm64" ? "arm64" : "x64";
  writeFileSync(
    batch,
    [
      "@echo off",
      ...(setup && existsSync(setup)
        ? [
            'call "%REME_LOCATION_VS_SETUP%" -arch=' + arch,
            "if errorlevel 1 exit /b 1",
          ]
        : []),
      'cl.exe /nologo /EHsc /std:c++20 /MT /O2 "%REME_LOCATION_CPP%" /Fe:ReMeLocation.exe /link /SUBSYSTEM:WINDOWS runtimeobject.lib user32.lib ole32.lib',
      "",
    ].join("\r\n"),
  );
  try {
    run(process.env.ComSpec ?? "cmd.exe", ["/d", "/c", "call", batch], {
      cwd: output,
      env: {
        ...process.env,
        REME_LOCATION_VS_SETUP: setup,
        REME_LOCATION_CPP: path.join(source, "windows", "ReMeLocation.cpp"),
      },
    });
  } finally {
    rmSync(batch, { force: true });
    rmSync(path.join(output, "ReMeLocation.obj"), { force: true });
  }
}
