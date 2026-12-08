import { defineConfig } from "electron-vite";
import react from "@vitejs/plugin-react";
import { studioVersion } from "../build-version.mts";

export default defineConfig({
  main: {
    define: { __STUDIO_VERSION__: JSON.stringify(studioVersion()) },
    build: { rollupOptions: { external: ["electron-liquid-glass"] } },
  },
  preload: {
    build: {
      rollupOptions: {
        output: { format: "cjs", entryFileNames: "index.cjs" },
      },
    },
  },
  renderer: { plugins: [react()] },
});
