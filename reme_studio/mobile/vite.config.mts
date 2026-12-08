import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { studioVersion } from "../build-version.mts";

export default defineConfig(({ mode }) => ({
  base: "./",
  publicDir: false,
  plugins: [react()],
  define: { __STUDIO_VERSION__: JSON.stringify(studioVersion()) },
  build: {
    outDir: mode === "ios" ? "dist-ios" : "dist-android",
    target: mode === "ios" ? "safari18" : "es2023",
  },
}));
