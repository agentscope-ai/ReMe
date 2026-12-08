import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { studioVersion } from "../build-version.mts";

export default defineConfig({
  publicDir: "../workbench/public",
  plugins: [react()],
  define: { __STUDIO_VERSION__: JSON.stringify(studioVersion()) },
  build: {
    outDir: "dist-static",
    rollupOptions: { input: ["index.html", "space-preview.html"] },
    target: "es2023",
    // Keep light-dark() tied to Studio's color-scheme setting.
    cssTarget: ["chrome123", "edge123", "firefox120", "safari17.5"],
  },
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:2333",
        rewrite: (path) => path.slice(4),
        configure(proxy) {
          proxy.on("proxyReq", (outgoing, request) => {
            const host = request.headers.host;
            if (
              request.headers.origin === `http://${host}` ||
              request.headers.origin === `https://${host}`
            )
              outgoing.removeHeader("origin");
          });
        },
      },
    },
  },
});
