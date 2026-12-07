import { defineConfig } from "vite";

export default defineConfig({
  // The FastAPI desktop app reserves /assets for native Linden avatar files.
  // Keep Vite's compiled JS/CSS in a separate URL namespace to avoid route shadowing.
  build: {
    assetsDir: "web-assets",
  },
  server: {
    host: "0.0.0.0",
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
