import { defineConfig } from "vitest/config";
import preact from "@preact/preset-vite";

const backend = "http://127.0.0.1:7860";

export default defineConfig({
  plugins: [preact()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    assetsDir: "assets",
    target: "es2020",
    cssCodeSplit: false,
    reportCompressedSize: true,
  },
  server: {
    proxy: {
      "/api": { target: backend, changeOrigin: true },
      "/outputs": { target: backend, changeOrigin: true },
      "/ws": { target: backend, ws: true },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
