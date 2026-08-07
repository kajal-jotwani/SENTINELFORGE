import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Built into `static/`, which FastAPI serves. One origin in production, so no CORS at all
// there and nothing to keep alive besides the one service.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../../static", emptyOutDir: true },
  server: {
    port: 5173,
    // Development only. In production the SPA and the API are the same origin.
    proxy: { "/api": "http://localhost:8000" },
  },
});
