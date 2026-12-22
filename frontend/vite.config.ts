import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The Python server (python -m app.web) serves the built page from app/web/static.
// During development, `npm run dev` serves this source and forwards API calls to it.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../app/web/static", emptyOutDir: true, chunkSizeWarningLimit: 2500 },
  server: {
    proxy: { "/api": "http://127.0.0.1:8000", "/files": "http://127.0.0.1:8000" },
  },
});
