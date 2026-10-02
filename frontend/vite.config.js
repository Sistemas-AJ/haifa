import { defineConfig } from "vite";

// En desarrollo conserva el mismo contrato /api que usará Nginx en la VPS.
export default defineConfig({
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
});
