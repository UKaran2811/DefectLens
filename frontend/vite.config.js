import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
const key = process.env.API_KEY || loadEnv("development", "..", "").API_KEY;
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": { target: "http://127.0.0.1:8000", headers: key ? { "X-API-Key": key } : {} } } },
});
