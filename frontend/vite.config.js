import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies /api/* straight through to the Flask backend (api_server.py),
// which is what App.jsx's fetch('/api/...') calls expect — no CORS dance needed
// in dev even though api_server.py also enables CORS for direct/prod use.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true
      }
    }
  }
});
