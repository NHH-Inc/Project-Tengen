import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';
import { realpathSync } from 'node:fs';

// Ports are doc 0 defaults: web dev server 5173, ingest API 8080.
export default defineConfig({
  plugins: [react()],

  // /fixtures/ is served as the static root so the fixture client can fetch the golden set
  // -- and, importantly, so segment.mp4 is served by Vite's static handler, which answers
  // HTTP range requests. The <video> element cannot seek without them.
  // VITE_BASE: where the build is served from; /Project-Tengen/app/ on GitHub Pages.
  base: process.env.VITE_BASE ?? '/',
  // An http-mode build talks to a server and never reads the fixtures, so it does not ship them.
  publicDir: process.env.VITE_API_MODE === 'http' ? false : resolve(__dirname, '..', 'fixtures'),

  server: {
    port: 5173,
    strictPort: true,
    // Only used when VITE_API_MODE=http. Component 3 talks to component 2 and nothing else.
    proxy: {
      '/api': {
        target: 'http://localhost:8080',
        changeOrigin: true,
      },
    },
    fs: {
      // The season config and fixtures live above web/ in the monorepo.
      // Every spelling of the repo root: when it sits behind a junction/symlink, the config's
      // __dirname and the process cwd can name the same folder by different paths.
      allow: [...new Set([resolve(__dirname, '..'), realpathSync(resolve(__dirname, '..')),
                          resolve(process.cwd(), '..'), resolve(process.cwd())])],
    },
  },

  build: {
    outDir: 'dist',
    sourcemap: true,
  },
});
