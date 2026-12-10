import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  esbuild: {
    jsx: 'automatic',
  },
  resolve: {
    alias: {
      '@tensorloom/shape': resolve(__dirname, '../../packages/shape/src/index.ts'),
    },
  },
  server: { proxy: { '/api': { target: 'http://127.0.0.1:4780', ws: true } } },
  build: { outDir: 'dist/web' },
});
