import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const rawDir = join(root, 'dist', 'raw');
const outFile = join(root, 'dist', 'inspector.html');

let html = readFileSync(join(rawDir, 'index.html'), 'utf8');
html = html.replace(/<link[^>]+rel="stylesheet"[^>]+href="([^"]+)"[^>]*>/g, (_m, href) => {
  const css = readFileSync(join(rawDir, href.replace(/^\//, '')), 'utf8');
  return `<style>${css}</style>`;
});
html = html.replace(/<script[^>]+type="module"[^>]+src="([^"]+)"[^>]*><\/script>/g, (_m, src) => {
  const js = readFileSync(join(rawDir, src.replace(/^\//, '')), 'utf8');
  return `<script type="module">${js}</script>`;
});

mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, html, 'utf8');
console.log(`Built single-file MCP App bundle: ${outFile} (${html.length} bytes)`);
