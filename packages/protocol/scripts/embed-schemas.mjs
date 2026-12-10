import { readdir, readFile, writeFile } from 'node:fs/promises';

const dir = new URL('../schemas/', import.meta.url);
const files = (await readdir(dir)).filter((file) => file.endsWith('.schema.json')).sort();
const entries = await Promise.all(files.map(async (file) => [
  file.replace('.schema.json', ''),
  JSON.parse(await readFile(new URL(file, dir), 'utf8')),
]));
await writeFile(new URL('../src/schemas.generated.ts', import.meta.url),
  `// Generated from schemas/*.schema.json by npm run build.\nexport const schemas = ${JSON.stringify(Object.fromEntries(entries), null, 2)} as const;\n`);
