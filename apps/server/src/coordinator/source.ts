import { createHash, randomUUID } from 'node:crypto';
import { lstat, mkdir, readFile, readdir, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { structuredPatch } from 'diff';
import { CoordinatorError } from './error.js';

export type SourceFiles = Record<string, string>;
export type FileChanges = Record<string, string | null>;
export interface SourceDiff {
  path: string;
  hunks: { oldStart: number; newStart: number; lines: {
    kind: 'context' | 'add' | 'remove'; oldLine: number | null; newLine: number | null; text: string;
  }[] }[];
}

async function sourcePaths(root: string, manifest: string) {
  const paths = new Set([relative(root, manifest)]);
  async function visit(directory: string) {
    for (const item of await readdir(directory, { withFileTypes: true })) {
      const path = join(directory, item.name);
      if (item.isDirectory() && !item.name.startsWith('.') && !['__pycache__', 'node_modules', 'venv'].includes(item.name)) {
        await visit(path);
      } else if (item.isFile() && item.name.endsWith('.py')) {
        paths.add(relative(root, path));
      }
    }
  }
  await visit(root);
  return [...paths].sort();
}

export async function readSources(root: string, manifest: string): Promise<SourceFiles> {
  const files: [string, string][] = [];
  for (const path of await sourcePaths(root, manifest)) {
    files.push([path, await readUtf8(join(root, path))]);
  }
  return Object.fromEntries(files);
}

export async function restoreSources(root: string, manifest: string, snapshot: SourceFiles) {
  const changes = new Map<string, string | null>();
  for (const path of await sourcePaths(root, manifest)) {
    if (!Object.hasOwn(snapshot, path)) changes.set(path, null);
  }
  for (const [path, content] of Object.entries(snapshot)) {
    const absolute = join(root, path);
    const parent = dirname(absolute);
    const live = await realpath(parent).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
    if (live === parent) {
      const metadata = await lstat(absolute).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== 'ENOENT') throw error;
      });
      if (metadata?.isFile() && (await readFile(absolute)).equals(Buffer.from(content))) continue;
    }
    changes.set(path, content);
  }
  await writeSources(root, Object.fromEntries(changes), true);
}

async function readUtf8(path: string) {
  return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await readFile(path));
}

export function sourceDigest(files: SourceFiles) {
  return createHash('sha256').update(JSON.stringify(Object.keys(files).sort().map((path) => [path, files[path]]))).digest('hex');
}

export function changedFiles(before: SourceFiles, after: SourceFiles): FileChanges {
  return Object.fromEntries([...new Set([...Object.keys(before), ...Object.keys(after)])].sort()
    .filter((path) => before[path] !== after[path]).map((path) => [path, after[path] ?? null]));
}

async function ensureDirectory(directory: string, root: string): Promise<string> {
  try { return await realpath(directory); }
  catch (error) {
    const parent = dirname(directory);
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT' || directory === root ||
        await ensureDirectory(parent, root) !== parent) throw error;
    await mkdir(directory);
    return await realpath(directory);
  }
}

export async function writeSources(root: string, changes: FileChanges, restoring = false) {
  for (const [path, content] of Object.entries(changes)) {
    const absolute = resolve(root, path);
    const rel = relative(root, absolute);
    const parent = dirname(absolute);
    if (!rel || rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel) ||
        (restoring && content !== null ? await ensureDirectory(parent, root) : await realpath(parent)) !== parent) {
      throw new CoordinatorError(422, 'INVALID_SOURCE_PATH', `Cannot edit ${path}`);
    }
    const metadata = await lstat(absolute).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== 'ENOENT') throw error;
    });
    if (metadata && !metadata.isFile() && !(restoring && metadata.isSymbolicLink())) {
      throw new CoordinatorError(422, 'INVALID_SOURCE_PATH', `Cannot edit ${path}`);
    }
    if (content === null) {
      await rm(absolute, { force: true });
      continue;
    }
    const temp = join(parent, `.tensorloom-${randomUUID()}.tmp`);
    try {
      await writeFile(temp, content, { flag: 'wx', mode: metadata?.mode });
      await rename(temp, absolute);
    } finally {
      await rm(temp, { force: true });
    }
  }
}

export function diffSources(before: SourceFiles, after: SourceFiles): SourceDiff[] {
  return Object.keys(changedFiles(before, after)).map((path) => ({
    path,
    hunks: structuredPatch(path, path, before[path] ?? '', after[path] ?? '', undefined, undefined, { context: 3 }).hunks.map((hunk) => {
      let oldLine = hunk.oldStart;
      let newLine = hunk.newStart;
      const lines = hunk.lines.filter((line) => !line.startsWith('\\')).map((line) => {
        const marker = line[0];
        return {
          kind: marker === '+' ? 'add' as const : marker === '-' ? 'remove' as const : 'context' as const,
          oldLine: marker === '+' ? null : oldLine++, newLine: marker === '-' ? null : newLine++,
          text: line.slice(1).replace(/\r$/, ''),
        };
      });
      return { oldStart: hunk.oldStart, newStart: hunk.newStart, lines };
    }),
  }));
}
