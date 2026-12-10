import { mkdir, realpath, rm, writeFile } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import type { Manifest } from '@tensorloom/protocol';
import type { ApplyCoordinator } from './apply-coordinator.js';
import { CoordinatorError } from './error.js';
import { scaffoldHelpers } from './scaffold-blocks.js';

export interface ScaffoldOptions {
  /** An alternate root, supplied by the server (for example, a test's temporary directory). */
  outputRoot?: string;
  /** Kind aliases mapped to trusted importable Python module:Class targets. */
  customBlocks?: Readonly<Record<string, string>>;
}

const identifier = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/;
const builtin = new Map([
  'Conv2d', 'ReLU', 'LeakyReLU', 'GELU', 'SiLU', 'Sigmoid', 'Tanh', 'Flatten', 'Linear', 'Identity', 'Dropout',
  'Embedding', 'LayerNorm', 'RMSNorm', 'BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d', 'GroupNorm', 'AdaptiveAvgPool2d',
].map(name => [name.toLowerCase(), name]));
const helperClasses = { attentiongqa: 'GroupedQueryAttention', swiglumlp: 'SwiGLUMLP', moerouter: 'SparseMoE', einopsreshape: 'Rearrange' } as const;
type Helper = keyof typeof helperClasses;
const dtypes = new Set(['float16', 'bfloat16', 'float32', 'float64', 'int8', 'uint8', 'int16', 'int32', 'int64', 'bool']);
const record = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value);
const invalid = (message: string) => new CoordinatorError(400, 'INVALID_SCAFFOLD', message);

function pythonLiteral(value: unknown, depth = 0): string {
  if (depth > 24) throw invalid('Block parameters are nested too deeply');
  if (value === null) return 'None';
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  if (typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  if (Array.isArray(value)) return `[${value.map(item => pythonLiteral(item, depth + 1)).join(', ')}]`;
  if (record(value)) return `{${Object.entries(value).map(([key, item]) => `${pythonLiteral(key)}: ${pythonLiteral(item, depth + 1)}`).join(', ')}}`;
  throw invalid('Block parameters must be JSON values');
}

function rearrangeArgs(params: Record<string, unknown>) {
  const { pattern, axis_sizes: axisSizes = {}, ...axes } = params;
  if (typeof pattern !== 'string' || pattern.length > 4096 || !record(axisSizes)) throw invalid('Expected a rearrange pattern and axis sizes');
  const sides = pattern.split('->');
  if (sides.length !== 2) throw invalid('Rearrange requires one ->');
  const [input, output] = sides.map(side => {
    const tokens = side.match(/\([^()]*\)|[^\s()]+|[^\s]/g) ?? [];
    return tokens.map(token => {
      const axes = (token.startsWith('(') && token.endsWith(')') ? token.slice(1, -1).trim() : token).split(/\s+/).filter(Boolean);
      if (!axes.every(axis => /^(?:[A-Za-z]\w*|1|\.\.\.)$/.test(axis))) throw invalid('Invalid rearrange axis');
      return token.startsWith('(') && axes.length === 1 && axes[0] === '...' ? ['...', '1'] : axes;
    });
  });
  const left = input.flat().filter(axis => axis !== '1');
  const right = output.flat().filter(axis => axis !== '1');
  if (new Set(left).size !== left.length || new Set(right).size !== right.length || left.length !== right.length ||
      right.some(axis => !left.includes(axis)) || input.some(group => group.includes('...') && group.length !== 1)) {
    throw invalid('Rearrange must preserve each named axis exactly once');
  }
  const sizes = { ...axes, ...axisSizes };
  if (Object.entries(sizes).some(([axis, size]) => axis === '...' || !left.includes(axis) || !Number.isSafeInteger(size) || (size as number) < 0)) {
    throw invalid('Invalid rearrange axis size');
  }
  return { input_axes: input, output_axes: output, axis_sizes: sizes };
}

function renderModel(blocks: unknown[], dtype: string, customBlocks: ScaffoldOptions['customBlocks']) {
  const ids = new Set<string>();
  const helpers = new Set<Helper>();
  const imports = new Set<string>();
  const assignments: string[] = [];
  const forward: string[] = [];
  for (const [index, block] of blocks.entries()) {
    if (!record(block) || typeof block.id !== 'string' || !identifier.test(block.id) || ids.has(block.id) ||
        typeof block.kind !== 'string' || !record(block.params)) throw invalid('Expected unique block identifiers, kinds and parameter objects');
    const { id, kind } = block;
    ids.add(id);
    let params = block.params;
    const key = kind.replaceAll('_', '').toLowerCase();
    const name = builtin.get(key);
    let constructor: string;
    if (name) {
      if ('device' in params || 'dtype' in params) throw invalid('Built-in modules inherit the model device and dtype');
      constructor = `nn.${name}`;
    } else if (Object.hasOwn(helperClasses, key)) {
      const helper = key as Helper;
      if (helper === 'moerouter') helpers.add('swiglumlp');
      helpers.add(helper);
      constructor = helperClasses[helper];
      if (helper === 'einopsreshape') params = rearrangeArgs(params);
    } else {
      const target = customBlocks && Object.hasOwn(customBlocks, kind) ? customBlocks[kind] : undefined;
      if (!target || !/^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$/.test(target)) throw invalid(`Unsupported block kind ${kind}`);
      const [module, className] = target.split(':');
      constructor = `CustomBlock${index + 1}`;
      imports.add(`from ${module} import ${className} as ${constructor}`);
    }
    const kwargs = Object.entries(params).map(([arg, value]) => {
      if (!identifier.test(arg)) throw invalid(`Invalid parameter name ${arg}`);
      // Python keywords are accepted as mapping keys and are validated by the constructor.
      return [arg, pythonLiteral(value)] as const;
    });
    const keywords = /^(?:False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)$/;
    const args = kwargs.some(([key]) => keywords.test(key))
      ? `**${pythonLiteral(params)}` : kwargs.map(([key, value]) => `${key}=${value}`).join(', ');
    assignments.push(`        self.block_${id} = ${constructor}(${args})`);
    forward.push(`        x = self.block_${id}(x)`);
  }
  if (/^(?:bfloat16|float16|float64)$/.test(dtype)) assignments.push(`        self.to(dtype=torch.${dtype})`);
  const header = [
    ...(helpers.has('einopsreshape') ? ['import math', ''] : []),
    ...(helpers.has('moerouter') || assignments.at(-1)?.includes('self.to(') ? ['import torch'] : []),
    'from torch import nn',
    ...([...helpers].some(helper => helper !== 'einopsreshape') ? ['from torch.nn import functional as F'] : []),
    ...imports,
  ].join('\n');
  const model = ['class Model(nn.Module):', '    def __init__(self):', '        super().__init__()', ...assignments,
    '', '    def forward(self, x):', ...forward, '        return x'].join('\n');
  return [header, ...[...helpers].map(helper => scaffoldHelpers[helper]), model, ''].join('\n\n\n').trimEnd() + '\n';
}

async function projectDirectory(workspaceRoot: string, name: string, outputDir: unknown, outputRoot?: string) {
  if (outputDir !== undefined && (typeof outputDir !== 'string' || !outputDir.trim() || outputDir.includes('\0'))) throw invalid('Expected an outputDir path');
  const workspace = await realpath(workspaceRoot);
  const root = outputRoot ? await realpath(outputRoot) : join(workspace, 'projects');
  const directory = outputDir === undefined ? join(root, name) : resolve(root, outputDir as string);
  const path = relative(root, directory);
  if (!path || path === '..' || path.startsWith(`..${sep}`) || isAbsolute(path) || !identifier.test(basename(directory))) {
    throw invalid('outputDir must be a project directory inside the configured scaffold root');
  }
  if (!outputRoot) await mkdir(root, { recursive: true });
  if (await realpath(root) !== root || await realpath(dirname(directory)).catch(() => undefined) !== dirname(directory)) {
    throw invalid('outputDir must have an existing parent inside the scaffold root with no symbolic links');
  }
  await mkdir(directory, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === 'EEXIST') throw new CoordinatorError(409, 'PROJECT_EXISTS', 'Scaffold output directory already exists');
    throw error;
  });
  return directory;
}

export async function scaffoldModel(coordinator: ApplyCoordinator, workspaceRoot: string, body: unknown, options: ScaffoldOptions = {}) {
  if (!record(body)) throw invalid('Expected a scaffold request object');
  const { name, outputDir, inputShape, inputDtype = 'float32', blocks } = body;
  if (typeof name !== 'string' || !identifier.test(name)) throw invalid('name must be a safe identifier');
  if (!Array.isArray(inputShape) || inputShape.length > 64 || !inputShape.every(dim => Number.isSafeInteger(dim) && dim >= 0)) {
    throw invalid('inputShape must contain non-negative safe integers');
  }
  if (typeof inputDtype !== 'string' || !dtypes.has(inputDtype)) throw invalid('Unsupported input dtype');
  if (!Array.isArray(blocks) || !blocks.length || blocks.length > 256) throw invalid('Expected between 1 and 256 blocks');
  const model = renderModel(blocks, inputDtype, options.customBlocks);
  const manifest: Manifest = { version: 1, env: { device: 'meta' }, views: [{ id: name, kind: 'module_graph', nodes: [
    { id: 'model', target: 'model.py:Model', dummy_inputs: [{ shape: inputShape, dtype: inputDtype }] },
  ], edges: [] }] };
  const directory = await projectDirectory(workspaceRoot, name, outputDir, options.outputRoot);
  const modelPath = join(directory, 'model.py');
  const manifestPath = join(directory, 'model_graph.yaml');
  try {
    await writeFile(modelPath, model, { flag: 'wx' });
    // JSON is valid YAML and avoids interpolating request values into YAML syntax.
    await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, { flag: 'wx' });
    const session = await coordinator.inspectModel(workspaceRoot, manifestPath, false, true);
    return { session: coordinator.sessionSnapshot(session), manifestPath, generatedFiles: [modelPath, manifestPath] };
  } catch (error) {
    await rm(directory, { recursive: true, force: true });
    throw error;
  }
}
