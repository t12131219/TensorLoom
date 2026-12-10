import { checkDivisible, combineStatuses, dimOp, dimsEqual, evalDim, parseDim, shapeProduct, type DimExpr, type ShapeInput, type ShapeStatus } from './expr.js';
import type { ShapeRuleResult } from './rules.js';

export interface AxisMappingEdge { axis: string; inputAxis: number; outputAxis: number }

function parseSide(side: string): string[][] {
  const tokens = side.match(/\.\.\.|[A-Za-z_]\w*|\d+|[^\s]/g) ?? [];
  const groups: string[][] = [];
  let group: string[] | undefined;
  for (const token of tokens) {
    if (token === '(' && !group) group = [];
    else if (token === ')' && group) {
      // Keep a parenthesized ellipsis as one output axis during expansion.
      groups.push(group.length === 1 && group[0] === '...' ? ['...', '1'] : group);
      group = undefined;
    } else if (token === '1' || token === '...' || /^[A-Za-z]\w*$/.test(token) && !token.endsWith('_')) {
      if (group) group.push(token);
      else groups.push([token]);
    } else throw new SyntaxError(`Invalid rearrange token ${token}`);
  }
  if (group) throw new SyntaxError('Unclosed rearrange group');
  return groups;
}

export function einopsRule(inputShape: ShapeInput, pattern: string, axisSizes: Readonly<Record<string, number>> = {}):
  ShapeRuleResult & { axisMapping?: AxisMappingEdge[] } {
  const mismatch = (message: string): ShapeRuleResult => ({ status: 'mismatch', message });
  if (pattern.length > 4096) return { status: 'unknown', message: 'Rearrange pattern exceeds the preview limit' };
  const sides = pattern.split('->');
  if (sides.length !== 2) return mismatch('Rearrange requires one ->');
  let input: string[][];
  let output: string[][];
  try {
    [input, output] = sides.map(parseSide);
  } catch (error) {
    return mismatch((error as Error).message);
  }
  const ellipsisIndex = input.findIndex(group => group.includes('...'));
  const ellipsisCount = (groups: string[][]) => groups.flat().filter(axis => axis === '...').length;
  if (ellipsisCount(input) > 1 || ellipsisCount(output) > 1 ||
      (ellipsisIndex >= 0 && input[ellipsisIndex].length !== 1)) return mismatch('Invalid rearrange ellipsis');
  if (ellipsisIndex >= 0) {
    const count = inputShape.length - input.length + 1;
    if (count < 0 || ellipsisCount(output) !== 1) return mismatch('Rearrange ellipsis contradicts the input rank or output axes');
    const names = Array.from({ length: count }, (_, i) => `@${i}`);
    input.splice(ellipsisIndex, 1, ...names.map(axis => [axis]));
    output = output.flatMap(group => group.length === 1 && group[0] === '...'
      ? names.map(axis => [axis]) : [group.flatMap(axis => axis === '...' ? names : [axis])]);
  }
  if (input.length !== inputShape.length) return mismatch('Rearrange pattern contradicts the input rank');
  const left = input.flat().filter(axis => axis !== '1');
  const right = output.flat().filter(axis => axis !== '1');
  const leftSet = new Set(left);
  if (right.includes('...') || leftSet.size !== left.length || new Set(right).size !== right.length ||
      left.length !== right.length || right.some(axis => !leftSet.has(axis))) return mismatch('Rearrange must preserve each named axis exactly once');
  const lengths = new Map<string, DimExpr>();
  for (const [axis, size] of Object.entries(axisSizes)) {
    if (!leftSet.has(axis) || !Number.isSafeInteger(size) || size < 0) return mismatch(`Invalid axis size for ${axis}`);
    lengths.set(axis, parseDim(size));
  }
  let status: ShapeStatus = 'compatible';
  const unresolved = new Map<string, DimExpr>();
  for (const [i, group] of input.entries()) {
    const axes = group.filter(axis => axis !== '1');
    const dim = parseDim(inputShape[i]);
    const missing = axes.filter(axis => !lengths.has(axis));
    const known = shapeProduct(axes.filter(axis => lengths.has(axis)).map(axis => lengths.get(axis)!));
    if (!missing.length) status = combineStatuses(status, dimsEqual(dim, known));
    else if (evalDim(known) === 0) {
      status = combineStatuses(status, dimsEqual(dim, known), 'unknown');
    } else {
      status = combineStatuses(status, checkDivisible(dim, known));
      if (missing.length === 1) lengths.set(missing[0], dimOp('floordiv', dim, known));
      else {
        status = combineStatuses(status, 'unknown');
        for (const axis of missing) unresolved.set(axis, dim);
      }
    }
    if (status === 'mismatch') return mismatch(`Rearrange axis product contradicts input dimension ${i}`);
  }
  const source = new Map(input.flatMap((group, i) => group.map(axis => [axis, i] as const)));
  const axisMapping = output.flatMap((group, outputAxis) => group.filter(axis => axis !== '1').map(axis => ({
    axis, inputAxis: source.get(axis)!, outputAxis,
  })));
  if (output.flat().some(axis => unresolved.has(axis) || axis !== '1' && !lengths.has(axis))) {
    return { status, axisMapping, message: 'Provide axis sizes to resolve the rearrange split' };
  }
  const outputShape = output.map(group => shapeProduct(group.filter(axis => axis !== '1').map(axis => lengths.get(axis)!)));
  // A bijection between named axes preserves the total product once each input group is satisfied.
  return { status, outputShape, axisMapping };
}
