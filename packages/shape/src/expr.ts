export type ShapeStatus = 'compatible' | 'mismatch' | 'unknown';
export type DimOperator = 'add' | 'sub' | 'mul' | 'floordiv' | 'ceil_div';
export type DimExpr = { kind: 'int'; value: number } | { kind: 'sym'; name: string }
  | { kind: DimOperator; left: DimExpr; right: DimExpr };
export type DimInput = DimExpr | number | string;
export type SymbolicShape = DimExpr[];
export type ShapeInput = readonly DimInput[];
type Bindings = Readonly<Record<string, number>>;

const calculate: Record<DimOperator, (a: number, b: number) => number> = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  floordiv: (a, b) => b > 0 ? Math.floor(a / b) : NaN,
  ceil_div: (a, b) => b > 0 ? Math.ceil(a / b) : NaN,
};

export function dimOp(kind: DimOperator, left: DimExpr, right: DimExpr): DimExpr {
  if (left.kind === 'int' && right.kind === 'int') {
    const value = calculate[kind](left.value, right.value);
    if (Number.isSafeInteger(value) && value >= 0) return { kind: 'int', value };
  }
  if (right.kind === 'int') {
    if (right.value === 1 && (kind === 'mul' || kind === 'floordiv' || kind === 'ceil_div')) return left;
    if (right.value === 0 && (kind === 'add' || kind === 'sub')) return left;
  }
  if (left.kind === 'int' && (kind === 'add' && left.value === 0 || kind === 'mul' && left.value === 1)) return right;
  return { kind, left, right };
}

export function parseDim(input: DimInput): DimExpr {
  if (typeof input === 'object') return input;
  if (typeof input === 'number') {
    if (!Number.isSafeInteger(input) || input < 0) throw new RangeError('Expected a non-negative safe integer');
    return { kind: 'int', value: input };
  }
  if (input.length > 2048) throw new SyntaxError('Dimension expression is too long');
  const tokens = input.match(/[A-Za-z_][A-Za-z_0-9]*|\d+|\/\/|[^\s]/g) ?? [];
  const operators = new Map<string, [DimOperator, number]>([
    ['+', ['add', 1]], ['-', ['sub', 1]], ['*', ['mul', 2]], ['//', ['floordiv', 2]],
  ]);
  let cursor = 0;
  function expect(expected: string) {
    if (tokens[cursor++] !== expected) throw new SyntaxError(`Expected ${expected}`);
  }
  function read(minPrecedence = 0): DimExpr {
    const token = tokens[cursor++];
    let left: DimExpr;
    if (token === '(') {
      left = read();
      expect(')');
    } else if ((token === 'ceil_div' || token === 'floordiv') && tokens[cursor] === '(') {
      expect('(');
      const first = read();
      expect(',');
      left = dimOp(token, first, read());
      expect(')');
    } else if (token && /^\d+$/.test(token)) left = parseDim(Number(token));
    else if (token && /^[A-Za-z_]/.test(token)) left = { kind: 'sym', name: token };
    else throw new SyntaxError('Expected a dimension');
    for (let op = operators.get(tokens[cursor]); op && op[1] >= minPrecedence; op = operators.get(tokens[cursor])) {
      cursor++;
      left = dimOp(op[0], left, read(op[1] + 1));
    }
    return left;
  }
  const result = read();
  if (cursor !== tokens.length) throw new SyntaxError('Unexpected dimension expression token');
  return result;
}

export function formatDim(dim: DimInput): string {
  const expr = parseDim(dim);
  switch (expr.kind) {
    case 'int': return String(expr.value);
    case 'sym': return expr.name;
    case 'ceil_div': return `ceil_div(${formatDim(expr.left)}, ${formatDim(expr.right)})`;
    default: {
      const operator = { add: '+', sub: '-', mul: '*', floordiv: '//' }[expr.kind];
      return `(${formatDim(expr.left)} ${operator} ${formatDim(expr.right)})`;
    }
  }
}

export function evalDim(dim: DimInput, bindings: Bindings = {}): number | undefined {
  const expr = parseDim(dim);
  if (expr.kind === 'int') return expr.value;
  if (expr.kind === 'sym') {
    const value = Object.hasOwn(bindings, expr.name) ? bindings[expr.name] : undefined;
    return value !== undefined && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
  }
  const left = evalDim(expr.left, bindings);
  const right = evalDim(expr.right, bindings);
  if (left === undefined || right === undefined) return undefined;
  const value = calculate[expr.kind](left, right);
  return Number.isSafeInteger(value) ? value : undefined;
}

export function combineStatuses(...statuses: ShapeStatus[]): ShapeStatus {
  if (statuses.includes('mismatch')) return 'mismatch';
  return statuses.includes('unknown') ? 'unknown' : 'compatible';
}

export function dimsEqual(a: DimInput, b: DimInput, bindings?: Bindings): ShapeStatus {
  const left = evalDim(a, bindings);
  const right = evalDim(b, bindings);
  if (left !== undefined && right !== undefined) return left === right ? 'compatible' : 'mismatch';
  return formatDim(a) === formatDim(b) ? 'compatible' : 'unknown';
}

export function checkDivisible(dividend: DimInput, divisor: DimInput, bindings?: Bindings): ShapeStatus {
  const left = evalDim(dividend, bindings);
  const right = evalDim(divisor, bindings);
  if (right !== undefined && right <= 0) return 'mismatch';
  if (right === 1) return 'compatible';
  if (right === undefined) return 'unknown';
  if (left !== undefined) return left % right === 0 ? 'compatible' : 'mismatch';
  const expr = parseDim(dividend);
  if (expr.kind === 'mul' && (checkDivisible(expr.left, right, bindings) === 'compatible' ||
      checkDivisible(expr.right, right, bindings) === 'compatible')) return 'compatible';
  return 'unknown';
}

export function shapeProduct(shape: ShapeInput): DimExpr {
  const dims = shape.map(parseDim);
  if (dims.some(dim => evalDim(dim) === 0)) return parseDim(0);
  return dims.reduce((a, b) => dimOp('mul', a, b), parseDim(1));
}

export function broadcastShapes(left: ShapeInput, right: ShapeInput): { status: ShapeStatus; outputShape?: SymbolicShape } {
  const a = left.map(parseDim);
  const b = right.map(parseDim);
  const outputShape: SymbolicShape = [];
  let status: ShapeStatus = 'compatible';
  for (let offset = 1; offset <= Math.max(a.length, b.length); offset++) {
    const x = a.at(-offset) ?? parseDim(1);
    const y = b.at(-offset) ?? parseDim(1);
    if (evalDim(x) === 1) outputShape.unshift(y);
    else if (evalDim(y) === 1) outputShape.unshift(x);
    else {
      const equal = dimsEqual(x, y);
      if (equal === 'mismatch') return { status: equal };
      status = combineStatuses(status, equal);
      outputShape.unshift(x);
    }
  }
  return status === 'compatible' ? { status, outputShape } : { status };
}
