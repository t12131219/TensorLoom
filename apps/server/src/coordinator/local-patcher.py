"""Plan edits against UTF-8 source without importing the target model."""
import ast
from collections import defaultdict
import hashlib
import json
import keyword as python_keyword
import re
import sys
from urllib.parse import unquote

POSITIONAL = {
    'Conv1d': 'in_channels out_channels kernel_size stride padding dilation groups bias padding_mode',
    'Conv2d': 'in_channels out_channels kernel_size stride padding dilation groups bias padding_mode',
    'Conv3d': 'in_channels out_channels kernel_size stride padding dilation groups bias padding_mode',
    'Linear': 'in_features out_features bias',
    'ReLU': 'inplace',
}


class PatchError(Exception):
    def __init__(self, message, code='UNSUPPORTED_LOCAL_EDIT'):
        super().__init__(message)
        self.code = code


def position(node):
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


def literal(value):
    if not isinstance(value, (bool, int, float, str)) and value is not None:
        raise PatchError('Local constructor edits require scalar literals')
    return repr(value)


def attribute(node, name):
    return (isinstance(node, ast.Attribute) and node.attr == name and
            isinstance(node.value, ast.Name) and node.value.id == 'self')


class Source:
    def __init__(self, text):
        self.text = text.encode('utf-8')
        self.newline = b'\r\n' if b'\r\n' in self.text else b'\n'
        self.offsets = [0, *(match.end() for match in re.finditer(rb'\r\n|\n|\r', self.text))]
        self.nodes = list(ast.walk(ast.parse(text)))
        self.edits = []

    def start(self, node):
        return self.offsets[node.lineno - 1] + node.col_offset

    def end(self, node):
        return self.offsets[node.end_lineno - 1] + node.end_col_offset

    def segment(self, node):
        return self.text[self.start(node):self.end(node)].decode('utf-8')

    def replace(self, node, value):
        self.edits.append((self.start(node), self.end(node), value.encode('utf-8')))

    def render(self):
        text = self.text
        end_limit = len(text)
        for start, end, replacement in sorted(self.edits, reverse=True):
            if end > end_limit:
                raise PatchError('Staged edits overlap')
            text = text[:start] + replacement + text[end:]
            end_limit = start
        result = text.decode('utf-8')
        ast.parse(result)
        return result


def constructor(source, target, evidence):
    parts = target['definitionId'].split('/')
    name = unquote(parts[-1])
    if len(parts) < 3 or not name.isidentifier():
        raise PatchError('Expected a named self attribute for the module constructor')
    matching = [node for node in source.nodes if isinstance(node, ast.ClassDef) and
                (node is evidence or node.lineno < evidence.lineno <= node.end_lineno)]
    owner = max(matching, key=lambda node: node.lineno, default=None)
    init = next((node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == '__init__'), None) if owner else None
    assignments = [node for node in ast.walk(init) if isinstance(node, (ast.Assign, ast.AnnAssign)) and
                   isinstance(node.value, ast.Call) and any(attribute(lhs, name) for lhs in
                       (node.targets if isinstance(node, ast.Assign) else [node.target]))] if init else []
    if len(assignments) != 1:
        raise PatchError(f'Cannot locate a unique constructor assignment for self.{name}')
    assignment = assignments[0]
    return assignment, name, owner


def update(source, call, kind, params):
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        raise PatchError('Constructor argument unpacking requires an external edit')
    positional = POSITIONAL.get(kind, '').split()
    added = []
    for key, value in params.items():
        keyword = next((kw.value for kw in call.keywords if kw.arg == key), None)
        if keyword is not None:
            source.replace(keyword, literal(value))
        elif key in positional and positional.index(key) < len(call.args):
            source.replace(call.args[positional.index(key)], literal(value))
        elif key.isdecimal() and int(key) < len(call.args):
            source.replace(call.args[int(key)], literal(value))
        elif key.isidentifier() and not python_keyword.iskeyword(key) and (not call.args or positional):
            added.append(f'{key}={literal(value)}')
        else:
            raise PatchError(f'Cannot bind constructor parameter {key}')
    if added:
        start = source.start(call) if not (call.args or call.keywords) else source.end((call.keywords or call.args)[-1])
        if not (call.args or call.keywords):
            start = source.end(call) - 1
        inserted = (', ' if call.args or call.keywords else '') + ', '.join(added)
        source.edits.append((start, start, inserted.encode('utf-8')))


def anchored_node(files, sources, target, node_id):
    anchor = target['source_anchor']
    path = anchor['file']
    try:
        if path not in sources:
            sources[path] = Source(files[path])
        source = sources[path]
        expected = (anchor.get('start_line', anchor['line']), anchor['column'], anchor['end_line'], anchor.get('end_column'))
        node = next((node for node in source.nodes if hasattr(node, 'lineno') and position(node) == expected and
                     hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest() == target['ast_hash']), None)
    except (SyntaxError, KeyError):
        node = None
    if node is None:
        raise PatchError(f'AST hash changed for {node_id}', 'STALE_AST_HASH')
    return source, node


def bypass(source, call, calls):
    arg = call.args[0]
    start = source.start(arg)
    text = source.segment(arg).encode('utf-8')
    nested = [node for node in calls if node is not call and start <= source.start(node) and source.end(node) <= source.end(arg)]
    for node in sorted(outermost(source, nested), key=source.start, reverse=True):
        left = source.start(node) - start
        right = source.end(node) - start
        text = text[:left] + bypass(source, node, nested).encode('utf-8') + text[right:]
    return '(' + text.decode('utf-8') + ')'


def outermost(source, calls):
    return [call for call in calls if not any(other is not call and source.start(other) <= source.start(call)
            and source.end(call) <= source.end(other) for other in calls)]


def plan(request):
    files, base_files = request['files'], request['baseFiles']
    sources, base_sources, nodes = {}, {}, {}
    for node_id, target in request['targets'].items():
        anchor = target
        if anchor['source_anchor']['file'] in base_files:
            anchored_node(files, sources, anchor, node_id)
        local_call = target.get('localCall')
        if local_call and local_call['source_anchor']['file'] in base_files:
            anchor = local_call
        path = anchor['source_anchor']['file']
        if path not in base_files:
            continue
        source, node = anchored_node(files, sources, anchor, node_id)
        nodes[node_id] = (source, target, node, anchor)

    parameter_edits = defaultdict(dict)
    hooks = defaultdict(list)
    for op in request['operations']:
        kind = op['op']
        node_id = op.get('node_id')
        if kind in ('connect', 'add_edge'):
            edge = op['edge']
            endpoint = edge['target']['node_id']
            if endpoint not in nodes:
                raise PatchError('A local forward call is required for the edge hook')
            source, _, node, _ = nodes[endpoint]
            choices = [item for item in source.nodes if isinstance(item, ast.FunctionDef) and item.name == 'forward' and
                       item.lineno < node.lineno <= item.end_lineno]
            forward = max(choices, key=lambda item: item.lineno, default=None)
            statement = next((item for item in forward.body if item.lineno <= node.lineno <= item.end_lineno), None) if forward else None
            if statement is None:
                raise PatchError('Cannot place the edge hook in forward')
            start = source.offsets[statement.lineno - 1]
            indent = source.text[start:source.start(statement)]
            if indent.strip():
                raise PatchError('Cannot place the edge hook on an inline statement')
            label = json.dumps([edge['source'], edge['target']], ensure_ascii=True)
            hooks[source, start].append(indent + f'# TensorLoom edge hook: {label}'.encode() + source.newline)
            continue
        if kind in ('add_node', 'disconnect') or node_id not in nodes:
            raise PatchError(f'Operation {kind} requires an external edit or a local source anchor')
        source, target, node, anchor = nodes[node_id]
        try:
            assignment, name, owner = constructor(source, target, node)
        except PatchError:
            if files[anchor['source_anchor']['file']] != base_files[anchor['source_anchor']['file']]:
                raise PatchError(f'Constructor changed for {node_id}', 'STALE_AST_HASH')
            raise
        if files[anchor['source_anchor']['file']] != base_files[anchor['source_anchor']['file']]:
            base_source, base_node = anchored_node(base_files, base_sources, anchor, node_id)
            base_assignment, _, _ = constructor(base_source, target, base_node)
            if ast.dump(assignment) != ast.dump(base_assignment):
                raise PatchError(f'Constructor changed for {node_id}', 'STALE_AST_HASH')
        if kind in ('set_init_kwarg', 'update_params'):
            params = op['params'] if 'params' in op else {op['key']: op['value']}
            parameter_edits[source, assignment.value, target['kind']].update(params)
        elif kind == 'replace_module':
            name = op['target'].removeprefix('torch.').replace(':', '.')
            if re.fullmatch(r'nn\.[A-Z][A-Za-z0-9_]*', name) is None and re.fullmatch(r'[A-Z][A-Za-z0-9_]*', name) is None:
                raise PatchError('Replacement must name a local class or an nn class in scope')
            if any(not key.isidentifier() for key in op['init_kwargs']):
                raise PatchError('Expected valid replacement constructor keyword names')
            args = ', '.join(f'{key}={literal(value)}' for key, value in op['init_kwargs'].items())
            source.replace(assignment.value, f'{name}({args})')
        elif kind == 'remove_node':
            calls = [item for item in ast.walk(owner) if isinstance(item, ast.Call) and attribute(item.func, name)]
            if any(len(call.args) != 1 or call.keywords or isinstance(call.args[0], ast.Starred) for call in calls):
                raise PatchError('Local removal requires unary calls that can be bypassed')
            source.replace(assignment, 'pass')
            for call in outermost(source, calls):
                source.replace(call, bypass(source, call, calls))

    for (source, call, kind), params in parameter_edits.items():
        update(source, call, kind, params)
    for (source, start), lines in hooks.items():
        source.edits.append((start, start, b''.join(lines)))
    return {path: source.render() for path, source in sources.items() if source.edits}


if __name__ == '__main__':
    try:
        print(json.dumps({'files': plan(json.load(sys.stdin))}))
    except (PatchError, SyntaxError, ValueError) as error:
        print(json.dumps({'error': str(error), 'code': getattr(error, 'code', 'UNSUPPORTED_LOCAL_EDIT')}))
