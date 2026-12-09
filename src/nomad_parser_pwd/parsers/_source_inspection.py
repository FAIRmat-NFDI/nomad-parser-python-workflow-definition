"""Bounded, isolated source inspection. Uploaded Python is never imported."""

import ast
import base64
import json
import sys
from collections import defaultdict

MAX_AST_NODES = 100_000
MAX_DESCRIPTION_LENGTH = 8192


class ModuleBindings(ast.NodeVisitor):
    """Find module bindings, including conflicting conditional definitions."""

    def __init__(self):
        self.bindings = defaultdict(list)
        self.wildcard_import = False

    def visit_FunctionDef(self, node):
        self.bindings[node.name].append(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.bindings[node.name].append(None)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.bindings[node.id].append(None)

    def visit_Import(self, node):
        for alias in node.names:
            self.bindings[alias.asname or alias.name.split('.')[0]].append(None)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == '*':
                self.wildcard_import = True
            self.bindings[alias.asname or alias.name].append(None)


def inspect_source(source):
    tree = ast.parse(source)
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        return {}
    bindings = ModuleBindings()
    bindings.visit(tree)
    if bindings.wildcard_import:
        return {}
    functions = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if len(bindings.bindings[node.name]) != 1 or node.end_lineno is None:
            continue
        functions[node.name] = {
            'line_start': min([node.lineno, *[d.lineno for d in node.decorator_list]]),
            'line_end': node.end_lineno,
            'description': (ast.get_docstring(node) or '')[:MAX_DESCRIPTION_LENGTH],
        }
    return functions


def limit_resources():
    try:
        import resource
    except ImportError:
        return  # The parent also enforces a timeout and input-size limits.
    for limit, value in (
        (resource.RLIMIT_CPU, 2),
        (resource.RLIMIT_AS, 512 * 1024 * 1024),
        (resource.RLIMIT_CORE, 0),
    ):
        try:
            resource.setrlimit(limit, (value, value))
        except (OSError, ValueError):
            pass  # Some operating systems do not implement every resource limit.


def main():
    limit_resources()
    sources = json.load(sys.stdin)
    result = {}
    for name, encoded in sources.items():
        try:
            result[name] = inspect_source(base64.b64decode(encoded))
        except (SyntaxError, ValueError, UnicodeError, RecursionError, MemoryError):
            result[name] = {}
    json.dump(result, sys.stdout)


if __name__ == '__main__':
    main()
