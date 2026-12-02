"""Load CPU test targets without importing their Isaac Gym packages."""

import ast
import copy
import importlib.util


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_class(path, original, name, methods, base=object, namespace=None):
    """Compile unmodified method ASTs, retaining super()'s real class closure."""
    parsed = ast.parse(path.read_text())
    source = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == original)
    body = [copy.deepcopy(n) for n in source.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    if {n.name for n in body} != set(methods):
        raise AssertionError('Missing methods in {}'.format(path))
    cls = ast.ClassDef(name=name, bases=[ast.Name(id='Parent', ctx=ast.Load())],
                       keywords=[], body=body, decorator_list=[])
    tree = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    context = {'Parent': base}
    context.update(namespace or {})
    exec(compile(tree, str(path), 'exec'), context)
    return context[name]
