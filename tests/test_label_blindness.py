import ast
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRY = os.path.join(_ROOT, "labelling.py")
FORBIDDEN = "benchmark"

# repo modules the labelling pipeline is allowed to import
ALLOWED_LOCAL = {"schema"}

def module_path(name):
    # resolve a module name to a file in this repository
    parts = name.split(".")
    candidate = os.path.join(_ROOT, *parts) + ".py"
    if os.path.isfile(candidate):
        return candidate
    pkg_init = os.path.join(_ROOT, *parts, "__init__.py")
    if os.path.isfile(pkg_init):
        return pkg_init
    return None

def imports_of(path):
    # find all the modules imported by a py file
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)

    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module)
    return names

def local_import_graph(entry):
    # follow repo-local imports starting from the entry file
    seen = {entry}
    frontier = [entry]
    while frontier:
        path = frontier.pop()
        for name in imports_of(path):
            resolved = module_path(name)
            if resolved and resolved not in seen:
                seen.add(resolved)
                frontier.append(resolved)
    return seen

def references_benchmark(path):
    # check imports and string literals for references to the benchmark
    with open(path) as f:
        source = f.read()

    hits = []
    tree = ast.parse(source, filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if FORBIDDEN in node.value.lower():
                hits.append(("string", node.value[:60], node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if FORBIDDEN in alias.name.lower():
                    hits.append(("import", alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.module and FORBIDDEN in node.module.lower():
                hits.append(("import", node.module, node.lineno))
    return hits

def test_labelling_blindness():
    assert os.path.isfile(ENTRY), f"entry point not found: {ENTRY}"

    graph = local_import_graph(ENTRY)
    relative = sorted(os.path.relpath(p, _ROOT) for p in graph)

    failures = []

    # the labelling import graph should not reference the benchmark
    for path in sorted(graph):
        for kind, value, lineno in references_benchmark(path):
            failures.append(
                f"{os.path.relpath(path, _ROOT)}:{lineno} "
                f"references benchmark via {kind}: {value!r}"
            )

    # keep the labelling dependency graph limited to expected modules
    reached = {os.path.splitext(os.path.relpath(p, _ROOT))[0].replace(os.sep, ".")
               for p in graph}
    reached.discard("labelling")
    unexpected = reached - ALLOWED_LOCAL
    if unexpected:
        failures.append(
            f"labelling.py reaches unexpected repo modules: "
            f"{sorted(unexpected)}. Permitted: {sorted(ALLOWED_LOCAL)}. "
            f"Widen ALLOWED_LOCAL only if the new dependency genuinely "
            f"cannot reach the benchmark."
        )

    assert not failures, (
        "Labelling blindness violated:\n  " + "\n  ".join(failures)
    )

    return relative

if __name__ == "__main__":
    graph = test_labelling_blindness()
    print("PASS — labelling pipeline is blind to the benchmark")
    print(f"  repo-local import graph ({len(graph)} files):")
    for p in graph:
        print(f"    {p}")