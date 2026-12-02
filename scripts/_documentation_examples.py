"""Discover, audit, and run Python examples published by the documentation."""

import ast
import csv
from contextlib import redirect_stdout
from dataclasses import dataclass
import doctest
from importlib import import_module
import json
from io import StringIO
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PYTHON = {"python", "python3", "py"}
EXCLUSIONS = {"SKIPPED_EXTERNAL_DATA", "SKIPPED_OPTIONAL_DEPENDENCY", "SKIPPED_HARDWARE",
              "NON_EXECUTABLE_FRAGMENT"}
DIRECTIVE = re.compile(r"^(?P<indent> *)\.\. (?P<name>[\w-]+)::(?:\s+(?P<arg>.*))?$")
POLICY = re.compile(r"^\s*\.\. example-policy: ([A-Z_]+) (.+)$")
FD001 = DOCS / "getting-started/examples/fd001.py"


@dataclass
class Example:
    source: Path
    example_id: str
    category: str
    code: str
    policy: str = "RUN"
    reason: str = ""
    doctest_kind: bool = False
    standalone: bool = False
    argument: str = ""


def rst_examples(path, text):
    """Read nested Python blocks, doctests and source inclusions in order."""
    lines = text.splitlines()
    pending = None
    index = 0
    while index < len(lines):
        line_number = index + 1
        line = lines[index]
        index += 1
        match = POLICY.fullmatch(line)
        if match:
            if pending or match[1] not in EXCLUSIONS | {"DEVELOPMENT", "STANDALONE"}:
                raise ValueError("{}:{} invalid example policy".format(path, line_number))
            pending = match.groups()
            continue
        match = DIRECTIVE.fullmatch(line)
        doctest_kind = line.lstrip().startswith(">>>")
        if not (match or doctest_kind):
            continue
        if doctest_kind:
            start = index - 1
            while index < len(lines) and lines[index].strip():
                index += 1
            code = dedent("\n".join(lines[start:index])) + "\n"
            kind = "doctest"
        else:
            directive, arg = match["name"], match["arg"] or ""
            indent = len(match["indent"])
            body = []
            while index < len(lines) and (not lines[index].strip() or
                                          len(lines[index]) - len(lines[index].lstrip()) > indent):
                body.append(lines[index])
                index += 1
            options = []
            while body and (not body[0].strip() or body[0].lstrip().startswith(":")):
                if body[0].strip():
                    options.append(body[0].strip())
                body.pop(0)
            code = dedent("\n".join(body)).strip("\n") + "\n"
            if directive in {"literalinclude", "notebook-code"}:
                target = DOCS / arg.lstrip("/") if arg.startswith("/") else path.parent / arg
                if target.suffix not in {".py", ".ipynb"}:
                    continue
                if any(option.startswith((":lines:", ":start-", ":end-")) for option in options):
                    raise ValueError("{}:{} example include needs an explicit validation of the slice".format(
                        path, line_number))
                yield Example(path, str(line_number), "included source", "", argument=str(target.resolve()))
                continue
            if directive in {"code-block", "code", "sourcecode"} and arg in PYTHON:
                kind = "rst"
            elif directive in {"doctest", "testcode"}:
                doctest_kind = directive == "doctest"
                kind = directive
            else:
                # The processing above skips content belonging to directives
                # such as tables. Revisit nested directives within that content.
                index -= len(body)
                continue
        policy, reason = pending or ("RUN", "")
        pending = None
        yield Example(path, str(line_number), "development" if policy == "DEVELOPMENT" else kind,
                      code, policy, reason, doctest_kind, policy == "STANDALONE")
    if pending:
        raise ValueError("{} has an unused example policy".format(path))


def docstring_examples(package):
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        source = Path("rulforge") / path.relative_to(package)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if doc and ">>>" in doc and doctest.DocTestParser().get_examples(doc):
                    yield Example(source, str(getattr(node, "lineno", 1)), "docstring doctest", doc, doctest_kind=True)


def discover(package):
    """Yield each original example once plus pointers to published inclusions."""
    for path in sorted(DOCS.rglob("*")):
        if not path.is_file() or path.relative_to(DOCS).parts[0] in {"_build", "_ext", "_templates", "_static"}:
            continue
        if path.suffix in {".rst", ".inc"}:
            yield from rst_examples(path, path.read_text(encoding="utf-8"))
        elif path.suffix == ".py" and path != DOCS / "conf.py":
            code = path.read_text(encoding="utf-8")
            if path == FD001:
                yield Example(path, "official", "python script", code, "SKIPPED_EXTERNAL_DATA",
                              "Requires the three official NASA C-MAPSS FD001 files.")
                for method in ("lstm", "gaussian", "ae", "ssl"):
                    yield Example(path, "synthetic-" + method, "synthetic fixture", code,
                                  reason="Runs the tutorial against a deterministic FD001-shaped fixture.",
                                  standalone=True, argument=method)
            else:
                yield Example(path, "script", "python script", code, standalone=True)
        elif path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for number, cell in enumerate(notebook["cells"], 1):
                if cell["cell_type"] == "code":
                    yield Example(path, str(number), "notebook", "".join(cell["source"]))
    readme = ROOT / "README.md"
    for match in re.finditer(r"(?m)^[ \t]*```(?:python3?|py)\s*\n([\s\S]*?)^[ \t]*```\s*$",
                             readme.read_text(encoding="utf-8")):
        yield Example(readme, str(match.start()), "readme", dedent(match[1]), standalone=True)
    smoke = ROOT / "scripts/smoke_installed.py"
    yield Example(smoke, "script", "installed smoke", smoke.read_text(encoding="utf-8"), standalone=True)
    yield from docstring_examples(package)


def import_rows(examples):
    manifest = json.loads((ROOT / "public_api.json").read_text(encoding="utf-8"))
    canonical = {row["canonical_import"] for row in manifest["symbols"]}
    namespaces = {path.rpartition(".")[0] for path in canonical}
    namespaces.update(("rulforge", "rulforge.components", "rulforge.evaluation"))
    for example in examples:
        if not example.code:
            continue
        source = relative(example.source)
        code = ("\n".join(item.source for item in doctest.DocTestParser().get_examples(example.code))
                if example.doctest_kind else example.code)
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            status = "EXCLUDED" if example.policy == "NON_EXECUTABLE_FRAGMENT" else "FAIL"
            yield (source, example.example_id, "", "", status, str(error))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                paths = [((node.module or "") + "." + name.name) for name in node.names]
            elif isinstance(node, ast.Import):
                paths = [name.name for name in node.names]
            else:
                continue
            for path in paths:
                if path.partition(".")[0] != "rulforge":
                    continue
                if path in canonical or path in namespaces:
                    yield (source, example.example_id, path, path, "PASS", "")
                elif example.policy == "DEVELOPMENT":
                    yield (source, example.example_id, path, "", "DEVELOPMENT", example.reason)
                else:
                    name = path.rpartition(".")[2]
                    expected = sorted(item for item in canonical if item.endswith("." + name))
                    yield (source, example.example_id, path, " ".join(expected),
                           "FAIL", "Use the manifest import or explicitly classify the development example.")


def fd001_fixture(directory, np):
    """Produce train and test asset histories with all tutorial columns and splits."""
    path = directory / "data"
    path.mkdir()
    rng = np.random.RandomState(71)
    training, test = [], []
    for asset in range(1, 101):
        for rows, length in ((training, 31 + asset % 4), (test, 25 + asset % 9)):
            sensors = rng.normal(0, .1, size=(length, 24))
            sensors += np.linspace(0, 1, num=length)[:, None]
            rows.append(np.column_stack((np.full(length, asset), np.arange(1, length + 1), sensors)))
    np.savetxt(str(path / "train_FD001.txt"), np.vstack(training))
    np.savetxt(str(path / "test_FD001.txt"), np.vstack(test))
    np.savetxt(str(path / "RUL_FD001.txt"), np.arange(5, 105))
    return path


def relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_absolute() else path.as_posix()


def write_csv(path, headings, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headings)
        writer.writerows(rows)


def run(output, import_output=None, installed=False, imports_only=False):
    import numpy as np
    import rulforge
    import torch

    package = Path(rulforge.__file__).resolve().parent
    if installed and ROOT in package.parents:
        raise RuntimeError("The installed example check must import RULForge outside the checkout")
    examples = list(discover(package))
    if not examples:
        raise RuntimeError("No documentation examples were discovered")
    imports = list(import_rows(examples))
    if import_output:
        write_csv(import_output, ("source", "example_id", "import", "canonical_import", "status", "reason"), imports)
    import_errors = [row for row in imports if row[4] == "FAIL"]
    for row in import_errors:
        print("Noncanonical example import:", *row)
    if imports_only:
        return int(bool(import_errors))

    torch.set_num_threads(1)
    results, results_by_source, includes = [], {}, []
    original_directory, original_argv = Path.cwd(), sys.argv
    source = None
    with TemporaryDirectory(prefix="rulforge-examples-") as directory:
        try:
            for index, example in enumerate(examples):
                if example.category == "included source":
                    includes.append(example)
                    continue
                if example.policy in EXCLUSIONS:
                    results_by_source.setdefault(example.source, []).append(example.policy)
                    results.append((relative(example.source), example.example_id, example.category,
                                    example.policy, "0.000", example.reason))
                    continue
                if example.standalone or source != example.source:
                    work = Path(directory) / str(index)
                    work.mkdir()
                    os.chdir(work)
                    np.random.seed(7)
                    torch.manual_seed(7)
                    source = example.source
                    example_file = source if example.category == "installed smoke" else work / source.name
                    namespace = {"__name__": "__main__", "__file__": str(example_file)}
                sys.argv = [namespace["__file__"]]
                if example.category == "synthetic fixture":
                    sys.argv += [str(fd001_fixture(work, np)), "--method", example.argument]
                if example.category in {"python script", "synthetic fixture"}:
                    example_file.write_text(example.code, encoding="utf-8")
                start = perf_counter()
                status, reason = "PASS", example.reason
                try:
                    with redirect_stdout(StringIO()):
                        if example.doctest_kind:
                            test = doctest.DocTestParser().get_doctest(
                                example.code, namespace, str(source), str(source), 0)
                            if doctest.DocTestRunner().run(test, clear_globs=False).failed:
                                raise AssertionError("Doctest output does not match")
                            namespace.update(test.globs)
                        else:
                            exec(compile(example.code, str(source), "exec"), namespace)
                except (Exception, SystemExit) as error:
                    status, reason = "FAIL", repr(error)
                results_by_source.setdefault(example.source, []).append(status)
                results.append((relative(source), example.example_id, example.category, status,
                                "{:.3f}".format(perf_counter() - start), reason))
        finally:
            os.chdir(original_directory)
            sys.argv = original_argv
    for example in includes:
        target = Path(example.argument)
        statuses = results_by_source.get(target)
        if not statuses or "FAIL" in statuses:
            status = "FAIL"
        elif "SKIPPED_EXTERNAL_DATA" in statuses:
            status = "SKIPPED_EXTERNAL_DATA"
        elif all(value == "PASS" for value in statuses):
            status = "PASS"
        else:
            status = statuses[0]
        results.append((relative(example.source), example.example_id, example.category, status, "0.000",
                        "See execution records for " + relative(target)))
    write_csv(output, ("source", "example_id", "category", "status", "duration", "reason"), results)
    failures = [row for row in results if row[3] == "FAIL"]
    for row in failures:
        print("Example failure:", *row)
    print("{} example records, {} execution failures, {} import failures".format(
        len(results), len(failures), len(import_errors)))
    return int(bool(failures or import_errors))
