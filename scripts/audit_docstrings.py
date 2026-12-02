"""Check public signatures, parameter descriptions and return sections."""

import argparse
import ast
import csv
from collections import defaultdict
from inspect import Parameter, getdoc, getsource, isclass, signature
from pathlib import Path
import pickle
import re
import sys
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
CONSTANT_TYPES = (ast.Constant, ast.NameConstant) if sys.version_info < (3, 8) else (ast.Constant,)
ESTIMATOR_MEMBERS = ("fit", "predict", "evaluate", "save_checkpoint", "load_checkpoint")
CENTRAL_MEMBERS = {
    "Evaluator": ("evaluate", "available_metrics"),
    "TrajectoryMetadata": ("validate",),
}


def entries():
    from generate_model_catalog import inventory, sections
    import rulforge
    from rulforge import data, losses

    yield from sections(inventory()[0])
    for name in rulforge.__all__:
        if name.startswith("_"):
            continue
        page = "models/index" if name == "evaluate_predictions" else "getting-started/api"
        yield page, name, "rulforge", getattr(rulforge, name)
    for name in losses.__all__:
        if getattr(losses, name) is getattr(rulforge, name, None):
            continue
        yield "getting-started/api", name, "rulforge.losses", getattr(losses, name)
    for name, page in (
        ("FeatureExtractor", "models/index"), ("SensorPartitions", "models/index"),
        ("SurvivalTarget", "models/survival/index"), ("TrajectoryMetadata", "getting-started/api"),
    ):
        yield page, name, "rulforge.data", getattr(data, name)


def signature_parameters(obj):
    params = signature(obj).parameters.values()
    if isclass(obj) and all(p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD) for p in params):
        from torch import nn

        if obj.__init__ in (object.__init__, nn.Module.__init__):
            return set()
    return {p.name for p in params if p.name not in ("self", "cls")}


def value_is_returned(obj):
    if isclass(obj):
        return False
    if getattr(obj, "__isabstractmethod__", False):
        return True
    try:
        tree = ast.parse(dedent(getsource(obj))).body[0]
    except (OSError, TypeError, SyntaxError):
        return True
    # Return statements inside nested functions belong to those functions.
    nodes = list(ast.iter_child_nodes(tree))
    while nodes:
        node = nodes.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(node, ast.Return) and node.value is not None:
            value = node.value
            if not (isinstance(value, CONSTANT_TYPES) and value.value is None):
                return True
        nodes.extend(ast.iter_child_nodes(node))
    return False


def source_fields(obj, use_numpydoc):
    doc = getdoc(obj) or ""
    if use_numpydoc:
        parsed = use_numpydoc(doc)
        fields = (*parsed["Parameters"], *parsed["Other Parameters"])
        descriptions = {name.strip().lstrip("*"): " ".join(field.desc).strip()
                        for field in fields for name in field.name.split(",")}
        return descriptions, bool(parsed["Returns"] or parsed["Yields"])

    sections = defaultdict(list)
    section = None
    lines = doc.splitlines()
    for index, line in enumerate(lines):
        if line and index + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[index + 1]):
            section = line
        elif section and not re.fullmatch(r"-{3,}", line):
            sections[section].append(line)
    descriptions = {}
    for section in ("Parameters", "Other Parameters"):
        names = []
        for line in sections[section]:
            if line and not line.startswith(" "):
                head = line.split(" : ", 1)[0]
                names = [name.strip().lstrip("*") for name in head.split(",")]
                descriptions.update({name: "" for name in names})
            elif line.strip():
                for name in names:
                    descriptions[name] += " " + line.strip()
    return descriptions, any(line.strip() for key in ("Returns", "Yields") for line in sections[key])


def parents(node):
    parent = node.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def rendered_fields(description):
    from docutils import nodes
    from sphinx import addnodes

    names = {}
    returns = False
    for field in description[-1].findall(nodes.field):
        if next((p for p in parents(field) if isinstance(p, addnodes.desc)), None) is not description:
            continue
        label = field[0].astext().lower()
        if label in ("returns", "return type", "yields"):
            returns = True
        if label in ("parameters", "keyword arguments", "other parameters"):
            for block in list(field[1].findall(nodes.list_item)) or [field[1]]:
                text = block.astext()
                head = re.split(r" [–—] ", text, maxsplit=1)[0].split(" (", 1)[0]
                for name in re.findall(r"[A-Za-z_]\w*", head):
                    names[name] = text
    return names, returns


def member_names(obj, name, module):
    if not isclass(obj):
        return ()
    if module == "rulforge.methods":
        return ESTIMATOR_MEMBERS
    if name in CENTRAL_MEMBERS:
        return CENTRAL_MEMBERS[name]
    from scripts.generate_public_api import public_callable_names

    return public_callable_names(obj)


def audit(html, use_numpydoc):
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def doctree(page):
        return pickle.loads((html / ".doctrees" / (page + ".doctree")).read_bytes())

    for page, name, module, obj in entries():
        if html:
            from sphinx import addnodes

            found = {node.get("fullname"): node.parent for node in doctree(page).findall(addnodes.desc_signature)
                     if node.get("module") == module}
            members = member_names(obj, name, module)
        else:
            if obj.__module__.startswith("torch."):
                continue
            members = member_names(obj, name, module)
        public = [(name, obj)] + [(name + "." + key, getattr(obj, key, None)) for key in members]
        for qualified, operand in public:
            if not callable(operand):
                continue
            try:
                expected = signature_parameters(operand)
            except (TypeError, ValueError):
                continue
            description = found.get(qualified) if html else None
            if html:
                actual, returns = rendered_fields(description) if description is not None else ({}, False)
            else:
                actual, returns = source_fields(operand, use_numpydoc)
            requires_return = value_is_returned(operand)
            empty = {key for key, text in actual.items() if not text.strip()
                     or re.fullmatch(r"(?:TODO|TBD|placeholder)[.!]?", text.strip(), re.IGNORECASE)}
            yield dict(
                object=module + "." + qualified, page=page, signature=str(signature(operand)),
                kind="class" if isclass(operand) else "callable", parameter_count=len(expected),
                documented_count=len(expected & set(actual)), missing=" ".join(sorted(expected - set(actual))),
                unexpected=" ".join(sorted(set(actual) - expected)), empty=" ".join(sorted(empty)),
                required_returns=requires_return, has_returns=returns, rendered=not html or description is not None,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", action="store_true")
    mode.add_argument("--html", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, default=ROOT)
    parser.add_argument("--numpydoc", action="store_true")
    args = parser.parse_args()
    parse_numpy = None
    if args.numpydoc:
        from numpydoc.docscrape import NumpyDocString
        parse_numpy = NumpyDocString
    sys.path[:0] = [str(args.checkout / "scripts"), str(args.checkout / "docs/_ext"), str(args.checkout)]
    rows = list(audit(args.html.resolve() if args.html else None, parse_numpy))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    failures = [row for row in rows if row["missing"] or row["unexpected"] or row["empty"]
                or (row["required_returns"] and not row["has_returns"]) or not row["rendered"]]
    constructors = [row for row in rows if row["kind"] == "class"]
    print("{} signatures, {} missing parameters ({} in constructors), {} affected pages, "
          "{} constructors with undocumented parameters, {} required Returns omissions, {} failing rows".format(
              len(rows), sum(len(row["missing"].split()) for row in rows),
              sum(len(row["missing"].split()) for row in constructors),
              len({row["page"] for row in failures}), sum(bool(row["missing"]) for row in constructors),
              sum(row["required_returns"] and not row["has_returns"] for row in rows), len(failures)))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
