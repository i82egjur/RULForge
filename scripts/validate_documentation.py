"""Validate the public documentation against the current checkout."""

import argparse
import csv
import json
import os
from functools import lru_cache
from html.parser import HTMLParser
from inspect import Parameter, signature
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
CODE_BLOCK = re.compile(r"^\.\. code-block:: python\n\n((?:^(?:   .*|[ \t]*$)\n)+)", re.MULTILINE)


def example_blocks():
    """Yield the Python examples in documentation order within each source."""
    science = ROOT / "docs/_science"
    for path in sorted(science.rglob("*.rst")):
        blocks = CODE_BLOCK.findall(path.read_text(encoding="utf-8"))
        if path.name == "DirectRegression.rst":
            blocks.append('report = named.evaluate(X, y, metrics=["rmse"])\n'
                          'assert predictions.shape == (2,)\n'
                          'assert composed.predict(X, terminal=True)["y_pred"].shape == (2,)\n'
                          'assert injected.predict(X, terminal=True)["y_pred"].shape == (2,)\n')
        if blocks:
            yield path, [dedent(block) for block in blocks]
    examples_dir = ROOT / "docs/getting-started/examples"
    for path in sorted(examples_dir.glob("*.py")):
        if path.stem != "fd001":  # FD001 needs the official data files.
            yield path, [path.read_text(encoding="utf-8")]
    for path in sorted(examples_dir.glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        yield path, ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    readme = ROOT / "README.md"
    yield readme, re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.DOTALL)


def examples(output, installed=False):
    """Run the documented Python examples without leaving artifacts in the source tree."""
    import numpy as np
    import torch

    if installed:
        import rulforge

        if ROOT in Path(rulforge.__file__).resolve().parents:
            raise RuntimeError("The installed example check must import RULForge from site-packages")
    torch.set_num_threads(1)
    original_directory = Path.cwd()
    results = []
    with TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            for path, blocks in example_blocks():
                example_path = Path(directory) / path.name
                example_path.write_text("\n\n".join(blocks), encoding="utf-8")
                np.random.seed(7)
                torch.manual_seed(7)
                namespace = {"__name__": "__main__", "__file__": str(example_path)}
                for index, code in enumerate(blocks, 1):
                    try:
                        exec(compile(code, str(path), "exec"), namespace)
                    except Exception as error:
                        results.append((path.relative_to(ROOT), index, "FAIL", repr(error)))
                    else:
                        results.append((path.relative_to(ROOT), index, "PASS", ""))
        finally:
            os.chdir(original_directory)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "example", "status", "error"))
        writer.writerows(results)
    return int(any(status == "FAIL" for _, _, status, _ in results))


class Page(HTMLParser):
    """Collect targets and links from a built documentation page."""

    def __init__(self, path):
        super().__init__()
        self.ids, self.links, self.sidebars = set(), set(), []
        self.sidebar = None
        self.sidebar_level = None
        self.breadcrumb = ""
        self.in_contents = False
        self.contents = set()
        self.metadata = {}
        self.relations = {}
        self.images_without_alt = []
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "nav" and "lumina-sidebar-nav" in attrs.get("class", "").split():
            self.sidebar = []
            self.sidebars.append(self.sidebar)
        if tag == "li" and self.sidebar is not None:
            self.sidebar_level = next(
                (int(value.removeprefix("toctree-l")) for value in attrs.get("class", "").split()
                 if value.startswith("toctree-l")), None)
        if tag == "a" and self.sidebar_level is not None:
            self.sidebar.append((self.sidebar_level, attrs["href"]))
            self.sidebar_level = None
        if tag == "nav" and attrs.get("aria-label") == "Table of contents":
            self.in_contents = True
        if tag == "a" and self.in_contents:
            self.contents.add(attrs["href"])
        if tag == "meta" and attrs.get("data-pagefind-meta") == "breadcrumb[content]":
            self.breadcrumb = attrs["content"]
        if tag == "meta" and "name" in attrs:
            self.metadata.setdefault(attrs["name"], []).append(attrs.get("content", ""))
        if tag == "link" and attrs.get("rel") in ("next", "prev"):
            self.relations[attrs["rel"]] = attrs["href"]
        if tag == "img" and "alt" not in attrs:
            self.images_without_alt.append(attrs.get("src"))
        for name, value in attrs.items():
            if value and name == "id":
                self.ids.add(value)
            if value and name in ("href", "src"):
                self.links.add(value)

    def handle_endtag(self, tag):
        if tag == "nav":
            self.sidebar = None
            self.sidebar_level = None
            self.in_contents = False


def html(site):
    """Validate local links, files and fragments in the built site."""
    pages = {path.resolve(): Page(path) for path in site.rglob("*.html")}
    if not pages:
        raise ValueError("No HTML files found in {}".format(site))
    errors = []

    @lru_cache(maxsize=None)
    def locate(source, relative):
        target = (source / relative).resolve()
        return target / "index.html" if target.is_dir() else target

    @lru_cache(maxsize=None)
    def exists(path):
        return path.is_file()

    from generate_model_catalog import COMPONENT_TYPES, FAMILIES

    expected = [
        (1, "getting-started/index.html"),
        *((2, f"getting-started/{name}.html")
          for name in ("installation", "quickstart")),
        (1, "user-guide.html"),
        (1, "models/index.html"),
        *((2, f"models/{family}/index.html") for family in FAMILIES),
        (1, "components/index.html"),
        *((2, f"components/{role}/index.html") for role in COMPONENT_TYPES),
        (1, "data-and-evaluation.html"),
        (1, "tutorials.html"),
        *((2, f"getting-started/{name}.html")
          for name in ("notebooks", "fd001", "usage-examples")),
        (1, "scientific-benchmarks.html"),
        (1, "developer-guide.html"),
        (1, "getting-started/api.html"),
        (1, "release-notes.html"),
    ]
    for source, page in pages.items():
        relative_name = source.relative_to(site).as_posix()
        actual = [
            [(level, locate(source.parent, urlsplit(link).path).relative_to(site).as_posix()
              if urlsplit(link).path else relative_name) for level, link in sidebar]
            for sidebar in page.sidebars
        ]
        if actual != [expected, expected]:
            errors.append(f"{relative_name}: unexpected desktop or mobile sidebar {actual}")
        if len(page.metadata.get("viewport", ())) != 1:
            errors.append(f"{relative_name}: expected one viewport tag")
        if relative_name not in {"genindex.html", "search.html", "py-modindex.html"}:
            descriptions = page.metadata.get("description", ())
            if len(descriptions) != 1 or not descriptions[0].strip():
                errors.append(f"{relative_name}: expected one nonempty description")
        for image in page.images_without_alt:
            errors.append(f"{relative_name}: missing alt text for {image}")
        for relation, href in page.relations.items():
            peer = pages.get(locate(source.parent, unquote(urlsplit(href).path)))
            inverse = "prev" if relation == "next" else "next"
            if peer is not None and inverse in peer.relations:
                reverse = unquote(urlsplit(peer.relations[inverse]).path)
                target = locate(locate(source.parent, unquote(urlsplit(href).path)).parent, reverse)
                if target != source:
                    errors.append(f"{relative_name}: inconsistent {relation} link to {href}")
        for link in page.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            relative = unquote(parsed.path)
            target = locate(source.parent, relative) if relative else source
            fragment = unquote(parsed.fragment)
            if not exists(target) or (fragment and target in pages and fragment not in pages[target].ids):
                errors.append("{} -> {}".format(source.relative_to(site), link))
    notebooks = pages[site / "getting-started/notebooks.html"]
    for notebook in (ROOT / "docs/getting-started/examples").glob("*.ipynb"):
        copies = [locate(site / "getting-started", urlsplit(link).path) for link in notebooks.links
                  if urlsplit(link).path.endswith("/" + notebook.name)]
        if len(copies) != 1 or not copies[0].is_file() or copies[0].read_bytes() != notebook.read_bytes():
            errors.append(f"Missing notebook download: {notebook.name}")
    for error in errors:
        print(error)
    print("{} pages checked for local links and flat sidebars".format(len(pages)))
    return int(bool(errors))


def catalogue(site):
    """Check page coverage, live signatures, math and search against the Sphinx build."""
    import pickle

    from docutils import nodes
    from sphinx import addnodes
    from sphinx.search import js_index
    from sphinx.util.inventory import InventoryFile
    from sphinx.util.typing import stringify_annotation

    from generate_model_catalog import (
        COMPONENT_TYPES, DOCS, component_classifications, components, methods, inventory, outputs, rulforge, sections,
    )

    assert Path(rulforge.__file__).resolve().parent == ROOT / "rulforge"

    sys.path.insert(0, str(DOCS / "_ext"))
    grouped, options, architecture_catalog = inventory()
    generated, _, counts, architectures = outputs()
    authored_pages = {
        "index", "user-guide", "data-and-evaluation", "tutorials",
        "scientific-benchmarks", "developer-guide", "release-notes",
        "getting-started/index", "getting-started/installation", "getting-started/quickstart",
        "getting-started/notebooks", "getting-started/usage-examples",
        "getting-started/fd001", "getting-started/api",
    }
    expected = {*generated, *authored_pages}
    sources = {path.relative_to(DOCS).with_suffix("").as_posix()
               for path in DOCS.rglob("*.rst") if not path.relative_to(DOCS).parts[0].startswith("_")}
    assert expected == sources, sorted(expected ^ sources)
    for page, content in generated.items():
        assert (DOCS / (page + ".rst")).read_text() == content.rstrip() + "\n", page

    index = js_index.loads((site / "searchindex.js").read_text())
    assert expected == set(index["docnames"]), sorted(expected ^ set(index["docnames"]))
    indexed_objects = {
        f"{module}.{name}": index["docnames"][page_index]
        for module, signatures in index["objects"].items()
        for page_index, _, _, _, name in signatures
    }
    with (site / "objects.inv").open("rb") as stream:
        objects_inventory = InventoryFile.load(stream, "", lambda _, uri: uri)

    obsolete = {"bayesrul", "bayesianlstm", "cnnregression", "cnnautoencod", "stackedlstmmlp"}
    retired_terms = obsolete & (set(index["terms"]) | set(index["titleterms"]))
    old_import = re.compile(r"\brulforge\.(models|architectures|learning|training|inference|trainers)\b")
    for path in [*DOCS.rglob("*.rst"), *(ROOT / name for name in ("README.md", "CODE_STRUCTURE.md", "MODEL_CATALOG.md"))]:
        if "_build" not in path.relative_to(ROOT).parts:
            assert not old_import.search(path.read_text()), path

    def doctree(page):
        return pickle.loads((site / ".doctrees" / (page + ".doctree")).read_bytes())

    def parameters(text):
        """Normalize presentation whitespace and quote style."""
        return re.sub(r"\s+", "", text).replace('"', "'")

    entries = list(sections(grouped))
    assert len({obj for _, _, _, obj in entries}) == len(entries), "Duplicate API entries"
    assert {name for _, name, module, _ in entries if module == methods.__name__} == set(methods.__all__)
    assert {page.split("/")[1] for page in generated if page.startswith("components/") and page != "components/index"} == {
        *COMPONENT_TYPES,
    }
    documented = {obj for _, _, _, obj in entries}
    assert all(getattr(components, name) in documented for name in components.__all__)
    targets = {obj: (page, name, module) for page, name, module, obj in entries}
    classifications = component_classifications(targets, options)
    assert set(classifications) == set(COMPONENT_TYPES)
    identities = [obj for groups in classifications.values() for objects in groups.values() for obj in objects]
    assert len(identities) == len(set(identities)), "Duplicate component catalogue entries"
    for role, groups in classifications.items():
        page = f"components/{role}/index"
        rendered = Page(site / (page + ".html"))
        assert groups, page
        links = {((site / page).parent / unquote(urlsplit(link).path)).resolve() for link in rendered.links
                 if not urlsplit(link).scheme and not urlsplit(link).netloc}
        for group, objects in groups.items():
            assert objects
            for obj in objects:
                target = targets[obj][0]
                assert site / (target + ".html") in links, (page, target)

    architecture_pages = {name: page for page, name, _, obj in entries
                          if any(role == "model" for role, _ in options[obj])}
    direct_page = generated["models/direct_regression/deterministic/DirectRegression"]
    for key, row in architecture_catalog.items():
        page = architecture_pages[row["name"]]
        assert row["documentation"] == page, row
        assert f"``{row['name']}``\n     - ``{key}``" in direct_page
        assert f":doc:`Architecture </{page}>`" in direct_page
        assert page not in generated["components/encoders/index"]

    errors = []
    for page, name, module, obj in entries:
        tree = doctree(page)
        if module == methods.__name__:
            headings = {title.astext() for title in tree.findall(nodes.title)}
            assert "Composition" in headings and "Component References" not in headings, page
        actual_page = Page(site / (page + ".html"))
        assert actual_page.breadcrumb, page
        qualified = f"{module}.{name}"
        assert indexed_objects[qualified] == page, qualified
        kind = "py:class" if isinstance(obj, type) else "py:function"
        assert objects_inventory[kind][qualified][2].split("#")[0] == page + ".html", qualified
        api = [node for node in tree.findall(addnodes.desc_signature)
               if node.get("fullname") == name and node.get("module") == module]
        assert len(api) == 1, (page, len(api))
        actual = next(api[0].findall(addnodes.desc_parameterlist), None)
        rendered = [parameters(parameter.astext()) for parameter in actual] if actual else []
        sig = signature(obj)
        if isinstance(obj, type) and obj.__module__.startswith("rulforge."):
            from torch import nn

            if obj.__init__ in (object.__init__, nn.Module.__init__):
                sig = sig.replace(parameters=())
        live = []
        prior_kind = None
        for parameter in sig.parameters.values():
            if prior_kind == parameter.POSITIONAL_ONLY and parameter.kind != prior_kind:
                live.append("/")
            if parameter.kind == parameter.KEYWORD_ONLY and prior_kind not in (
                    parameter.KEYWORD_ONLY, parameter.VAR_POSITIONAL):
                live.append("*")
            value = str(parameter.replace(annotation=parameter.empty))
            if parameter.annotation is not parameter.empty:
                annotation = stringify_annotation(parameter.annotation, mode="smart")
                annotation = re.sub(r"~(?:[\w.]+\.)", "", annotation)
                name_end = value.find("=") if parameter.default is not parameter.empty else len(value)
                value = value[:name_end] + ":" + annotation + value[name_end:]
            live.append(parameters(value))
            prior_kind = parameter.kind
        if prior_kind == Parameter.POSITIONAL_ONLY:
            live.append("/")
        if rendered != live:
            errors.append((page, rendered, live))
    for error in errors:
        print(error)

    equations = 0
    blocks = 0
    for page in expected:
        doc = doctree(page)
        for node in doc.findall(lambda node: isinstance(node, (nodes.math, nodes.math_block))):
            equation = re.sub(r"\\[{}]", "", node.astext())
            balance = 0
            for char in equation:
                balance += (char == "{") - (char == "}")
                assert balance >= 0, (page, equation)
            assert equation.strip() and balance == 0, (page, equation)
            equations += 1
        for block in doc.findall(nodes.literal_block):
            if block.get("language") == "python" and block.source and "_science" in block.source:
                compile(block.astext(), block.source, "exec")
                blocks += 1
    print("{} methods, {} components, {} complete architectures, {} searchable pages, "
          "{} math nodes and {} Python examples".format(
              counts["models"], counts["components"], architectures, len(expected), equations, blocks))
    if retired_terms:
        print("Retired terms in the search index:", sorted(retired_terms))
    return int(bool(errors or retired_terms))


def signatures():
    """Print the live constructor signatures listed in the API guide."""
    sys.path.insert(0, str(ROOT))
    from rulforge import methods

    for name in sorted(methods.__all__):
        print(name + str(signature(getattr(methods, name))))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--examples", type=Path)
    modes.add_argument("--html", type=Path)
    modes.add_argument("--catalogue", type=Path)
    modes.add_argument("--signatures", action="store_true")
    parser.add_argument("--installed", action="store_true", help="Run examples against an installed package")
    args = parser.parse_args()
    if args.examples:
        if not args.installed:
            sys.path.insert(0, str(ROOT))
        return examples(args.examples, installed=args.installed)
    if args.html:
        return html(args.html.resolve())
    if args.catalogue:
        return catalogue(args.catalogue.resolve())
    return signatures()


if __name__ == "__main__":
    sys.exit(main())
