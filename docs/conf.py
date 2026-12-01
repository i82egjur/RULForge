"""Sphinx settings for the in-repository RULForge documentation."""
import ast
import json
import os
import re
import sys
from inspect import signature as inspect_signature
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

from rulforge import available_methods, component_catalog

project = "RULForge"
package_setup = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
setup_call = next(
    statement.value for statement in package_setup.body
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
    and isinstance(statement.value.func, ast.Name) and statement.value.func.id == "setup"
)
release = ast.literal_eval(next(arg.value for arg in setup_call.keywords if arg.arg == "version"))
rst_prolog = f"""
.. |rulforge-version| replace:: v{release}
.. |method-count| replace:: {len(available_methods())}
.. |component-count| replace:: {sum(map(len, component_catalog().values()))}
"""
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "dropdown",
]
exclude_patterns = ["_build", "_science", "_templates"]
add_module_names = True
autodoc_typehints = "signature"
html_theme = os.environ.get("RULFORGE_DOCS_THEME", "lumina")
navigation_depth = 2
html_context = {"rulforge_navigation_depth": navigation_depth}
html_static_path = ["_static"]
html_css_files = ["scientific.css", "homepage.css"]
if html_theme == "alabaster":
    html_theme_options = {
        "fixed_sidebar": True,
        "page_width": "1440px",
        "sidebar_includehidden": False,
        "show_relbar_bottom": True,
    }
    templates_path = ["_templates"]
    html_sidebars = {"**": ["searchbox.html", "rulforge-navigation.html"]}
    html_css_files.insert(0, "catalog.css")
else:
    html_baseurl = os.environ.get("RULFORGE_DOCS_BASE_URL", "https://i82egjur.github.io/RULForge/")
    html_theme_options = {
        "disable_seo": True, "search_backend": "sphinx", "nav_depth": str(navigation_depth),
        "accent_color": "#40677d", "show_toc": "true", "show_attribution": "false",
    }
    html_css_files.append("lumina-catalog.css")
    html_js_files = ["sidebar-defaults.js"]
highlight_language = "python"

# NumPy-style docstrings include descriptive types and third-party annotations.
# Keep these as literals without requiring a network-loaded objects inventory.
nitpick_ignore = [
    ("py:class", target) for target in (
        "array-like", "path-like", "sequence", "iterable", "mapping", "optional",
        "arrays", "callable", "estimator", "string", "{'layer'}", "{'logvar'", "'scale'", "'diffusion'}", "{'vector'",
        "Tensor", "torch.Tensor", "torch.LongTensor", "torch.nn.Module", "numpy.ndarray",
        "torch.device", "torch.nn.modules.module.Module", "torch.nn.utils.rnn.PackedSequence",
        "torch.optim.Optimizer",
        "{'mean'", "'sum'", "'none'}", "default='mean'", "collection", "{'population'", "'sample'}", "'max'}",
        "{None", "'mean'", "'weights'}", "{'lrt'", "'fo'", "'rad'}",
        "TrajectoryMetadata", "rulforge.data.trajectory_metadata.TrajectoryMetadata",
        "{'last'", "'hidden'", "'state'", "'sequence'}",
    )
]


def resolve_annotation(app, env, node, contnode):
    """Resolve public annotation aliases and links in upstream PyTorch docstrings."""
    from docutils import nodes
    from sphinx.util.nodes import make_refnode

    aliases = {
        "SurvivalTarget": ("models/survival/index", "rulforge.data.SurvivalTarget"),
        "SensorPartitions": ("models/index", "rulforge.data.SensorPartitions"),
        "rulforge.evaluation.evaluator.Evaluator.evaluate": ("models/index", "rulforge.evaluate_predictions"),
    }
    target = node["reftarget"]
    if target in aliases:
        doc, anchor = aliases[target]
        return make_refnode(app.builder, node["refdoc"], doc, anchor, contnode)
    upstream = {
        "tf32_on_ampere": "https://docs.pytorch.org/docs/stable/notes/cuda.html",
        "fp16_on_mi200": "https://docs.pytorch.org/docs/stable/notes/hip.html",
    }
    if node.get("refdomain") == "std" and target in upstream:
        link = nodes.reference("", "", refuri=upstream[target])
        link += contnode
        return link
    if node.get("refdomain") == "py" and node.get("reftype") == "attr":
        if target in {"reduction", "size_average", "reduce"}:
            return nodes.literal(text=contnode.astext())
    return None


def format_docstrings(app, what, name, obj, options, lines):
    """Use current terminology and resolve links to upstream PyTorch docs."""
    for index, line in enumerate(lines):
        lines[index] = (line.replace("DeVol-style BayesRUL Inception", "DeVol-style Inception encoder")
                        .replace("a BayesRUL vector encoder", "a vector encoder")
                        .replace("the four BayesRUL encoders", "the conditional Gaussian encoders")
                        .replace("The BayesRUL configuration", "The convolutional weight-posterior configuration"))
    module = getattr(obj, "__module__", "")
    if module not in {"torch.nn.modules.loss", "torch.nn.modules.linear"}:
        return
    upstream = {
        ":ref:`broadcasting to a common shape <broadcasting-semantics>`":
            "`broadcasting to a common shape <https://docs.pytorch.org/docs/stable/notes/broadcasting.html>`__",
        ":ref:`TensorFloat32<tf32_on_ampere>`":
            "`TensorFloat32 <https://docs.pytorch.org/docs/stable/notes/cuda.html>`__",
        ":ref:`different precision<fp16_on_mi200>`":
            "`different precision <https://docs.pytorch.org/docs/stable/notes/hip.html>`__",
    }
    for index, line in enumerate(lines):
        for reference, link in upstream.items():
            line = line.replace(reference, link)
        lines[index] = line


def preserve_constructor_annotations(app, what, name, obj, options, signature, return_annotation):
    """Keep declared annotations when older Python adds implicit Optional."""
    if what != "class" or signature is None:
        return None
    try:
        parameters = inspect_signature(obj).parameters.values()
    except (TypeError, ValueError):
        return None
    rendered = signature
    for param in parameters:
        annotation = param.annotation
        if param.default is None and getattr(annotation, "__module__", None) == "builtins":
            inferred = f"{param.name}: Optional[{annotation.__name__}] = None"
            rendered = rendered.replace(inferred, str(param))
    if rendered != signature:
        return rendered, return_annotation
    return None


def prune_html(app, exception):
    """Remove HTML and source copies of retired generated RST pages."""
    if exception or app.builder.name != "html":
        return
    output = Path(app.outdir)
    manifest = output / ".rulforge-generated-pages.json"
    current = app.env.found_docs
    previous = set(json.loads(manifest.read_text(encoding="utf-8"))) if manifest.exists() else set()
    for docname in previous - current:
        paths = (output / (docname + ".html"), output / "_sources" / (docname + ".rst.txt"))
        for path in paths:
            if output.resolve() in path.resolve().parents and path.is_file():
                path.unlink()
    manifest.write_text(json.dumps(sorted(current)) + "\n", encoding="utf-8")


def refresh_sidebar(app, env, added, changed, removed):
    """Refresh the shared navigation when its document inventory changes."""
    if added or removed:
        return env.found_docs - removed
    return ()


def remove_duplicate_viewport(app, pagename, templatename, context, doctree):
    """Keep the viewport tag supplied by the Sphinx theme."""
    context["metatags"] = re.sub(
        r'<meta name="viewport"[^>]*>', "", context.get("metatags", ""))


def setup(app):
    if html_theme == "lumina":
        # Lumina 2.19 registers sitemap handlers even with SEO disabled.
        # This site has no sitemap, and those handlers open an IPC server.
        app.setup_extension("sphinx_lumina_theme")
        for event in ("builder-inited", "html-page-context", "build-finished"):
            for listener in tuple(app.events.listeners[event]):
                if listener.handler.__module__ == "sphinx_sitemap":
                    app.disconnect(listener.id)
    app.connect("html-page-context", remove_duplicate_viewport, priority=900)
    app.connect("autodoc-process-docstring", format_docstrings)
    app.connect("autodoc-process-signature", preserve_constructor_annotations)
    app.connect("missing-reference", resolve_annotation)
    app.connect("env-get-outdated", refresh_sidebar)
    app.connect("build-finished", prune_html)
