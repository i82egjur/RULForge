"""Sphinx settings for the in-repository RULForge documentation."""
import json
import os
import re
import subprocess
import sys
from html import escape
from inspect import signature as inspect_signature
from pathlib import Path

from docutils import nodes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

from rulforge import __version__, available_methods, component_catalog

project = "RULForge"
release = __version__
source_revision = os.environ.get("RULFORGE_SOURCE_SHA", os.environ.get("RULFORGE_DOCS_REVISION"))
if source_revision is None:
    try:
        source_revision = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        source_revision = "unavailable"
edition = os.environ.get("RULFORGE_DOCS_EDITION", "development")
rst_prolog = f"""
.. |rulforge-version| replace:: v{release}
.. |rulforge-source| replace:: ``{source_revision}``
.. |rulforge-edition| replace:: {edition.capitalize()}
.. |method-count| replace:: {len(available_methods())}
.. |component-count| replace:: {sum(map(len, component_catalog().values()))}
"""
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "dropdown",
    "notebook_code",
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
        "torch.device", "torch.dtype", "torch.nn.modules.module.Module", "torch.nn.utils.rnn.PackedSequence",
        "torch.optim.Optimizer",
        "{'mean'", "'sum'", "'none'}", "default='mean'", "collection", "{'population'", "'sample'}", "'max'}",
        "{None", "'mean'", "'weights'}", "{'lrt'", "'fo'", "'rad'}",
        "TrajectoryMetadata", "rulforge.data.trajectory_metadata.TrajectoryMetadata",
        "rulforge.data.TrajectoryMetadata",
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
    if module in {"torch.nn.modules.linear", "torch.nn.modules.loss"}:
        fields = {
            "Linear": ("Apply an affine map to the final axis of a feature tensor.", {
                "in_features": ("int", "Width of the input feature axis."),
                "out_features": ("int", "Width of the output feature axis."),
                "bias": ("bool", "Include an additive bias."),
                "device": ("torch.device or None", "Device for the initialized parameters."),
                "dtype": ("torch.dtype or None", "Data type for the initialized parameters."),
            }, None),
            "Linear.forward": ("Project features while keeping all leading axes.", {
                "input": ("torch.Tensor", "Input with in_features values on its final axis."),
            }, ("torch.Tensor", "Projected tensor with out_features values on its final axis.")),
            "Linear.extra_repr": ("Describe the affine layer's dimensions and bias setting.", {},
                                  ("str", "Text included in the module representation.")),
            "Linear.reset_parameters": ("Reinitialize the affine weight and optional bias.", {},
                                         ("None", "The layer's parameters are updated in place.")),
            "BCEWithLogitsLoss": ("Score binary targets directly from logits using a stable log-sum-exp formulation.", {
                "weight": ("torch.Tensor or None", "Optional broadcastable loss weights."),
                "size_average": ("bool or None", "Legacy reduction control."),
                "reduce": ("bool or None", "Legacy control for reducing the loss."),
                "reduction": ("str", "One of ``none``, ``mean`` and ``sum``."),
                "pos_weight": ("torch.Tensor or None", "Broadcastable weight on positive targets."),
            }, None),
            "BCEWithLogitsLoss.forward": ("Compute binary cross-entropy from logits.", {
                "input": ("torch.Tensor", "Unnormalized logits."),
                "target": ("torch.Tensor", "Targets of the same shape with values in [0, 1]."),
            }, ("torch.Tensor", "Loss tensor matching the input shape or a scalar after reduction.")),
        }
        short_name = ".".join(name.split(".")[-(2 if what == "method" else 1):])
        entry = fields.get(short_name)
        if entry is not None:
            summary, descriptions, result = entry
            lines[:] = [summary, ""]
            for parameter in inspect_signature(obj).parameters:
                if parameter in descriptions:
                    kind, description = descriptions[parameter]
                    lines.extend([f":param {parameter}: {description}", f":type {parameter}: {kind}"])
            if result is not None:
                kind, description = result
                lines.extend([f":returns: {description}", f":rtype: {kind}"])


def preserve_constructor_annotations(app, what, name, obj, options, signature, return_annotation):
    """Keep declared annotations when older Python adds implicit Optional."""
    if what != "class" or signature is None:
        return None
    from torch import nn

    if obj.__module__.startswith("rulforge.") and obj.__init__ in (object.__init__, nn.Module.__init__):
        return "()", return_annotation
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
    (output / "source-commit.txt").write_text(source_revision + "\n", encoding="utf-8")
    (output / "build-metadata.json").write_text(
        json.dumps(dict(source_sha=source_revision, version=release, edition=edition), indent=2) + "\n",
        encoding="utf-8",
    )


def refresh_sidebar(app, env, added, changed, removed):
    """Refresh the shared navigation when its document inventory changes."""
    if added or removed:
        return env.found_docs - removed
    return ()


def page_metadata(app, pagename, templatename, context, doctree):
    """Keep one viewport and supply a description for source pages."""
    metatags = re.sub(
        r'<meta name="viewport"[^>]*>', "", context.get("metatags", ""))
    if doctree is not None and 'name="description"' not in metatags:
        title = next(doctree.findall(nodes.title), None)
        if title is not None:
            paragraphs = (node.astext() for node in doctree.findall(nodes.paragraph)
                          if isinstance(node.parent, nodes.section))
            summary = next((value for value in paragraphs if len(value) >= 35), "")
            description = " ".join((title.astext() + " — " + summary).split()) if summary else title.astext()
            if len(description) > 160:
                description = description[:157].rsplit(" ", 1)[0] + "…"
            metatags += '<meta name="description" content="{}" />\n'.format(escape(description))
    if source_revision:
        metatags += '<meta name="rulforge-source-revision" content="{}" />\n'.format(escape(source_revision))
    context["metatags"] = metatags


def setup(app):
    if html_theme == "lumina":
        # Lumina 2.19 registers sitemap handlers even with SEO disabled.
        # This site has no sitemap, and those handlers open an IPC server.
        app.setup_extension("sphinx_lumina_theme")
        for event in ("builder-inited", "html-page-context", "build-finished"):
            for listener in tuple(app.events.listeners[event]):
                if listener.handler.__module__ == "sphinx_sitemap":
                    app.disconnect(listener.id)
    app.connect("html-page-context", page_metadata, priority=900)
    app.connect("autodoc-process-docstring", format_docstrings, priority=400)
    app.connect("autodoc-process-signature", preserve_constructor_annotations)
    app.connect("missing-reference", resolve_annotation)
    app.connect("env-get-outdated", refresh_sidebar)
    app.connect("build-finished", prune_html)
