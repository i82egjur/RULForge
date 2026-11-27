"""Sphinx settings for the in-repository RULForge documentation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "RULForge"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
]
exclude_patterns = ["_build"]
html_theme = "alabaster"
html_theme_options = {
    "fixed_sidebar": True,
    "page_width": "1180px",
    "sidebar_includehidden": False,
    "show_relbar_bottom": True,
}
html_sidebars = {"**": ["about.html", "navigation.html", "searchbox.html"]}
html_static_path = ["_static"]
html_css_files = ["catalog.css"]
highlight_language = "python"

# Sphinx 5.3 uses one back-reference namespace per source module.
# Keep source links on the defining API objects when the facade re-exports them.
viewcode_follow_imported_members = False
