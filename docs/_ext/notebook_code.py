"""Render executable cells from a local notebook using Sphinx code blocks."""

import json
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective


class NotebookCode(SphinxDirective):
    required_arguments = 1

    def run(self):
        relative, filename = self.env.relfn2path(self.arguments[0])
        self.env.note_dependency(relative)
        notebook = json.loads(Path(filename).read_text(encoding="utf-8"))
        blocks = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                code = nodes.literal_block(source, source)
                code["language"] = "python"
                blocks.append(code)
        return blocks


def setup(app):
    app.add_directive("notebook-code", NotebookCode)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
