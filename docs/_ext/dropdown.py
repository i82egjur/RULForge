"""Render reStructuredText content as a native HTML disclosure."""
from docutils import nodes
from docutils.parsers.rst import Directive


class Disclosure(nodes.General, nodes.Element):
    """Content with a short disclosure label."""


class Dropdown(Directive):
    has_content = True
    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        node = Disclosure()
        node["summary"] = self.arguments[0]
        self.state.nested_parse(self.content, self.content_offset, node)
        return [node]


def visit_html(self, node):
    self.body.append('<details class="catalog-dropdown"><summary>'
                     + self.encode(node["summary"]) + "</summary>")


def depart_html(self, node):
    self.body.append("</details>")



def setup(app):
    app.add_directive("dropdown", Dropdown)
    app.add_node(Disclosure, html=(visit_html, depart_html))
    return {"parallel_read_safe": True, "parallel_write_safe": True}
