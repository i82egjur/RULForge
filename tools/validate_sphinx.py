"""Execute the documented examples and audit local links in a built HTML tree."""
import argparse
import functools
import json
import re
import textwrap
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from unittest.mock import patch

import numpy as np
import torch

from rulforge import (
    available_architectures, available_losses, available_methods, available_metrics,
    available_models, available_pretraining_losses, available_regression_losses,
    available_training_protocols, component_catalog, experiment, load_config, model_catalog,
)
from rulforge.data import SensorPartitions
from rulforge.trainers.strategies.fine_tuning import FINE_TUNING

from .sphinx_catalog import DOCS, ROOT
from .sphinx_notes import FACTORY_CLASSES


def python_blocks(path):
    text = path.read_text(encoding="utf-8")
    return [textwrap.dedent(block) for block in re.findall(
        r"^\.\. code-block:: python\n\n((?:(?: +[^\n]*\n)|\n)+)", text, re.M)]


def execute(path, scope):
    blocks = python_blocks(path)
    for index, source in enumerate(blocks, 1):
        exec(compile(source, "{} (block {})".format(path, index), "exec"), scope)
    return len(blocks)


def validate_architecture_examples(catalog):
    counts = {}
    for role in ("encoder", "regressor", "decoder"):
        name = role + "s"
        path = DOCS / "architectures" / (name + ".rst")
        sources = "\n".join(python_blocks(path))
        calls = re.findall(r"component = build_{}\(\s*'([^']+)'".format(role), sources)
        assert len(calls) == len(catalog[name]) and set(calls) == set(catalog[name]), role
        for source in python_blocks(path):
            selected = re.findall(r"component = build_{}\(\s*'([^']+)'".format(role), source)
            assert selected, source
            # Every constructor result is checked, including the two MLP selectors
            # whose examples share a documentation block.
            namespace = {}
            for statement, identifier in zip(re.split(r"\n\n(?=from rulforge)", source), selected):
                exec(compile(statement, str(path), "exec"), namespace)
                module = namespace["component"]
                fallback = catalog[name][identifier]["implementation"].rsplit(".", 1)[-1]
                expected = next((cls for cls, ids in FACTORY_CLASSES[role].items() if identifier in ids), fallback)
                assert type(module).__name__ == expected.rsplit(".", 1)[-1], identifier
                assert isinstance(module, torch.nn.Module) and list(module.parameters()), identifier
        counts[name] = len(calls)
    return counts


def validate_loss_examples():
    blocks = python_blocks(DOCS / "losses/objectives.rst")
    observed, namespace = [], {}
    exec(blocks[0], namespace)
    for block in blocks[1:]:
        name = re.search(r"build_loss\(\s*'([^']+)'", block)[1]
        exec(block, namespace)
        value = namespace["value"]
        assert value.numel() == 1 and torch.isfinite(value).all().item(), name
        observed.append(name)
    assert len(observed) == len(available_losses()) and set(observed) == set(available_losses())
    return len(observed)


def model_partitions(dataset, protocol):
    graph = protocol == "graph_regression"
    length, channels = (30, 18) if dataset == "NCMAPSS" else (50, 14) if graph else (30, 14)
    rng = np.random.RandomState(17)

    def split(lengths, ends):
        return ([rng.normal(size=(n, length, channels)).astype(np.float32) for n in lengths],
                [np.arange(n + end - 1, end - 1, -1, dtype=np.float32) for n, end in zip(lengths, ends)])

    ends = (1, 0, 4, 5) if protocol == "anchor_pair_refinement" else (1, 0, 1, 0)
    train = split((3, 4) if graph else (10, 11, 12, 13), ends)
    lengths = (2, 3) if graph else (10, 11)
    val, test = split(lengths, (1, 0)), split(lengths, (4, 5))
    if protocol == "health_indicator_reconstruction":
        test = test[0], [y[-1:] for y in test[1]]
    return SensorPartitions(train, val, test, dataset=dataset)


def bounded_experiment(entry, dataset, data):
    config = entry["default_config"]
    overrides = {key: 1 for key in ("epochs", "pretrain_epochs", "teacher_epochs") if key in config}
    overrides["batch_size"] = 8
    if entry["protocol"] == "graph_regression":
        overrides["graph_batch_size"] = 2
    if dataset == "NCMAPSS":
        overrides["inference"] = {"draws": 2, "predictive_samples": 3}
        if "ensemble" in config:
            overrides["ensemble"] = {"size": 2}
        if "elbo" in entry["losses"]:
            overrides["bayesrul"] = {"posterior": {"pretrain_epochs": 1}}

    @functools.wraps(experiment)
    def run(selector, requested_dataset, *, device, partitions=None):
        assert selector == entry["selector"] and requested_dataset == dataset
        return experiment(selector, dataset, device=device, overrides=overrides,
                          partitions=data if partitions is None else partitions)

    return run


def validate_model_examples(models):
    results = {}
    for family, meta in models.items():
        path = DOCS / "catalogs" / "models" / (family + ".rst")
        snippets = python_blocks(path)
        assert len(snippets) == len(meta["variants"]), family
        for entry, snippet in zip(meta["variants"].values(), snippets):
            selector, dataset = entry["selector"], entry["default_dataset"]
            data = model_partitions(dataset, entry["protocol"])
            with patch("rulforge.experiment", bounded_experiment(entry, dataset, data)), patch(
                "rulforge.data.load_partitions", return_value=data
            ):
                namespace = {}
                exec(compile(snippet, str(path), "exec"), namespace)
            forecast = namespace["forecast"]
            assert len(forecast["y_true"]) and np.isfinite(forecast["y_true"]).all(), selector
            if "y_pred" in forecast:
                assert np.isfinite(forecast["y_pred"]).all(), selector
            if "distribution" in forecast:
                parameters = forecast["distribution"].copy()
                parameters.pop("kind")
                assert all(np.isfinite(value).all() for value in parameters.values()), selector
            result = namespace["run"].evaluate(prediction=forecast, metrics=["rmse"])
            assert result["metrics"]["deterministic"]["rmse"]["status"] == "ok", (selector, result)
            results[selector] = {"status": "passed", "dataset_geometry": dataset,
                                 "observations": len(forecast["y_true"]),
                                 "prediction_format": forecast.get("distribution", {}).get("kind", "point")}
            print("Model example passed:", selector, flush=True)
    return results


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.anchors, self.links, self.toc = set(), [], []
        self.math, self.mathjax = 0, False
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attributes):
        attr = dict(attributes)
        if "id" in attr:
            self.anchors.add(attr["id"])
        if "href" in attr:
            self.links.append(attr["href"])
            if "internal" in attr.get("class", "").split():
                self.toc.append(attr["href"])
        self.math += "math" in attr.get("class", "").split()
        self.mathjax |= tag == "script" and "mathjax" in attr.get("src", "").lower()


def has_label(pages, page, label):
    # Docutils normalizes underscores and other punctuation in HTML IDs.
    anchor = re.sub(r"[^a-z0-9]+", "-", label.lower())
    assert anchor in pages[page].anchors, (page, anchor)
    return page + "#" + anchor


def validate_html(html, catalog, models):
    pages = {path.relative_to(html).as_posix(): Page(path) for path in html.rglob("*.html")}
    sections = ["getting-started.html", "architectures/index.html", "losses/index.html", "training/index.html",
                "catalogs/models.html", "data.html", "evaluation.html", "api.html"]
    links = pages["index.html"].toc
    positions = [links.index(name) for name in sections]
    assert positions == sorted(positions), positions
    checked_links = 0
    for name, page in pages.items():
        origin = html / name
        for url in page.links:
            path = urlsplit(url)
            if path.scheme or path.netloc:
                continue
            destination = (origin.parent / unquote(path.path)).resolve() if path.path else origin
            assert destination.exists(), (name, url)
            if destination.is_file() and path.fragment and destination.suffix == ".html":
                assert unquote(path.fragment) in pages[destination.relative_to(html).as_posix()].anchors, (name, url)
            checked_links += 1

    for equation_page, minimum in (("losses/objectives.html", len(available_losses())), ("training/uncertainty.html", 1)):
        assert pages[equation_page].math >= minimum and pages[equation_page].mathjax, equation_page

    coverage = {}
    for category in catalog:
        if category in ("encoders", "regressors", "decoders"):
            page, prefix = "architectures/" + category + ".html", category[:-1]
        elif category.endswith("_losses"):
            page, prefix = "losses/objectives.html", "loss"
            subset = "losses/" + category.split("_", 1)[0] + ".html"
            for name in catalog[category]:
                assert has_label(pages, page, prefix + "-" + name).split("/", 1)[1] in pages[subset].links
        elif category == "training_protocols":
            page, prefix = "training/protocols.html", "protocol"
        else:
            page, prefix = "evaluation.html", "metric"
        coverage[category] = {name: has_label(pages, page, prefix + "-" + name) for name in catalog[category]}

    family_links = {}
    index = (html / "catalogs/models.html").read_text(encoding="utf-8")
    hidden = sorted(set(available_methods(include_hidden=True)) - set(available_methods()))
    for name in hidden:
        assert not re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", index), name
    for family, info in models.items():
        page = "catalogs/models/{}.html".format(family)
        family_links[family] = {}
        for entry in info["variants"].values():
            selector = entry["selector"]
            family_links[family][selector] = has_label(pages, page, "model-" + selector)
            assert family_links[family][selector][len("catalogs/"):] in pages["catalogs/models.html"].links
            # Validate the emitted full defaults, independently of the table renderer.
            source = (DOCS / page.replace(".html", ".rst")).read_text(encoding="utf-8")
            blobs = re.findall(r"^\.\. code-block:: json\n\n((?: +[^\n]*\n)+)", source, re.M)
            index_of_variant = list(info["variants"].values()).index(entry)
            assert json.loads(textwrap.dedent(blobs[index_of_variant])) == load_config(
                selector, entry["default_dataset"]), selector
    policies = {key: has_label(pages, "training/fine-tuning.html", "policy-" + key) for key in FINE_TUNING}
    auxiliaries = {key: has_label(pages, "architectures/auxiliary.html", "auxiliary-" + key)
                   for key in available_architectures("auxiliary")}
    assemblies = {key: has_label(pages, "implementations.html", "assembly-" + key)
                  for key in available_architectures("model")}
    return dict(components=coverage, fine_tuning=policies, auxiliary_architectures=auxiliaries,
                model_architectures=assemblies, models=family_links, excluded_presets=hidden, navigation=sections,
                rendered_html={"pages": len(pages), "local_links_checked": checked_links,
                               "math_nodes": sum(page.math for page in pages.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/sphinx_catalog_coverage.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    catalog, models = component_catalog(), model_catalog()
    discoveries = dict(encoders=available_architectures("encoder"), regressors=available_architectures("regressor"),
                       decoders=available_architectures("decoder"), pretraining_losses=available_pretraining_losses(),
                       regression_losses=available_regression_losses(), training_protocols=available_training_protocols(),
                       evaluation_metrics=available_metrics())
    assert set(catalog) == set(discoveries) and set(models) == set(available_models())
    for key, identifiers in discoveries.items():
        assert set(identifiers) == set(catalog[key]), key
    report = validate_html(args.html.resolve(), catalog, models)
    report["counts"] = {key: len(identifiers) for key, identifiers in report["components"].items()}
    report["counts"].update(unique_losses=len(available_losses()), model_families=len(models),
                            public_configurations=sum(len(item["variants"]) for item in models.values()),
                            fine_tuning_policies=len(FINE_TUNING))
    report["examples"] = {
        "getting_started": execute(DOCS / "getting-started.rst", {}),
        "data": execute(DOCS / "data.rst", {}),
        "evaluation": execute(DOCS / "evaluation.rst", {}),
        "architecture_constructors": validate_architecture_examples(catalog),
        "loss_calls": validate_loss_examples(),
        "model_fit_predict_evaluate": validate_model_examples(models),
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Catalog coverage and all documented examples passed.")


if __name__ == "__main__":
    main()
