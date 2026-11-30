"""Render the source-tree snapshot from the documentation generator's inventory."""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from inspect import getsourcelines, signature
from platform import python_version
from subprocess import check_output

import torch

from rulforge import models
from rulforge.learning.protocols import PROTOCOLS


ARCHITECTURE_SELECTIONS = {
    "recurrent_projection": "CNLSTM",
    "inception_time": "InceptionTime",
    "multiview_cnn": "MVCNN",
}

ARCHITECTURES = {"encoder", "decoder", "regressor", "projector", "reconstruction module"}

FAMILY_TITLES = {
    "direct_regression": "Direct regression",
    "graph": "Graph-based direct regression",
    "bayesian": "Bayesian and Gaussian regression",
    "contrastive": "Contrastive, temporal-pair and Siamese learning",
    "reconstruction": "Reconstruction-based learning",
    "variational": "Variational representation learning",
    "temporal": "Latent dynamics",
    "energy_based": "Energy-based pretraining",
    "adversarial": "Adversarial learning",
    "distillation": "Pseudo-labelling and distillation",
    "health_indicator": "Health-indicator similarity",
    "survival": "Survival analysis",
}

# Descriptions for modules with no module or top-level definition docstring.
MODULE_DESCRIPTIONS = {
    "architectures/components/convolution_geometry.py": "Compute padding and length for temporal convolutions.",
    "architectures/components/dense_layers.py": "Assemble ordered affine, activation and dropout layers.",
    "architectures/encoders/convolutional/inception_time/inception_residual.py": "Implement the InceptionTime residual projection.",
    "architectures/projector/sequence_kinds.py": "List temporal representation kinds accepted by sequence projectors.",
    "data/sampling/registry.py": "Choose the trajectory sampling and batch preparation path.",
    "data/trajectory_windows.py": "Window raw trajectories and align labels at window endpoints.",
    "learning/plans/paired_reconstruction.py": "Create paired CNN pretraining and supervised transfer stages.",
    "losses/pretraining/composite.py": "Combine weighted objectives over selected subsets of a batch.",
    "losses/pretraining/dynamics.py": "Score Koopman observable consistency.",
    "losses/pretraining/energy.py": "Compute the contrastive-divergence objective for RBM pretraining.",
    "losses/regression/evidential.py": "Score Normal–Inverse-Gamma predictions with an evidence penalty.",
}


def component_slots(cls):
    """Read the architecture injection points from a model constructor."""
    roles = {"autoencoder", "encoder", "decoder", "projector", "regressor",
             "teacher_encoder", "teacher_regressor", "observable_projector"}
    return tuple(name for name in signature(cls).parameters if name in roles)


def sentence(description):
    """Extract a short summary from the first paragraph of a docstring."""
    return " ".join(description.strip().split("\n\n", 1)[0].split()).split(". ", 1)[0].rstrip(".") + "."


def package_tree(root, files, definitions):
    """Show each source once, using its module or defining object's docstring."""
    directories = defaultdict(list)
    for file in files:
        directories[file.parent].append(file)
        for parent in file.parents:
            if parent == root:
                break
            if parent not in directories[parent.parent]:
                directories[parent.parent].append(parent)

    def description(file):
        relative = file.relative_to(root).as_posix()
        node = definitions[file]
        doc = ast.get_docstring(node)
        if doc:
            return sentence(doc)
        if relative in MODULE_DESCRIPTIONS:
            return MODULE_DESCRIPTIONS[relative]
        for item in node.body:
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(item)
                if doc:
                    return sentence(doc)
        raise ValueError(f"Missing source tree description for {relative}")

    def branches(parent, indent=""):
        children = sorted(directories[parent], key=lambda path: (path.is_file(), path.name))
        for index, path in enumerate(children):
            last = index == len(children) - 1
            prefix = indent + ("└── " if last else "├── ")
            if path in definitions:
                yield prefix + path.name + " — " + description(path)
            else:
                init = path / "__init__.py"
                summary = description(init) if init in definitions else "Python source modules."
                yield prefix + path.name + "/ — " + summary
                yield from branches(path, indent + ("    " if last else "│   "))

    return "\n".join(["rulforge/ — " + description(root / "__init__.py"), *branches(root)])


def model_rows(families):
    groups = defaultdict(list)
    consumers = defaultdict(set)
    for slug, family in families.items():
        default = family["variants"][family["default_variant"]]
        cls = getattr(models, default["class_name"])
        classification = ("graph" if default["protocol"] == "graph_regression" else
                          "bayesian" if cls is models.BayesRUL else default["methodology"])
        for variant in family["variants"].values():
            for choice in variant["losses"].values():
                key = choice if isinstance(choice, str) else choice["name"]
                consumers[key].add(cls.__name__)
        groups[classification].append((cls, slug, default))
    return groups, consumers


def loss_table(by_kind, groups, consumers):
    lines = ["| Canonical loss | Source | Mathematical family and configurations | Principal estimator consumers |",
             "| --- | --- | --- | --- |"]
    for row in sorted(by_kind["loss"], key=lambda row: row["public_name"].lower()):
        ids = row["notes"].partition(": ")[2].split(", ")
        settings = []
        for key in ids:
            entry = groups[key]
            options = ", ".join(entry["parameters"])
            defaults = ", ".join(f"{name}={value!r}" for name, value in entry["configuration"].items())
            detail = f" (`{options}`)" if options else ""
            if defaults:
                detail += f" defaults `{defaults}`"
            settings.append(f"`{key}`{detail}")
        used = sorted(set().union(*(consumers[key] for key in ids)))
        names = ", ".join(f"`{name}`" for name in used) if used else "Standalone objective"
        family = ", ".join(dict.fromkeys(groups[key]["group"].replace("_", " ") for key in ids))
        source = row["source_file"]
        link = f"[`{source}`]({source})" if source.startswith("rulforge/") else "PyTorch `torch.nn`"
        page = "docs/" + row["documentation_page"].replace(".html", ".rst")
        lines.append(f"| [`{row['public_name']}`]({page}) | {link} | {family}. {', '.join(settings)} | {names} |")
    return lines


def code_structure(repo, rows, families, components):
    """Describe the working tree and render source-derived inventories and counts."""
    root = repo / "rulforge"
    files = sorted(path for path in root.rglob("*.py")
                   if not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts))
    definition_trees, physical_lines = {}, 0
    digest = sha256()
    for file in files:
        raw = file.read_bytes()
        name = file.relative_to(repo).as_posix()
        digest.update(name.encode("utf-8") + b"\0" + raw + b"\0")
        definition_trees[file] = ast.parse(raw, filename=name)
        physical_lines += len(raw.splitlines())
    counts = Counter(row["component_type"] for row in rows)
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[row["component_type"]].append(row)
    groups, consumers = model_rows(families)
    objective_groups = dict(components["pretraining_losses"], **components["regression_losses"])
    commit = check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    modified = bool(check_output(["git", "status", "--porcelain"], cwd=repo))
    documentation = (repo / "docs" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    class_count = sum(isinstance(node, ast.ClassDef) for tree in definition_trees.values() for node in ast.walk(tree))
    package_count = sum(path.name == "__init__.py" for path in files)
    architecture_count = sum(counts[kind] for kind in ARCHITECTURES)
    active_protocols = {row["public_name"] for row in by_kind["protocol"]}
    internal_protocols = set(PROTOCOLS) - active_protocols

    lines = [
        "# RULForge code structure",
        "",
        "## Architectural overview",
        "",
        "RULForge estimates remaining useful life (RUL) from ordered sensor windows or trajectories. "
        "The `rulforge.models` façade exports estimator classes with `fit`, `predict` and checkpoint methods. "
        "Most estimators resolve geometry, preprocessing and their network at fit time. The survival estimators "
        "use their own fitted wrapper and event-time trainer.",
        "",
        "`architectures` contains reusable encoders, projectors, decoders, readouts and layer utilities. "
        "`models` owns method-specific networks and assemblies, including the shared graph backbones and graph layers. "
        "`configs` supplies the JSON-backed defaults for preset-based estimators. `data` aligns windows, targets "
        "and censoring, then constructs method-specific batches. `core` supplies numerical, device and seed helpers.",
        "",
        "`learning` defines which stages, objectives and transfers each method uses. `training` executes those stages, "
        "handles optimization and checkpointing, and owns the adversarial and survival loops. `losses` provides "
        "differentiable mathematical objectives. `inference` runs fitted networks, converts forecasts to original "
        "units and constructs distributions or reference-based forecasts. `evaluation` scores aligned observations, "
        "predictions and representations using its own metric contracts.",
        "",
        "## Complete package tree",
        "",
        "```text", package_tree(root, files, definition_trees), "```",
        "",
        "## Methods",
        "",
        "The component column lists constructor injection points. Rows with an integrated architecture expose "
        "model-specific scalar settings. Point forecasts are per eligible window unless the row indicates "
        "trajectory matching or terminal sequence prediction. See the canonical pages for input layout, "
        "fitting options, defaults and executable examples.",
        "",
    ]
    for family, title in FAMILY_TITLES.items():
        if family not in groups:
            continue
        lines.extend((f"### {title}", "",
                      "| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |",
                      "| --- | --- | --- | --- | --- | --- |"))
        for cls, slug, default in sorted(groups[family], key=lambda item: item[0].__name__.lower()):
            name = cls.__name__
            source = default["class_module"].replace(".", "/") + ".py"
            source_line = getsourcelines(cls)[1]
            slots = ", ".join(f"`{slot}`" for slot in component_slots(cls)) or "Integrated"
            protocol = default["protocol"]
            stages = " → ".join(PROTOCOLS[protocol].stages)
            training = f"[{stages}](docs/training/protocols/{protocol}.rst)"
            if default["fine_tuning"] != "joint":
                training += f", `{default['fine_tuning']}`"
            prediction = default["prediction"]
            if cls is models.BayesRUL:
                variants = families[slug]["variants"]
                prediction = " or ".join(dict.fromkeys(v["prediction"] for v in variants.values()))
            lines.append(f"| [`{name}`](docs/catalogs/models/{slug}.rst) | [`{source}:{source_line}`]({source}#L{source_line}) | "
                         f"`rulforge.models.{name}` | {slots} | {training} | {prediction} |")
        lines.append("")
    lines.extend((
        "## Components", "",
        "Shared architectural components are grouped by the contracts they implement. Encoders produce latent "
        "features or recurrent states. Projectors adapt type, layout and width. Regressors return point, Gaussian, "
        "evidential or event-time parameters. Decoders reconstruct signals, generate feature windows or perform "
        "attention-based sequence decoding. `GaussianNet` serves both the head and decoder roles. "
        "The reconstruction namespace also exports sensor autoencoder modules for the similarity method.", "",
    ))
    for kind in ("encoder", "decoder", "regressor", "projector", "reconstruction module"):
        contents = ", ".join(f"[`{row['public_name']}`](docs/{row['documentation_page'][:-5]}.rst)"
                             for row in sorted(by_kind[kind], key=lambda row: row["public_name"].lower()))
        lines.append(f"- **{kind.capitalize()} ({counts[kind]})**. {contents}.")
    lines.extend((
        "",
        "Reusable internal layers include convolution geometry, dense layer assembly, initialization, attention, "
        "GELU, Flipout and layout adapters. The method packages own the GAN discriminator and network, "
        "BayesRUL weight posteriors, distillation teacher/student assembly, sequential VAE state branches and "
        "Koopman operators. Graph message passing and node pooling are shared inside the graph family. "
        "The CNLSTM, InceptionTime and MVCNN encoder selection names resolve integrated stacks. The "
        "linear and masked linear readouts reuse the same affine operation as the linear projector.",
        "",
        "## Losses",
        "",
        "A row counts one implementation. Several constructor flag combinations or named objective settings can "
        "select the same implementation. Consumers are derived from the estimator defaults and all BayesRUL "
        "variants, including validation objectives. Standalone objectives remain available as callable losses. "
        "PyTorch's BCE-with-logits is used directly for domain classification.",
        "",
        *loss_table(by_kind, objective_groups, consumers),
        "",
        "## Execution flow",
        "",
        "```mermaid",
        "flowchart LR",
        "  A[External windows or trajectories] --> B[Construct estimator and call fit]",
        "  B --> C[Align windows, labels and metadata]",
        "  C --> D[Direct or joint objective]",
        "  C --> E[Representation or teacher stage]",
        "  C --> F[Event-time survival trainer]",
        "  E --> G[Transfer, refine or fit the RUL readout]",
        "  D --> H[Predict with fitted state]",
        "  G --> H",
        "  F --> H",
        "  H --> I[Compare with aligned observations through Evaluator]",
        "```",
        "",
        "Direct regression fits a point readout and its feature pipeline jointly. Some variational methods fit "
        "latent and prediction objectives together. CVAE transfers and freezes its labelled encoder before the "
        "point stage. CNN pretraining methods transfer weights or reuse the fitted representation. CBHRL fits "
        "a separate head after contrastive training. StatisticalPseudoLabels fits a teacher before student "
        "distillation. GAN training alternates active networks. KIDM fits its least-squares readout from labelled "
        "reference observables, and Similarity retains reference health trajectories for matching. Survival "
        "methods use durations, event indicators and model-specific likelihoods, with cohort-aware prediction "
        "and censoring-aware evaluation.",
        "",
        "### Training strategies",
        "",
        f"The public estimators use {len(active_protocols)} learning protocols and share "
        f"{counts['training policy']} documented parameter-selection or optimization classes. "
        "The protocol registry also contains internal plan implementations with no current public estimator "
        "using them: " + ", ".join(f"`{key}`" for key in sorted(internal_protocols)) + ".",
        "",
        "- Parameter selection: " + ", ".join(f"`{row['public_name']}`" for row in by_kind["training policy"]
                                                 if "/parameter-selection/" in row["documentation_page"]) + ".",
        "- Optimizer updates: " + ", ".join(f"`{row['public_name']}`" for row in by_kind["training policy"]
                                              if "/optimization/" in row["documentation_page"]) + ".",
        "",
        "### Evaluation metrics",
        "",
    ))
    metrics = defaultdict(list)
    for key, item in components["evaluation_metrics"].items():
        group = "Event-time" if "survival" in item["inputs"] else item["group"].capitalize()
        metrics[group].append(f"[`{key}`](docs/metrics/{key}.rst)")
    lines.extend(f"- **{group}**. {', '.join(keys)}." for group, keys in metrics.items())
    lines.extend((
        "",
        "## External functionality",
        "",
        "- [`benchmarks/datasets/`](benchmarks/datasets) loads benchmark data and applies dataset presets, "
        "splits and censoring. Its readers include C-MAPSS, N-CMAPSS, FEMTO, XJTU-SY and milling datasets.",
        "- [`rul.py`](rul.py), [`tools/`](tools) and the benchmark scripts in [`scripts/`](scripts) "
        "run comparisons, profile feature extraction and check benchmark or reference implementations.",
        "- [`experiments/quantum_rul/`](experiments/quantum_rul) holds experimental benchmark configurations, "
        "research code and results.",
        "- [`docs/getting-started.rst`](docs/getting-started.rst) and the model pages contain user examples. "
        "[`scripts/_documentation_examples.py`](scripts/_documentation_examples.py) supplies generated examples.",
        "- [`scripts/generate_model_catalog.py`](scripts/generate_model_catalog.py) builds the documentation "
        "inventory from the live API and reads maintained scientific text from [`docs/_science/`](docs/_science). "
        "Sphinx builds HTML with [`docs/conf.py`](docs/conf.py). "
        "[`scripts/validate_documentation.py`](scripts/validate_documentation.py) checks examples and the generated site.",
        "- [`tests/`](tests) covers model, architecture, objective, training, input and evaluation behavior. "
        "[`setup.py`](setup.py) installs only the `rulforge` package tree and its declared JSON data.",
        "",
        "## Code statistics",
        "",
        "| Measure | Count | Counting convention |",
        "| --- | ---: | --- |",
        f"| Python source files | {len(files)} | Every `.py` under `rulforge/`, including package initializers. |",
        f"| Packages | {package_count} | Directories with an `__init__.py`, including `rulforge`. |",
        f"| Classes | {class_count} | AST class statements, including private and nested classes. Re-exports, imports and generated types add zero. |",
        f"| Public scientific methods | {counts['model']} | Estimator classes exported by `rulforge.models.__all__`. Constructor variants add zero. |",
        f"| Public architectural components | {architecture_count} | Distinct concrete catalogue classes and explicit reconstruction exports, including PyTorch Linear. Base contracts and selection profiles add zero. |",
        f"| Canonical losses | {counts['loss']} | Distinct documented families across {len(objective_groups)} objective settings, including PyTorch BCE-with-logits. |",
        f"| Training strategies | {counts['training policy']} | {counts['training policy'] - sum('/optimization/' in row['documentation_page'] for row in by_kind['training policy'])} parameter-selection and {sum('/optimization/' in row['documentation_page'] for row in by_kind['training policy'])} optimizer update classes. |",
        f"| Learning protocols | {len(active_protocols)} | Distinct protocols used by public estimators, out of {len(PROTOCOLS)} implemented. |",
        f"| Evaluation metrics | {counts['metric']} | Names accepted by the evaluation registry. |",
        f"| Python source lines | {physical_lines} | Physical lines in the Python files above, including docstrings, comments and blanks. |",
        "",
        "## Reproducibility",
        "",
        f"- Generation date (UTC) **{datetime.now(timezone.utc).date().isoformat()}**.",
        f"- Git HEAD `{commit}`. The working tree was {'modified' if modified else 'clean'} at generation.",
        f"- Python source SHA-256 `{digest.hexdigest()}`. Hash input is the sorted repository-relative path, "
        "a NUL byte, the raw file bytes and a trailing NUL byte for each Python file.",
        f"- Generator environment Python `{python_version()}`, PyTorch `{torch.__version__}`.",
        f"- HTML toolchain declared by [`docs/requirements.txt`](docs/requirements.txt) "
        f"{', '.join(f'`{item}`' for item in documentation if item)}. Lumina is the default theme.",
        "- Regenerate with `python scripts/generate_model_catalog.py` and build from `docs/` using `python -m sphinx`.",
    ))
    return "\n".join(lines)
