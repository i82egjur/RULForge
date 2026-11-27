"""Generate Sphinx catalogs from the live RULForge catalogs.

Run from the checkout root with python -m tools.sphinx_catalog.
"""
import json
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path

from rulforge import available_architectures, available_methods, component_catalog, load_config, model_catalog
from rulforge.architectures.registry import AUXILIARIES, _constructor
from rulforge.losses import stage_group, stage_options
from rulforge.models._modular import GAUSSIAN, POINT
from rulforge.models._networks import GRAPH_MODELS, MODELS

from . import sphinx_notes as notes
from .modular_catalog import _cell, _table


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ROLE_PATH = {"encoder": "encoders", "regressor": "regressors", "decoder": "decoders"}


def title(text, char="="):
    return "{}\n{}\n\n".format(text, char * len(text))


def target(label):
    return ".. _{}:\n\n".format(label)


def link(label, text):
    return ":ref:`{} <{}>`".format(text, label)


def code(value):
    return "``{}``".format(_cell(value))


def block(source, language="python"):
    return ".. code-block:: {}\n\n{}\n\n".format(
        language, "\n".join("   " + line if line else "" for line in source.splitlines()))


def fields(**values):
    return "".join(":{}: {}\n".format(key.replace("_", " "), value)
                   for key, value in values.items() if value) + "\n"


def write(path, source):
    path = DOCS / (path + ".rst")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source.rstrip() + "\n", encoding="utf-8")


def call(name, identifier, settings):
    args = ["{!r}".format(identifier)] + [
        "{}={!r}".format(key, val) for key, val in settings.items()]
    one_line = "{}({})".format(name, ", ".join(args))
    if len(one_line) <= 78:
        return one_line
    return "{}(\n    {},\n)".format(name, ",\n    ".join(args))


def scientific(key):
    return link("reference-" + key, key.replace("-", " ").capitalize()) if key else "Local construction or standard operation. A specific reference is unassigned."


def selected_name(value):
    return value.get("name") if isinstance(value, dict) else value


def protocol_links(names):
    return ", ".join(link("protocol-" + name, name) for name in sorted(names))


def architecture_groups(role):
    return getattr(notes, ROLE_PATH[role].upper())


def arch_ids(role, identifier):
    return ("mlp", "mlp_vector") if role == "regressor" and identifier == "mlp" else (identifier,)


def construction(role, identifier, options):
    method = notes.ENCODER_EXAMPLES.get(identifier) if role == "encoder" else None
    kwargs = dict(options)
    if method:
        config = load_config(method)
        kwargs = dict(config["architecture"], input_shape=(8, 4))
        if method == "MVCNN":
            kwargs.pop("dropout")
        spec = config["architectures"]["encoder"]
        if isinstance(spec, dict):
            kwargs.update(spec["hyperparameters"])
    elif role == "regressor" or (role == "encoder" and not kwargs):
        kwargs.setdefault("input_dim", 4)
    builder = "build_" + role
    return "from rulforge.architectures import {}\n\ncomponent = {}".format(
        builder, call(builder, identifier, kwargs))


def geometry(role, entry):
    if role == "encoder":
        identifier = entry["id"]
        corrections = {
            "convolutional": ("Sensor windows (B, C, T) in direct calls", entry["output"]),
            "convolutional_rbm": ("Sensor windows (B, T, C)", "(B, filters, T - 2)"),
            "cvae_features": ("Sensor windows (B, T, C)", "Two (B, T, latent_dim) tensors, mean and log variance"),
            "corrected_cvae": ("Sensor windows (B, T, C)", "Two (B, T, latent_dim) tensors, mean and log variance"),
            "sam_bigru": (entry["sensor_input"], "Two (B, T, hidden_dim) sequences"),
        }
        return corrections.get(identifier, (entry["sensor_input"], entry["output"]))
    if role == "regressor":
        return entry["required_dimensions"], entry["output"]
    dimensions = {"vector": "(B, D)", "sequence": "(B, T, D)",
                  "masked_sequence": "(B, T, D) with optional (B, T) mask",
                  "lstm_state": "Decoder input (B, steps, C), encoder sequence (B, T, D) and two (layers, B, D) states",
                  "conditional_noise": "(B, noise_dim) plus RUL (B,) or (B, 1)"}
    return dimensions[entry["input"]], entry["output"]


def architecture_protocols(role, entry, variants):
    identifier = entry["id"]
    slots = (role, "label_encoder", "unlabelled_encoder") if role == "encoder" else (
        (role, "scale_regressor", "ranking_head") if role == "regressor" else (role,))
    result = {m["protocol"] for m in variants if any(
        selected_name(m.get(key, m["auxiliary"].get(key))) == identifier for key in slots)}
    if role == "encoder" and entry["representation"] == "vector" and identifier != "convolutional":
        result.update(("supervised", "window_reconstruction"))
    if role == "regressor" and entry["input"] == "vector" and entry["prediction_kind"] in POINT + GAUSSIAN:
        result.update(("supervised", "window_reconstruction"))
    if role == "decoder" and entry["modular"]:
        result.add("window_reconstruction")
    result.update({
        ("regressor", "gaussian_linear"): {"diffusion_pretraining"},
        ("regressor", "evidential"): {"adversarial_censoring"},
        ("encoder", "diffusion_lstm"): {"diffusion_pretraining"},
        ("encoder", "ranking_lstm"): {"ordinal_pretraining"},
        ("encoder", "convolutional_rbm"): {"contrastive_divergence"},
    }.get((role, identifier), ()))
    if role == "regressor" and identifier == "bayesian_mlp":
        result.difference_update(("supervised", "window_reconstruction"))
    return result


def parameter_summary(entry):
    path, name = entry["implementation"].rsplit(".", 1)
    constructor = getattr(import_module(path), name)
    params = [item.name for item in signature(constructor).parameters.values()
              if item.kind not in (Parameter.VAR_KEYWORD, Parameter.VAR_POSITIONAL)]
    return ", ".join(code(param) for param in params[:5])


def arch_details(role, entry, catalog):
    identifier = entry["id"]
    accepted, output = geometry(role, entry)
    if role == "encoder":
        kind = entry["representation"]
        downstream = []
        for role_name in ("regressor", "decoder"):
            for key, other in catalog[ROLE_PATH[role_name]].items():
                if kind == other["input"]:
                    downstream.append(link("{}-{}".format(role_name, key), key))
        return fields(Input=accepted, Representation=code(kind) + ". " + output, Mask=entry["mask"],
                      Downstream="Matching raw contracts: " + ", ".join(downstream) + "." if downstream else None,
                      Adaptation=notes.ADAPTERS.get(kind), Distribution=entry["distribution"],
                      Limitations=entry["limitations"] + (" Use a preset with a channel-first adapter, or supply a custom adapted encoder."
                                  if identifier == "convolutional" else ""))
    if role == "regressor":
        return fields(Input=accepted, Prediction=entry["prediction_type"] + ". " + output,
                      Distribution=entry["distribution"], Auxiliary=entry["auxiliary"],
                      Limitation="Use a fixed input width matching the latent features. A standalone call returns the raw head output.")
    inference = {
        "seq2seq_lstm": "Required for the attention-based point forecast.",
        "similarity_attention": "The current predictor calls the full autoencoder to extract health curves. It discards the reconstructed signal but still runs the decoder.",
        "gaussian_mlp": "The separate Gaussian RUL readout is used at inference. The sensor reconstruction branch is training-only.",
    }.get(identifier, "The RUL inference path can run without this decoder.")
    return fields(Input=accepted, Conditioning=entry["auxiliary"], Output=output, Inference=inference)


def architectures(catalog, variants):
    for role, page in ROLE_PATH.items():
        entries = catalog[page]
        groups = architecture_groups(role)
        assert set(entries) == {key for group in groups.values() for name in group for key in arch_ids(role, name)}
        summary, sections = [], []
        for group, descriptions in groups.items():
            sections.append(title(group, "-"))
            for identifier, (description, citation, options) in descriptions.items():
                aliases = arch_ids(role, identifier)
                entry = entries[identifier]
                paths = set().union(*(architecture_protocols(role, entries[key], variants) for key in aliases))
                input_shape, output = geometry(role, entry)
                if identifier == "mlp":
                    output += " or (B,) with the vector selector"
                labels = ", ".join(link(role + "-" + key, key) for key in aliases)
                summary.append((group, labels, input_shape, output, parameter_summary(entry),
                                protocol_links(paths) or "Standalone", scientific(citation) if citation else "—"))
                class_name = next((name for name, group_ids in notes.FACTORY_CLASSES[role].items()
                                   if identifier in group_ids), entry["implementation"].rsplit(".", 1)[-1])
                sections += [*(target(role + "-" + key) for key in aliases), title(" / ".join(aliases), "~"),
                             description + "\n\n", arch_details(role, entry, catalog),
                             fields(Module_class=code(class_name), Implementation=link("impl-" + entry["implementation"], entry["implementation"].rsplit(".", 1)[-1]),
                                    Constructor=code(entry["parameters"]), Protocols=protocol_links(paths) or "Standalone",
                                    Reference=scientific(citation)),
                             "Construction with illustrative dimensions.\n\n",
                             block("\n\n".join(construction(role, key, options) for key in aliases))]
        introduction = {
            "encoder": "Input shapes describe the callable component. Preset wrappers may transpose or extract features before encoding.",
            "regressor": "The head output is in training units. The experiment adapter returns predictions in dataset units. Survival heads are currently absent.",
            "decoder": "Window reconstruction accepts the recurrent and Koopman LSTM decoders. Specialized protocols connect other decoders through their own adapters.",
        }[role]
        sections = [title(page.capitalize()), introduction + "\n\n", _table(
            page.capitalize(), ("Mechanism", "Identifier", "Input", "Output", "Key parameters",
                               "Compatible protocols", "Reference"), summary), "\n"] + sections
        if role == "encoder":
            graph = [m for m in variants if m["protocol"] == "graph_regression"]
            sections.extend([title("Graph-based feature extraction", "-"),
                             "Graph feature extractors are integrated with graph prediction models and are available through the selectors below. Model input after graph preparation is (B, nodes, T). These backbones use the shared graph regression protocol.\n\n",
                             _table("Integrated graph backbones", ("Model", "Implementation", "Regression head"),
                                    ((link("model-" + m["selector"], m["selector"]),
                                      link("impl-" + m["encoder"]["implementation"], m["encoder"]["implementation"].rsplit(".", 1)[-1]),
                                      architecture_value("regressor", m["regressor"])) for m in graph))])
        write("architectures/" + page, "".join(sections))

    assert set(notes.AUXILIARIES) == set(available_architectures("auxiliary"))
    body = [title("Auxiliary components"),
            "These components handle projection, latent dynamics, branch scoring or paired operations inside compatible presets.\n\n"]
    for name, description in notes.AUXILIARIES.items():
        item = _constructor(AUXILIARIES[name][0])
        path = item.__module__ + "." + item.__name__
        body += [target("auxiliary-" + name), title(name, "-"), description + " " +
                 link("impl-" + path, item.__name__) + ".\n\n"]
    write("architectures/auxiliary", "".join(body))


def objective_snippet(name):
    _, operands, settings, _ = notes.LOSSES[name]
    return "criterion = {}\nvalue = criterion({})".format(call("build_loss", name, settings), operands)


def losses(catalog, variants):
    all_losses = dict(catalog["pretraining_losses"], **catalog["regression_losses"])
    assert set(all_losses) == set(notes.LOSSES)
    for category in ("pretraining", "regression"):
        entries = catalog[category + "_losses"]
        text = [title(category.capitalize() + " losses"),
                _table("Registered objectives", ("Identifier", "Family", "Operands", "Labels"),
                       ((link("loss-" + key, key), notes.LOSSES[key][0],
                         ", ".join(code(op) for op in entry["operands"]), entry["labels"])
                        for key, entry in entries.items()))]
        if category == "regression":
            text.insert(1, "Censor-aware and evidential objectives are available in specialized workflows. The registry has no standalone survival likelihood.\n\n")
        write("losses/" + category, "".join(text))
    text = [title("Objective definitions"),
            "Each example uses these small tensors. The loss factory accepts the listed options. Additional operands are supplied when the criterion is called.\n\n",
            block(notes.LOSS_INPUTS)]
    for group in dict.fromkeys(item[0] for item in notes.LOSSES.values()):
        text.append(title(group, "-"))
        for name, (family, _, _, citation) in notes.LOSSES.items():
            if family != group:
                continue
            entry = all_losses[name]
            used = {m["protocol"] for m in variants if name in {spec["name"] for spec in m["losses"].values()}}
            used.update(notes.LOSS_PROTOCOLS.get(name, ()))
            if stage_group(name) == "point":
                used.update(("supervised", "window_reconstruction"))
            if stage_group(name) == "gaussian":
                used.update(("supervised", "window_reconstruction"))
            reduction = ("Mean across draws of each draw's observation-wise RMSE."
                         if name == "sampled_rmse" else entry["reduction"])
            text += [target("loss-" + name), title(name, "~"),
                     fields(Registry_options=", ".join(code(opt) for opt in entry["parameters"]) or "None",
                            Operands=", ".join(code(op) for op in entry["operands"]),
                            Required_labels=("Observation times and censoring endpoint. Observed RUL is used by a separate supervised term."
                                             if name == "gan_censored" else entry["labels"]),
                            Reduction=reduction, Protocols=protocol_links(used) or "Standalone objective",
                            Reference=scientific(citation)),]
            if notes.LOSS_NOTES.get(name):
                text.append(notes.LOSS_NOTES[name] + "\n\n")
            if name in notes.LOSS_MATH:
                text.append(".. math::\n\n   " + notes.LOSS_MATH[name] + "\n\n")
            if name != "bce_logits":
                obj = resolve(entry["implementation"])
                if isinstance(obj, type):
                    text.append(".. autoclass:: {}\n   :members: forward\n\n".format(entry["implementation"]))
                else:
                    text.append(".. autofunction:: {}\n\n".format(entry["implementation"]))
            text.append(block(objective_snippet(name)))
    write("losses/objectives", "".join(text))


def resolve(path):
    module, name = path.rsplit(".", 1)
    return getattr(import_module(module), name)


def architecture_value(role, value):
    if value is None:
        return "—"
    if isinstance(value, dict) and "integrated" in value:
        return link("impl-" + value["implementation"], value["integrated"]) + " (integrated)"
    name = selected_name(value)
    return link(role + "-" + name, name)


def auxiliary_value(role, value):
    name = selected_name(value)
    if name in AUXILIARIES:
        return link("auxiliary-" + name, name)
    if role.endswith("encoder"):
        return architecture_value("encoder", value)
    if role.endswith("regressor") or role == "ranking_head":
        return architecture_value("regressor", value)
    return code(name)


def implementations(catalog):
    entries = {item["implementation"] for kind in ROLE_PATH.values() for item in catalog[kind].values()}
    for metadata in AUXILIARIES.values():
        impl = _constructor(metadata[0])
        entries.add(impl.__module__ + "." + impl.__name__)
    model_architectures = {**MODELS, **GRAPH_MODELS}
    assert set(model_architectures) == set(available_architectures("model"))
    entries.update(spec[0] for spec in model_architectures.values())
    body = [title("Architecture implementation API"),
            "Constructor documentation for the architecture catalogs. Prefer the registered builders for selecting components by identifier.\n\n"]
    body += [title("Registered model assemblies", "-"),
             "These names identify composed network classes used by the experiment assembler. Use the predefined catalog for user-facing selectors.\n\n",
             _table("Assemblies", ("Architecture identifier", "Implementation"),
                    ((target("assembly-" + name) + code(name), link("impl-" + spec[0], spec[0].rsplit(".", 1)[-1]))
                     for name, spec in sorted(model_architectures.items()))), "\n"]
    for path in sorted(entries):
        directive = "autoclass" if isinstance(resolve(path), type) else "autofunction"
        body += [target("impl-" + path), title(path.rsplit(".", 1)[-1], "-"),
                 ".. {}:: {}\n\n".format(directive, path)]
    write("implementations", "".join(body))


def protocols(catalog, variants):
    entries = catalog["training_protocols"]
    body = [title("Training protocols"),
            "Select a modular protocol explicitly or use a predefined model for its specialized stage plan. "
            "Stages are listed in execution order. The loss slots and fine-tuning policy for a preset appear on its model page.\n\n",
            _table("Protocol comparison", ("Protocol", "Input data", "Ordered stages", "Selection"),
                   ((link("protocol-" + name, name), item["data"], " → ".join(map(code, item["stages"])),
                     "Modular or preset" if name == "supervised" else "Modular" if item["modular"] else "Preset")
                    for name, item in entries.items())), "\n"]
    extra_predictions = {
        "supervised": "Point RUL or a single conditional Gaussian with compatible readout and loss.",
        "window_reconstruction": "Point RUL or a single conditional Gaussian. The shared encoder and head predict.",
        "paired_temporal_pretraining": "Point RUL from a pooled temporal representation.",
        "diffusion_pretraining": "Gaussian RUL with positive predictive standard deviation.",
        "ordinal_pretraining": "Point RUL. Ranking scores are training auxiliaries.",
    }
    for name, item in entries.items():
        related = [m for m in variants if name == m["protocol"]]
        output = extra_predictions.get(name, ". ".join(sorted({m["prediction"] for m in related})) + ".")
        body += [target("protocol-" + name), title(name, "-"),
                 fields(Components=item["components"], Data=item["data"], Labels=item["labels"],
                        Censoring=item["censoring"], Batches=item["sampling"],
                        Ordered_stages=" → ".join(map(code, item["stages"])), Objectives=item["objectives"],
                        Updated_parameters=item["optimized"], Weight_transfer=item["transfer"], Prediction=output,
                        Public_models=", ".join(link("model-" + m["selector"], m["selector"]) for m in related))]
    write("training/protocols", "".join(body))


def metric_group(name, entry):
    if entry["group"] == "representation":
        return "Representation metrics"
    if entry["group"] == "deterministic":
        return "Deterministic prediction metrics"
    if name in ("picp", "mpiw", "nmpiw", "reliability_score", "rmsce"):
        return "Interval and calibration metrics"
    return "Probabilistic prediction metrics"


def metrics(catalog):
    entries = catalog["evaluation_metrics"]
    body = []
    for group in ("Deterministic prediction metrics", "Probabilistic prediction metrics",
                  "Interval and calibration metrics", "Representation metrics"):
        body += [title(group, "-"), _table(group, ("Metric", "Aggregation", "Inputs and eligibility", "Options"),
            ((target("metric-" + name) + code(name), entry["aggregation"],
              " ".join(filter(None, (
                  entry["prediction"], entry["target"], entry["trajectory_metadata"],
                  "Distribution: " + ", ".join(map(code, entry["distribution"])) + "." if entry["distribution"] else None,
                  "Dataset scoring protocol: " + code(entry["dataset_protocol"]) + "." if entry["dataset_protocol"] else None))),
              ", ".join(code("{}={!r}".format(k, v)) for k, v in entry["parameters"].items()))
             for name, entry in entries.items() if group == metric_group(name, entry))), "\n"]
    (DOCS / "_generated").mkdir(exist_ok=True)
    (DOCS / "_generated" / "metrics.inc").write_text("".join(body), encoding="utf-8")


def bibliography(entry):
    reference = entry["reference"]
    if reference is None:
        return entry["unresolved_reference"] or "A specific model publication is unassigned."
    citation, url = reference["citation"], reference["url"]
    if not url:
        return citation
    # Existing returns can include a URL in the citation itself.
    heading = citation.split("http", 1)[0].rstrip(" .")
    return "`{} <{}>`__".format(heading, url)


def example_for_model(entry):
    selector, dataset = entry["selector"], entry["default_dataset"]
    imports = "from rulforge import experiment\n"
    kwargs = "device='cpu'"
    prepare = ""
    if entry["protocol"] == "variational_reconstruction_transfer":
        imports += "from rulforge.data import load_partitions\n"
        prepare = ("\ndata = load_partitions('FD001')\n"
                   "windows, targets = data.train\n"
                   "# Truncate one complete training history, retaining aligned RUL for grouping.\n"
                   "i = next(i for i, y in enumerate(targets) if len(y) > 3 and y[-1] <= 1)\n"
                   "windows[i], targets[i] = windows[i][:-3], targets[i][:-3]\n"
                   "data.train = windows, targets\n")
        kwargs += ", partitions=data"
    return "{}{}\nrun = experiment({!r}, {!r}, {})\nrun.fit()\nforecast = run.predict()".format(
        imports, prepare, selector, dataset, kwargs)


def dataset_notes(entry):
    protocol, preset = entry["protocol"], entry["historical_identifier"]
    if entry["default_dataset"] == "NCMAPSS":
        return ("N-CMAPSS is the benchmark dataset. The default Inception backbone requires 18 prepared sensors. "
                "Alternative registered benchmark backbones have their own window constraints. FD001 and FEMTO1 "
                "require compatible geometry and, for Inception, an explicit geometry adaptation.")
    if protocol == "graph_regression":
        extra = {
            "STFA": " Sensor priors must match the sensor order and feature-expanded node geometry.",
            "RGCNU": " The active preset evaluates point predictions.",
            "HierCorrPool": " Bearing inputs use extracted patch features.",
        }.get(preset, "")
        return ("The FD001 preset uses 50-step graph windows. Prior local smoke runs also cover FEMTO1 with "
                "bearing feature extraction. Supplied data must meet the backbone’s node, patch and window constraints." + extra)
    if protocol == "variational_reconstruction_transfer":
        return ("The FD001 example supplies complete and truncated training histories. The sampler uses terminal "
                "RUL at most one to identify complete histories, and larger terminal values for input-only reconstruction. "
                "Both pools must be nonempty. Keep original labels on the truncated prefix for this routing rule.")
    if preset == "similarity":
        return ("FD001 is the default. Keep chronological training reference and test histories for matching. "
                "A terminal prediction is returned for each evaluated history.")
    if preset == "koopman":
        return "FD001 is the default. Use ordered histories long enough to form the configured rollout horizon and retain labelled readout references."
    if preset == "gan":
        return "FD001 is the default. Censor-aware training requires usable observed neighbours for censored histories; generator use follows the preset."
    if protocol in ("target_distance_contrastive", "anchor_pair_refinement", "paired_window_reconstruction",
                    "pair_distance_pretraining", "paired_regression", "contrastive_divergence",
                    "variational_latent_dynamics"):
        return "FD001 is the default. Use ordered trajectories long enough for the preset’s pair sampler and keep aligned labelled data for the prediction stage."
    if preset in notes.ENCODER_EXAMPLES.values():
        return "FD001 and FEMTO1 have prior local smoke coverage. Training uses complete labelled runs and geometry must fit the configured convolutions, pool or recurrent stack."
    return "FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting."


def default_settings(config):
    # Full resolved configuration, including stage-specific and dataset
    # values. Preserve configuration references so users can copy overrides.
    return (".. raw:: html\n\n   <details><summary>Resolved default configuration</summary>\n\n"
            + block(json.dumps(config, indent=2, ensure_ascii=False, sort_keys=True), "json")
            + ".. raw:: html\n\n   </details>\n\n")


def model_pages(models, variants):
    count = len(variants)
    aliases = {alias: entry["selector"] for entry in variants for alias in entry["aliases"]}
    index = [title("Predefined Models"),
             "{} public model families provide {} selectable configurations. Choose a selector below for a fitting example, "
             "its components and resolved defaults. The family name selects the default variant. "
             "Use ``variant=`` or ``family:variant`` for another variant. Historical identifiers "
             "remain valid for experiments and checkpoint restoration.\n\n".format(len(models), count),
             _table("Public configurations", ("Selector", "Model", "Encoder", "Regressor", "Protocol", "Prediction", "Example dataset"),
                    ((link("model-" + entry["selector"], entry["selector"]), model["name"],
                      architecture_value("encoder", entry["encoder"]), architecture_value("regressor", entry["regressor"]),
                      protocol_links((entry["protocol"],)), entry["prediction"], entry["default_dataset"])
                     for model in models.values() for entry in model["variants"].values())), "\n",
             title("Historical aliases", "-"), _table("Public alias mapping", ("Historical identifier", "Canonical selector"),
                      ((code(old), link("model-" + new, new)) for old, new in sorted(aliases.items()))), "\n",
             ".. toctree::\n   :hidden:\n   :maxdepth: 1\n\n"]
    for family, model in models.items():
        index.append("   models/{}\n".format(family))
        pieces = [title(model["name"]), "See the :doc:`public model comparison <../models>`.\n\n", fields(Family=code(family), Default_variant=code(model["default_variant"]),
                   Selectors=", ".join(link("model-" + item["selector"], item["selector"]) for item in model["variants"].values()))]
        for entry in model["variants"].values():
            selector, dataset = entry["selector"], entry["default_dataset"]
            config = load_config(selector, dataset)
            objectives = {}
            for slot, spec in config["losses"].items():
                kwargs = stage_options(config, slot)[1]
                options = " " + code(kwargs) if kwargs else ""
                objectives[slot] = link("loss-" + spec["name"], spec["name"]) + options
            protocol = entry["protocol"]
            prep = {
                "anchor_pair_refinement": "pretraining",
                "conditional_gaussian_regression": "mean_pretraining",
                "conditioned_dynamics_reconstruction": "supervised",
                "joint_variational_reconstruction": "reconstruction",
                "sequential_variational": "auxiliary",
                "variational_latent_dynamics": "consistency",
            }.get(protocol, "pretraining")
            pretraining = objectives.get(prep, "No separate pretraining objective.")
            if prep in ("reconstruction", "auxiliary", "consistency") and prep in objectives:
                pretraining += " in the joint stage."
            if prep == "mean_pretraining" and prep in objectives:
                pretraining += " for optional deterministic mean initialization."
            regression = ("Least-squares readout fitted on labelled reference latents at prediction time."
                          if protocol == "conditioned_dynamics_reconstruction" else objectives.get("supervised", "—"))
            provenance = entry["provenance"]
            if dataset == "NCMAPSS":
                provenance = (provenance.split(" (native port", 1)[0] + ". " +
                              link("reference-bayesrul", "Independent native PyTorch implementation against the upstream reference"))
            if family in notes.ENCODER_EXAMPLES.values():
                provenance += ". " + link("reference-ceruleo", "Native PyTorch port and MIT notice")
            if entry["protocol"] == "graph_regression":
                provenance = link("impl-" + entry["encoder"]["implementation"], provenance)
            pieces += [target("model-" + selector), title(selector, "-"),
                       fields(Scientific_source=bibliography(entry), Attribution=entry["attribution"],
                              Historical_aliases=", ".join(map(code, entry["aliases"])),
                              Encoder=architecture_value("encoder", entry["encoder"]),
                              Regressor=("Fitted least-squares readout" if selector == "koopman" else architecture_value("regressor", entry["regressor"])),
                              Decoder=architecture_value("decoder", entry["decoder"]),
                              Auxiliary_components=", ".join(code(role) + " " + auxiliary_value(role, value)
                                                            for role, value in entry["auxiliary"].items()) or "—",
                              Protocol=protocol_links((entry["protocol"],)),
                              Representation_objective=pretraining, Regression_objective=regression,
                              Configured_loss_slots=" · ".join(code(slot) + " " + value
                                                               for slot, value in objectives.items()),
                              Fine_tuning=link("policy-" + entry["fine_tuning"], entry["fine_tuning"]),
                              Prediction=entry["prediction"], Datasets_and_limits=dataset_notes(entry),
                              Implementation_provenance=provenance,
                              Adaptations=entry["adaptations"] or "The local preset supplies window preparation, optimization and the standard evaluator."),
                       (entry["fine_tuning_details"] + "\n\n") if entry["fine_tuning_details"] else "",
                       "Fit and predict with the example dataset. The preset controls the default training schedule.\n\n",
                       block(example_for_model(entry)),
                       "The settings below come from " + code("load_config({!r}, {!r})".format(selector, dataset)) +
                       ". The experiment additionally infers geometry from the windows and applies runtime options such as its seed.\n\n",
                       default_settings(config)]
        write("catalogs/models/" + family, "".join(pieces))
    write("catalogs/models", "".join(index))


def main():
    """Refresh the reference pages directly from the executable catalogs."""
    catalog, models = component_catalog(), model_catalog()
    variants = [entry for model in models.values() for entry in model["variants"].values()]
    assert {v["historical_identifier"] for v in variants} == set(available_methods())
    architectures(catalog, variants)
    implementations(catalog)
    losses(catalog, variants)
    protocols(catalog, variants)
    metrics(catalog)
    model_pages(models, variants)


if __name__ == "__main__":
    main()
