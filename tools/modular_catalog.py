"""Generate RULForge catalog tables and machine-readable exports."""
import csv
import json
from pathlib import Path

from rulforge import component_catalog, model_catalog
from tools._benchmark import available_methods
from rulforge.configs._model_names import PRESET_SELECTIONS
from rulforge.losses import stage_group
from rulforge.models._modular import GAUSSIAN, _check_contracts


ROOT = Path(__file__).resolve().parents[1]


def _cell(value):
    if value is None or value == () or value == [] or value == {}:
        return "—"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value)


def _table(title, columns, rows):
    parts = [".. list-table:: " + title, "   :header-rows: 1", "",
             "   * - " + "\n     - ".join(columns)]
    for row in rows:
        parts.append("   * - " + "\n     - ".join(_cell(value).replace("\n", "\n       ") for value in row))
    return "\n".join(parts) + "\n"


def _csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        for row in chain((first,), rows):
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def _aliases(models):
    for old in available_methods(include_hidden=True):
        family, variant = PRESET_SELECTIONS.get(old, (None, None))
        entry = models[family]["variants"][variant] if family else {}
        selector = entry.get("selector", old)
        yield dict(historical_identifier=old, canonical_selector=selector, family=family, variant=variant,
                   public=bool(family), historical_alias=selector != old, explicit_resolution=True)


def _compatibility(catalog, models):
    def check(stage, name, source, target, architectures, prediction):
        try:
            _check_contracts(architectures, {"prediction": prediction})
        except ValueError as error:
            return dict(stage=stage, source=name, actual=source, target=target, supported=False, detail=str(error))
        return dict(stage=stage, source=name, actual=source, target=target, supported=True,
                    detail="Known representation contracts agree. Constructor and runtime geometry must also agree.")

    for encoder, info in catalog["encoders"].items():
        for head, contract in catalog["regressors"].items():
            prediction = "gaussian" if contract["prediction_kind"] in GAUSSIAN else "point"
            yield check("modular regression", encoder, info["representation"], head,
                        dict(encoder=encoder, regressor=head), prediction)
        for decoder in catalog["decoders"]:
            # The reconstruction rule is conditional on an already compatible
            # vector-to-point path; other encoders need their preset adapters.
            yield check("modular reconstruction", encoder, info["representation"], decoder,
                        dict(encoder=encoder, regressor="mlp", decoder=decoder), "point")
    for stage, category, supported in (
        ("modular reconstruction objective", "pretraining_losses", {"sensor_window": "point"}),
        ("modular regression objective", "regression_losses",
         {"point_column": "point", "point_vector": "point", "normal_column": "gaussian"}),
    ):
        for kind, group in supported.items():
            for loss in catalog[category]:
                required = stage_group(loss)
                yield dict(stage=stage, source=kind, actual=group, target=loss, supported=required == group,
                           detail="Loss operand group is {}. The stage supplies {} operands.".format(required, group))
    for model in models.values():
        for entry in model["variants"].values():
            yield dict(stage="predefined procedure", source=entry["selector"], actual=_cell(entry["encoder"]),
                       target=entry["protocol"], supported=True, detail="Configuration resolves through its preset builder.")


def main():
    """Write the seven component tables, model reference and catalog exports."""
    catalog, models = component_catalog(), model_catalog()
    from scripts.generate_model_catalog import main as generate_sphinx

    reports = ROOT / "reports" / "modular_catalog"
    reports.mkdir(parents=True, exist_ok=True)
    generate_sphinx()
    (reports / "component_catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    _csv(reports / "model_catalog.csv", (
        dict(family=family, display_name=entry["name"], default_variant=entry["default_variant"],
             variants=tuple(entry["variants"]), public_configurations=len(entry["variants"]),
             references=tuple({v["reference"]["citation"]: v["reference"] for v in entry["variants"].values()
                               if v["reference"]}.values())) for family, entry in models.items()))
    _csv(reports / "model_variants.csv", (dict(family=family, **entry) for family, model in models.items()
                                         for entry in model["variants"].values()))
    _csv(reports / "alias_mapping.csv", _aliases(models))
    _csv(reports / "compatibility_matrix.csv", _compatibility(catalog, models))


if __name__ == "__main__":
    main()
