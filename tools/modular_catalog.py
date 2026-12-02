"""Generate RULForge catalog tables and machine-readable exports."""
import csv
import json
from pathlib import Path

from itertools import chain

from rulforge import component_catalog, method_catalog
from rulforge.components._loss_registry import stage_group
from rulforge.methods._modular import GAUSSIAN, _check_contracts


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


def _csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        for row in chain((first,), rows):
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def _compatibility(catalog, configurations):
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
    for entry in configurations:
        config = entry["default_config"]
        if config is not None:
            yield dict(stage="configured method", source=entry["constructor"],
                       actual=_cell(config["architectures"].get("encoder")),
                       target=entry["protocol"], supported=True,
                       detail="The method uses the listed configuration.")



def main():
    """Write machine-readable component and method catalogues."""
    catalog, methods = component_catalog(), method_catalog()
    configurations = [dict(method=name, configuration=key, **entry)
                      for name, method in methods.items() for key, entry in method["configurations"].items()]
    from scripts.generate_model_catalog import main as generate_sphinx

    reports = ROOT / "reports" / "modular_catalog"
    reports.mkdir(parents=True, exist_ok=True)
    generate_sphinx()
    (reports / "component_catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    fields = ("method", "configuration", "constructor", "protocol", "stages", "prediction", "preset", "reference")
    _csv(reports / "method_configurations.csv", ({key: entry[key] for key in fields} for entry in configurations))
    _csv(reports / "compatibility_matrix.csv", _compatibility(catalog, configurations))



if __name__ == "__main__":
    main()
