"""Check historical survival saves and capture fixed loss values and gradients."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import torch



def read_loss_references(coverage, repo):
    from validate_documentation import CODE_BLOCK

    with coverage.open() as stream:
        rows = tuple(csv.DictReader(stream))
    for row in rows:
        if row["component_type"] != "loss":
            continue
        path = repo / "docs" / Path(row["documentation_page"]).with_suffix(".rst")
        result = {"loss": row["public_name"], "implementation": row["import_path"]}
        try:
            source, = CODE_BLOCK.findall(path.read_text())
            torch.manual_seed(41)
            np.random.seed(41)
            scope = {}
            exec(compile(dedent(source), str(path), "exec"), scope)
            loss = scope["score"].detach().cpu().numpy()
            gradient = scope["p"].grad.detach().cpu().numpy()
            assert np.isfinite(loss).all() and np.isfinite(gradient).all()
            result.update(status="PASS", value=loss.tolist(), gradient=gradient.tolist())
        except Exception as error:
            result.update(status="FAIL", error=str(error))
        yield result


def read_saved_files(original, data):
    from validate_survival_fd001 import cohorts, methods, assert_prediction

    for path in sorted((original / "reports").rglob("*.pt")):
        result = {"checkpoint": str(path.relative_to(original)),
                  "inspection": "NOT_RUN", "restore": "NOT_RUN"}
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            checkpoint = torch.load(str(path), map_location="cpu")
            result.update(inspection="PASS", keys=sorted(checkpoint), sha256=before)
            fitted = checkpoint.get("stage_state", {}).get("survival")
            if fitted is not None:
                method = path.parent.parent.name
                result.update(formulation=fitted["kind"], shape=list(fitted["shape"]))
                if method in methods():
                    constructor, specific = methods()[method]
                    kwargs = dict(device="cpu", epochs=1, batch_size=8, lr=.003,
                                  window_size=12, encoder=dict(name="lstm", hyperparameters=dict(
                                      hidden_dim=8, num_layers=1)))
                    kwargs.update(specific())
                    if fitted.get("edges") is not None:
                        kwargs.update(bins=len(fitted["edges"]) - 1)
                    try:
                        restored = constructor(**kwargs).load_checkpoint(path)
                        _, truth = cohorts(data, path.parent.name == "censored")
                        forecast = restored.predict(truth[0])
                        assert len(forecast["y_pred"]) == len(truth[0])
                        assert np.isfinite(forecast["y_pred"]).all()
                        assert_prediction(forecast["distribution"])
                        result["restore"] = "PASS"
                    except Exception as error:
                        result.update(restore="FAIL", restore_error=str(error))
        except Exception as error:
            result.update(inspection="FAIL", inspection_error=str(error))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
        yield result


if __name__ == "__main__":
    torch.set_num_threads(1)
    repo = Path.cwd()
    report = repo / "reports/v0.1"
    coverage = Path(sys.argv[1]) / "generated/reports/documentation_refactoring/coverage.csv"
    arguments = {
        "fixed-losses": read_loss_references(coverage, repo),
        "archived-checkpoints": read_saved_files(Path("/home/regea/rul_lib"), Path(sys.argv[2])),
    }
    for name, results in arguments.items():
        rows = list(results)
        (report / (name + ".json")).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        for row in rows:
            print(name, row.get("loss", row.get("checkpoint")),
                  row.get("status", row.get("inspection")), row.get("restore", ""))
