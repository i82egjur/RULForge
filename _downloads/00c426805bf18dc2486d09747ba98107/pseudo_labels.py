"""Recurrent teacher–student distillation for RUL.

Fit the teacher on observed RUL, then fit the student using both observed
labels and teacher predictions. The student supplies point forecasts.
The teacher and student can use separate encoders and scalar readouts.
"""

from rulforge.methods._fitting import _FittableModel


from rulforge.components.pseudo_label.distillation_network import DistillationRegressor

import torch
from torch import nn
from rulforge.components._loss_registry import stage_loss
from ._plan import distillation_plan


class StatisticalPseudoLabels(_FittableModel):
    """Teacher-student distillation using RUL pseudo-labels."""

    _stages = staticmethod(distillation_plan)

    _preset = "statistical-pseudo-labels"

    def __init__(self, *, evaluation_batch_size=None, teacher_epochs=None, teacher_lr=None, alpha=None,
                 teacher_hidden_dim=None, teacher_num_layers=None, dense_dim=None,
                 student_hidden_dim=None, student_num_layers=None, exponential_smoothing=None,
                 smoothing_span=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, encoder="original", projector="original", regressor="original",
                 teacher_encoder="original", teacher_projector="original", teacher_regressor="original"):
        super().__init__(
            batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed,
            device=device, window_size=window_size, feature_extractor=feature_extractor,
            encoder=encoder, projector=projector, regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                teacher_epochs=teacher_epochs,
                teacher_lr=teacher_lr,
                alpha=alpha,
                architecture=dict(
                    teacher=dict(
                        hidden_dim=teacher_hidden_dim,
                        num_layers=teacher_num_layers,
                        dense_dim=dense_dim,
                    ),
                    student=dict(
                        hidden_dim=student_hidden_dim,
                        num_layers=student_num_layers,
                    ),
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
            ),
        )
        self._components.update((role, value) for role, value in
                                (("teacher_encoder", teacher_encoder), ("teacher_projector", teacher_projector),
                                 ("teacher_regressor", teacher_regressor))
                                if value not in (None, "original"))

    _network = DistillationRegressor

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        channels = next(iter(data.train))[0].shape[-1]
        selections, arch = config["architectures"], config["architecture"]

        def build(role, encoder, regressor):
            encoder_name = "lstm" if role == "teacher" else "lstm_inc"
            return DistillationRegressor(input_dim=channels,
                feature_extractor=feature_extractor,
                encoder=selections[encoder],
                regressor=selections[regressor],
                projector=selections.get("projector" if role == "student" else "teacher_projector", "original"),
                **dict(arch[role], encoder_name=encoder_name))

        teacher = build("teacher", "teacher_encoder", "teacher_regressor")
        # Keep construction of the student after the teacher pass, as in the original run.
        def student_factory():
            return build("student", "encoder", "regressor")

        cpu_state = torch.get_rng_state()
        try:
            student = student_factory()
        finally:
            torch.set_rng_state(cpu_state)
        teacher_parameters = set(teacher.lstm.parameters()) | set(teacher.regressor.parameters())
        student_parameters = set(student.lstm_inc.parameters()) | set(student.regressor.parameters())
        if teacher_parameters & student_parameters:
            raise ValueError("Distillation requires independent teacher and student parameters")
        if any(isinstance(selections[role], nn.Module) for role in ("teacher_encoder", "teacher_projector", "teacher_regressor") if role in selections):
            student.teacher = teacher
        return student, dict(pretraining_components=(
            teacher, stage_loss(config, "teacher", device), stage_loss(config, "distillation", device), student_factory))

from rulforge.components.pseudo_label.distillation_network import DistillationRegressor
