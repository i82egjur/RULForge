"""Teacher fitting followed by independent student distillation."""

import torch

from rulforge.core.tensors import RULTargets
from rulforge.core.training.stage import Stage
from rulforge.components.generic.training.standard import optimization


def distillation_plan(trainer):
    """Build the distillation training stages.

    Parameters
    ----------
    trainer : rulforge.methods._experiment.BaseTrainer
        Configured trainer supplying model, data, losses and optimization
        settings.

    Returns
    -------
    tuple of sequence of Stage
        Preparation stages followed by downstream stages.
    """
    config, data = trainer.hyperparameters, trainer.loaders
    teacher, teacher_loss, soft_loss, student_factory = trainer.pretraining_components
    teacher = teacher.to(trainer.device)

    def teach(model, batch):
        x, y = batch
        return teacher_loss(*RULTargets.paired_vectors(model(x), y))

    def distill(model, batch):
        x, y = batch
        teacher.eval()
        with torch.no_grad():
            target, prepared = teacher(x, return_input=True)
        prediction = model(prepared, extracted=True).view(-1)
        return (config["alpha"] * soft_loss(prediction, target.view(-1)) +
                (1 - config["alpha"]) * trainer.regression_loss(prediction, y.view(-1)))

    joint = trainer.fine_tuning_strategy
    pretrain = Stage("teacher", teacher, data.train, config["teacher_epochs"], teach,
                     optimization(config, lr="teacher_lr"), joint)
    def downstream():
        student = student_factory().to(trainer.device)
        model = trainer.model
        for name, component in student.named_children():
            current = model._modules[name]
            if current is not component:
                current.load_state_dict(component.state_dict())
        def student_parameters(candidate):
            excluded = set(teacher.parameters()) if getattr(candidate, "teacher", None) is teacher else set()
            return [parameter for parameter in joint(candidate) if parameter not in excluded]

        yield Stage("distillation", trainer.model, data.train, 1, distill,
                    trainer.optimization_strategy, student_parameters)

    return (pretrain,), downstream()
