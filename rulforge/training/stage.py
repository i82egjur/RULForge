import torch
from dataclasses import dataclass


@dataclass
class Stage:
    """Describe one optimization stage in a trainer's execution plan.

    Parameters
    ----------
    name : str
        Registered component name.
    model : torch.nn.Module
        Model supplying the forward and representation methods used here.
    train : object
        Training split or batches for the operation.
    epochs : int
        Positive maximum number of epochs for this training stage.
    objective : object
        Objective callable used by the training step or loss calculation.
    optimization : object
        Policy creating the stage optimizer and applying updates.
    parameters : object
        Model parameters participating in optimization or regularization.
    validate : object
        Computes the stage validation score used for scheduling and
        checkpointing. Default is ``None``.
    patience : int
        Number of validation epochs used by the early-stopping policy. Default
        is ``None``.
    warmup : int
        Number of initial epochs before the warmup rule permits checkpointing.
        Default is ``0``.
    schedule_before_stop : bool
        Advance the scheduler before evaluating early stopping. Default is
        ``False``.
    start_epoch : object
        Hook called with the one-based epoch before entering its batches.
        Default is ``None``.
    validation_mode : object
        Optional hook setting model mode immediately before validation. Default
        is ``None``.
    checkpoint_model : object
        Module whose weights are checkpointed. None uses the stage model.
        Default is ``None``.
    initial_score : float
        Initial comparison value for the best checkpoint. Default is
        ``float('inf')``.
    stopping_policy : object
        Optional validation stopping rule used instead of the default patience
        check. Default is ``None``.
    restore_best : bool
        Restore the best saved checkpoint at the end of this stage. Default is
        ``True``.
    clip_parameters : object
        Supplies parameters for gradient clipping. None uses the stage model
        parameters. Default is ``None``.
    release_to_cpu : bool
        Release the stage model from the accelerator after fitting.
    """
    name: str
    model: torch.nn.Module
    train: object
    epochs: int
    objective: object
    optimization: object
    parameters: object
    validate: object = None
    patience: int = None
    warmup: int = 0
    schedule_before_stop: bool = False
    start_epoch: object = None
    validation_mode: object = None
    checkpoint_model: object = None
    initial_score: float = float("inf")
    stopping_policy: object = None
    restore_best: bool = True
    clip_parameters: object = None
    release_to_cpu: bool = False
