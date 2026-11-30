"""Track early stopping and restore the best model weights."""


class BestCheckpoint:
    """Track strict validation-loss improvements and restore the best weights."""
    def __init__(self, patience):
        self.patience = patience
        self.score = float("inf")
        self.state = None
        self.stale = 0

    def observe(self, model, score):
        if score < self.score:
            self.score, self.state = float(score), BestCheckpoint.snapshot_state(model)
            self.stale = 0
            return True
        self.stale += 1
        return False

    @property
    def should_stop(self):
        return self.stale > 0 and self.stale >= self.patience

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)

    @staticmethod
    def snapshot_state(model):
        state = model.state_dict()
        for name, value in state.items():
            state[name] = value.detach().cpu().clone()
        return state


snapshot_state = BestCheckpoint.snapshot_state
