"""Shape and target operations shared by training and forecasting."""

class RULTargets:
    """Align scalar regression targets."""

    @staticmethod
    def paired_vectors(prediction, target):
        """Require one scalar prediction per target and prevent broadcasting."""
        prediction, target = prediction.reshape(-1), target.reshape(-1)
        if prediction.shape != target.shape:
            raise ValueError("Expected one prediction per target, got {} and {}".format(
                tuple(prediction.shape), tuple(target.shape)))
        return prediction, target


paired_vectors = RULTargets.paired_vectors
