class RollingValidationStop:
    """Stop after sustained degradation relative to a rolling score window.

    Parameters
    ----------
    window : int
        Number of prior validation scores in the rolling stopping window.
    """
    def __init__(self, window):
        """See the class documentation for initialization parameters."""
        self.window, self.scores, self.stale = window, [], 0

    def __call__(self, score):
        """Check whether the new score exceeds the preceding validation window.

        Parameters
        ----------
        score : float
            Validation score, with smaller values indicating improvement.

        Returns
        -------
        bool
            True after more than a full window of consecutive scores have
            exceeded the smallest score in their preceding window.
        """
        if self.window < 1:
            return False
        if len(self.scores) == self.window:
            self.stale = self.stale + 1 if score > min(self.scores) else 0
            if self.stale > self.window:
                return True
            self.scores.pop(0)
        self.scores.append(score)
        return False
