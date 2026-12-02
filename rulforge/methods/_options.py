"""Resolve deprecated names for estimator selection arguments."""

import warnings


def deprecated_selector(value, legacy, name, legacy_name, *, allow_same=False):
    """Use a legacy selection only when it agrees with the canonical selection."""
    if legacy is None:
        return value
    same = value is legacy or (isinstance(value, str) and isinstance(legacy, str) and value == legacy)
    if value is not None and not (allow_same and same):
        raise ValueError("Supply either {} or its deprecated alias {}, never both".format(name, legacy_name))
    warnings.warn("{}= is deprecated. Use {}= instead.".format(legacy_name, name),
                  DeprecationWarning, stacklevel=3)
    return legacy if value is None else value
