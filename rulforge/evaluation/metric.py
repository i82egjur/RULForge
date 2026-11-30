from typing import Callable, NamedTuple, Optional


class Metric(NamedTuple):
    """Definition of a registered evaluation metric."""

    group: str
    function: Callable
    inputs: tuple
    availability: Optional[Callable] = None
    protocol: Optional[str] = None
