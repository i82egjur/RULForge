from collections.abc import Mapping
from typing import NamedTuple


class Family(NamedTuple):
    """Named model family and its preset variants."""

    display_name: str
    variants: Mapping
