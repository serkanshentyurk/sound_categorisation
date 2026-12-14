"""The model types of the inference package (``ModelType``). Parameter names and bounds are the prior
variants of ``models.priors``."""

from enum import Enum


class ModelType(Enum):
    """Supported model types."""
    BE = "be"
    SC = "sc"
