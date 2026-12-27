"""The model types of the inference package (``ModelType``, ``as_model``). Parameter names and bounds are the prior
variants of ``models.priors``."""

from enum import Enum


class ModelType(Enum):
    """Supported model types."""
    BE = "be"
    SC = "sc"


def as_model(model) -> ModelType:
    """``ModelType`` from one, or from its name in any case ('BE', 'sc')."""
    return ModelType(str(getattr(model, 'value', model)).lower())
