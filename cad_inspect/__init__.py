"""cad_inspect: check which CAD parts are present or missing in a photo of the physical assembly."""
from .decide import ABSENT, PRESENT
from .parts import NOT_VISIBLE
from .pipeline import inspect

__all__ = ["inspect", "PRESENT", "ABSENT", "NOT_VISIBLE"]
__version__ = "1.0.0"
