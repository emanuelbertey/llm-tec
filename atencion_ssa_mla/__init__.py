"""SSA (atención dispersa) y MLA (latente multi-cabeza) para tests."""

from .mla import AtencionMLA
from .modelo import ModeloTest
from .ssa import AtencionSSA, mascara_ssa

__all__ = ["AtencionMLA", "AtencionSSA", "ModeloTest", "mascara_ssa"]
