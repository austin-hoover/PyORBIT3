"""Free-space uniform-ellipse transverse space charge nodes.

The nodes call ``trackBunch(bunch, length)`` and accept any of
SpaceChargeCalcUnifEllipse2D (line density total/(sqrt(12)*rms(z))),
SpaceChargeCalcUnifEllipse2p5D (one transverse fit, kicks weighted by the
line density at each particle) and SpaceChargeCalcUnifEllipse2DSliceBySlice
(one transverse fit per longitudinal slice). The 2.5D and slice-by-slice
calculators can also be inserted with setSC2p5DAccNodes and
setSC2DSliceBySliceAccNodes, without a boundary.
"""

from .scAccNodes import SC2D_UniformEllipses_AccNode
from .scLatticeModifications import setUniformEllipses2DSCAccNodes

__all__ = ["SC2D_UniformEllipses_AccNode", "setUniformEllipses2DSCAccNodes"]
