# FB4 nonlinear measured modern cotton-linen surrogate — standalone units
2026-12-25. Rudolf, De Raeve, Vasile (2026), *Research on the virtual
simulation of the drape of cotton-linen blended fabrics of high bending
rigidity*, Industria Textila 77(2), Tables1–2,
https://doi.org/10.35530/IT.077.02.202556 and university CC BY4.0 record
https://dk.um.si/IzpisGradiva.php?id=98159&lang=eng ; read 2026-12-25.
Visually inspected original PDF table on p236: bending units µN·m
(text extraction m is OCR error), not mN·m. FB4 cotton-linen 4/1 satin,
areal mass .33996±.00170kg/m², thickness 1.44±.01mm. FAST load
N=[4.91,19.62,98.07]N/m; engineering extensions warp [.0013,.004,.016],
weft [.0003,.003,.0073]. Bwarp111.29/Bweft134.16µN·m; G60.49N/m is
bias-extension estimate, not direct full shear curve. Actual CDT DC=.87
(Table2; abstract rounded range differs). ST .250mm is compression
difference not thickness. No individual hysteresis/rate/Poisson/mixed
twist, complete compression or large tensile curves. This is modern heavy
outerwear, NOT verified ancient 2.5kg/m² 90mm curtain; no mass-only scaling.
At 18m ideal hanging top resultant σgh≈60N/m for FB4, current hypothetical
2.5kg/m²≈441N/m exceeds measured max98.07, not calibrated.

Separate next method loading observation knots plus assumed origin, piecewise
linear N(e) interpolation, positive tensile segment slopes, energy W(e)=
integral N(s) ds per rest area. Origin and interpolation ours, no measured
instantaneous tangent claim. Unknown negative strain and outside maximum
HOLD, not clamped into fake material. Rounding only near 0/end within
1e-12 for floating geometry, record as numeric tolerance; no physical
bounds altered. Direction coupling set zero for independent uniaxial
controls only; shear uses low-load approximation. No drape/tear claim.
XPBD energy-equivalent for dimensionless C=sign(e)*sqrt(2W/Kref) with
alpha=1/(A0*Kref), verify C derivatives and energy equivalence. Do not
substitute into prior 0–1 stiffness slider. Same known triangle gradients
from standalone F4. 20×5cm two material orientations, actual distributed
load increments 0.2455/0.981/4.9035N, 2/4/8 subdivisions. Assemble source
segment tangents and solve real linear finite element increments from prior
equilibrium, verify full nonlinear force residual at computed solution.
Independent pure bending strip and bias-energy checks only, no shell
dynamics. No interpolation beyond measured tensile domain.
