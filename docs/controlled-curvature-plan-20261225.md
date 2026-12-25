# Curvature discretization comparison before whole-cloth drape
2026-12-25. Principal strips passed but general triangular hinge mixed
bending/twist and mesh convergence unproven. Source references:
Grinspun et al. Discrete Shells https://doi.org/10.2312/SCA03/062-067 ;
Cubic Shells https://diglib.eg.org/items/edae36de-d220-49b1-9939-fb292202ee90 ;
Smoothed-Hinge Model for Cloth Simulation
https://diglib.eg.org/items/772a976f-df6d-4de7-a3c1-c309487b67b9 .
Read 2026-12-25. Do not copy algorithms/code or claim reproducing them.
Two original geometry-only numerical comparisons, identical rest patch:
A simple per-hinge angle/centroid-distance weight .5 B_eff*l/d*theta²;
B material-coordinate local quadratic second fundamental form from a
fixed vertex two-ring stencil, area-integrated tensor energy. Neither
force nor actual simulation yet. Test .1m square, curvature 4m^-1, n4/8/16/32,
two triangulations. Analytic isometric cylinders warp and weft using
F4 known independent B. Diagonal cylinder is synthetic isotropic math
control, no measured unknown mixed coefficients assigned to F4. Source
F4 principal B only; no physical mixed/twist claim. Exact same area
and material coordinates, rigid transform check. Finest analytic energy
relative error≤2%, trend improves from coarse, triangulation difference
≤2%, tensor error tracked. No posthoc normalization/weight fit. If fail
hold or different curvature representation. Small local regression may
smooth sharp folds and need gradient/energy/contact/stability tests
before actual shell drape; existing SC9 physical guard unchanged.
