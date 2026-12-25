# F4 modern wool calibration reference — standalone controls, 2026-12-25

Primary quantitative source: Petrak et al. (2021), Materials 14(21)
6259, https://www.mdpi.com/1996-1944/14/21/6259 Tables 1–3, read
2026-12-25. CC BY article; cite. F4 100% wool plain weave, 161.8g/m²,
warp/weft threads38.9/35.9 per cm, KES thickness .439mm. FAST measured
E100 warp1.4%, weft4.9% at98.07N/m; shear rigidity33N/m; bending
7.6/3.9µNm. KES differs (separate device and loading, not merge):
higher load extension3.02/9.58%, bending3.24/1.61µNm, shear
approximately41.83N/m/rad. Modern F4 Cusick 30cm specimen/18cm support
measured drape coefficient .319, not a temple curtain.
No original historic thickness/mass confirmed. Original SC coupon
2.5kg/m² is ours, ~15.45 times heavier. Never silently change density
to make motion pass. No mass-only upscaling of F4 or inferred ancient
material. This is a standalone modern specimen calibration control.

Candidate A: uncoupled orthotropic membrane with measured FAST secant
Ywarp=98.07/.014, Yweft=98.07/.049 N/m; shear G=33N/m. These values
are secants not true tangent stiffness at all strains, cannot infer
Poisson coupling. Explicit model assumption: independent warp/weft
engineering strains e=|F axis|−1, shear angle gamma from current
material axis directions (radians). Energy/area 0.5*(Yw ew²+
Yf ef²+G gamma²). Triangle with rest area A: stiffness k=A*Y (J),
XPBD compliance for dimensionless C=e is 1/(A*Y) J^-1;
length constraint C_length=L*e has k=A*Y/L² N/m, alpha=L²/(AY)
m/N, not arbitrary solver stiffness factor. For small shear angle
alpha=1/(A G). Orthotropic shell bending B measured in N*m,
energy per rest area .5 B kappa²; hinge k=B*edge_length/dual_height
(angular C), uniform strip test both known principal directions only
(no measured mixed curvature/coupling). Areal mass rho*A, not volume.
B bending values at finite deformation model assumption, no claim
full hysteresis from one coefficient. Candidate B nonlinear measured
force/strain curve and coupling, pending data; don't synthesize tangent
by mixing FAST/KES. Before actual drape, unit geometry invariance
under rigid 3D transformation, patch and direction test, same physical
energy/force across 2/4/8 subdivisions; bending strip energy refinement;
all coefficient/provenance fixed before controls. No actual cloth
trajectory, no external textures/photos/models/code copied, no production
adoption. If source evidence not adequate for heavy-palm-thick curtain,
keep that material calibration unresolved rather than guess.

Gradient/static traction comparison: v1 generic L-BFGS-B attempted a
trial outside the documented near-orthogonal small-strain domain and
was stopped, not allowed to extrapolate. The affine homogeneous
traction fixture admits a single exact zero-strain tangent assembly
and linear solve from original strain Jacobians. Verify its computed
equilibrium against the full nonlinear membrane gradient, not by
setting analytical deformation. No physics threshold changes.
