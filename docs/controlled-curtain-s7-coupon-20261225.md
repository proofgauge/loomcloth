# S7 small bend coupon: ring-2 vs signed dihedral

2026-12-25. **Research only.** No curtain run, no runtime change, no material identified. The former B0 S2/S4 studies showed considerable buckling and flat lower drape; the present experiment checks whether replacing distance-based bending has a mathematically cleaner and numerically feasible starting point. No attempt is made to reproduce ancient cloth. Only one bounded trial, no parameter sweeps or repeat.

## Source and prior contract

- [Grinspun, Hirani, Desbrun, Schröder, Discrete Shells (2003), Eq. 2](https://multires.caltech.edu/pubs/ds.pdf#page=2): signed edge-dihedral deviation and reference edge/dual-height weighting. With their average-height convention, the geometric factor is 3ℓ²/(A1+A2). Here the scalar is absorbed into the one declared generalized moment anchor; we do not implement their Newmark integrator or full membrane energy.
- [Bridson, Marino, Fedkiw, Simulation of Clothing with Folds and Wrinkles (2003), §4](https://graphics.stanford.edu/papers/cloth2003/cloth.pdf#page=4): geometry of a bending element, normal direction divided by triangle altitude with edge-node terms from projections. Their sine-half-angle force law is different; our quadratic signed-angle constraint uses the derived geometric gradient, not their complete constitutive/damping implementation.
- [Macklin, Müller, Chentanez, XPBD (2016)](https://mmacklin.com/xpbd.pdf): compliance formulation and finite-iteration integration limits; signed angles are solved using the same XYZ prediction/structural/shear passes as the existing zero-force coupon.
- [Miguel et al., Data-Driven Estimation of Cloth Simulation Models (2012)](https://studios.disneyresearch.com/wp-content/uploads/2019/03/Data-Driven-Estimation-of-Cloth-Simulation-Models-1.pdf): different cloth model structures require data fitting and independent evaluation; these numbers are not data-fitted. All reviewed 2026-12-25. No outside code or imagery copied. Projective Dynamics/global implicit FEM now only separate method-survey alternatives, not implemented/benchmarked or claimed inferior.

21 vertices, 24 triangles in a 7×3 regular flat material, .54/.60 m spacing (B0), 3.888 m² and 9.72 kg from B0 nominal 2.5 kg/m² (ours). Original mass lump, structural=1, shear=.97, flat reference preserved. The 22 old bend pairs include three across the center X crease; the 28 oriented interior hinges include two across the same crease. Mesh weighting geometric factors 2.7, 3.3333 or 6.0333. All source material and physical dimensions are a mathematical coupon, not a measured cloth sample.

The old center-fold chord residual is C=2h(cos(θ/2)−1), U=3 C²/(2α) for the three pairs, α=.0001091111111 m/N. Near θ=0, effective *linear* curvature stiffness vanishes, with U∝θ⁴. Angle potential U=½ Σ Ki(θi−θi_rest)² with zero rest angles has quadratic leading behavior. For two angle choices, Ki=k or k·3ℓ_rest²/(A1_rest+A2_rest); the only calibration is total X-fold moment at **+30°** old analytic M=141.41365764 N·m, independent energy difference 141.41365769. Hence unit K=135.0400958 N·m/rad and weighted scalar40.51202874 in the same angular convention. No fit on -30°, held angles or dynamic trajectories. This single anchor cannot establish equivalent material or calibrated fabric bend stiffness.

## Actual static and differential results

All 19 isometric held cases (single center fold X: 0/±5/±15/±30/±60°, orthogonal Y: ±5/15/30/60°, deep mirrored S with material edge headings [0, ±60, ±60, ∓60, ∓60, 0] degrees) passed strict 1e−12 isometry and exact projected thin graph guard. The S fixture is an open strip with nonuniform signed curvature, no closed ring; its generalized moment is with respect to the S angle parameter, not a single hinge.

| X fold | Ring-2 moment (N·m) | Unit and weighted hinge moment (N·m) | Ring-2 energy (J) | Hinge energy (J) |
|---:|---:|---:|---:|---:|
| 5° | .665710 | 23.568943 | .014526 | 1.028389 |
| 15° | 17.905832 | 70.706829 | 1.173610 | 9.255502 |
| 30° | 141.413658 | 141.413658 | 18.617461 | 37.022009 |
| 60° | 1074.143372 | 282.827315 | 287.815849 | 148.088036 |

Opposite angles have opposite moment and same energy to rounding. Moment secant and energy secant retained separately in the evidence. At +5° the hinge moment is 35.4× the old despite equality at +30°. At +30° orthogonal Y: moments old407.3644 / unit424.2410 / weighted343.6352; at deep S +60° old16035.0306 / both1696.9639. Strong evidence of different laws, not superior real material fidelity. Neither a constant conversion nor copy of .018 parameter is valid.

Signed angle defined from two consistently oriented face normals and their shared edge, using atan2. The analytic gradient was tested against 1e−6m central coordinate and energy differences over all static hinges, with predeclared abs1e−6 + rel1e−5 tolerance. Observed maximum angular gradient error3.65e−10 rad/m, energy gradient error6.86e−8 (numeric force units), net gradient8.88e−16, rotational moment1.90e−15. A proper rigid rotation and translation preserve energy/angle and transform gradients. Static flat angle zero; independent isolated +/−170° (not a full projected coupon or CCD claim) passed derivative check. Coincident edge, collinear triangle, NaN and branch-cut π ambiguity correctly reject 4/4. No clamping.

## Actual one-second release

All models start at the identical +15° center fold, zero velocity, left column three fixed. Zero gravity, wind, air drag, damping: no physical dissipation prescribed. Same 1/144s timestep and 8 solver sweeps. Metrics keep the prior .92–1.08 edge/face ratio, .98–1.02 total area, .1mm pins, exact dyadic projected graph certificate for every represented linear segment; no thickness or general contact solver. Diagnostic upper bound 1.05× **each model's own initial accounted energy** (ours). Accounted energy = K + finite-compliance shear + bend; hard structural compliance zero, so actual hard residual separately recorded, never assigned a fictitious energy. A failure stops that model and no tuning/retrial.

| result | old ring-2 | unit dihedral | rest-metric weighted angle |
|---|---:|---:|---:|
| actual tick count incl. t0 | 2 (HOLD) | 3 (HOLD) | **145 (numeric coupon pass)** |
| first energy hold tick | 1 | 2 | none |
| initial accounted energy J | 1.17361 | 9.25550 | 9.25550 |
| max energy / initial | 6.97234 | 1.09631 | 1.01734 |
| final energy J | 8.18281 | 10.14691 | 1.53637 |
| endpoint/final time s | .006944 | .013889 | 1 |
| max step mm (different observed horizons) | 1.841 | 12.597 | 12.284 |
| wall (s) | .055 | .113 | 16.103 |

At first old failure K=.07879, ring bend=.83749, shear=7.26653 J. At second unweighted failure K=2.15431, angle=3.95637, shear=4.03623 J. Both fail the declared energy diagnostic before broad material or exact graph/pin failure. This is a finite-iteration coupled constraint diagnostic, not actual real-world energy generation. Weighted candidate 145/145 all material and graph checks, pin0, edge .998237–1.001398, face .996987–1.002074, area .999900–1.000126. Yet large numerical damping remains: energy falls to **16.6%** of its own initial value by t=1 even with specified physical damping=0, so the method is not a physically validated material or general stability pass.

All actual scalar records, static values, derivative results, rest/source hashes and raw data checksums in [evidence](qa/controlled-curtain-s7-coupon-20261225.json). Raw arrays local only. Source SHA256 839a321be46a18cbeb32cec9703dcc8799e8efeb7477eb72e1db6006fb5aa5cb. Reproduction (only on explicit decision): `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/probe_s7_bending.py --output NEW_DIR` using the already-present NumPy/Pillow B0 tooling. Actual overall wall17.709s, peak32592 KiB; no render or full curtain. No added dependencies or costs.

Decision: **only the metric-weighted hinge is a research candidate for a future separately authorized comparator**, not an adopted cloth solver. Worst faults (1) 83.4% numerical dissipation, no real measured textile constitutive data or directional calibration, (2) old anchor differs away from +30° and orthogonal direction/curvature, (3) no full mesh performance, general self-contact, thickness, dynamic realism or art validation.
