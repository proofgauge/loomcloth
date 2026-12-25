# Vertical F4 V0/V1 independent saved-only audit — 2026-12-25
All 37 manifest files, 173 raw array descriptors and content hashes, source law and plan, all 16128 accepted stored integration steps verified in 1.788 s CPU1. No original solver, code import, mode solve, time integration, geometry generation, or rendering. Eigenvalues/Cholesky on stored matrices are verification only. Existing original result unchanged; scoped numerical PASS.

## Independent analytic static check
Exact vertical shape H=(0,t,z), z=s+q(Ls-s²/2)/Ys, q=sigma*g, longitudinal tension N=q(L-s), curvature vanish because H_ss is tangential, width/shear zero. Free end N=0, direct raw first variation integrated in s gives the top reaction. Upper orientation clamp only x slope, all top translations fixed, other slopes and sides free. Reconstructed actual raw Hessian in 2D using the full analytic Cartesian second variation:
Ys Vs_z² + Yt Vt_y² + G(Vs_y/ell+Vt_z)² + (N/ell)(Vs_x²+Vs_y²) + Bs(Vss_x−ell'/ell Vs_x)² + 4D Vst_x² + Bt Vtt_x², and consistent rest-mass Gram sigma*∫basis_i*basis_j. Independent tensor Gauss20×6 on same material cells, no original derivative assembly. All six original quadrature H/M/g arms agree (K relative max4.55e-15; M1.203e-15; g2.185e-14N). Full constrained matrices SPD; finite scaled eig margins .00503/.00127956 with differences below 6e-12. Actual stored base has exact zero x and width P1 only. Independent quadrature along actual binary base U_m6.47380203484099e-7 J, U_g−.014286616760406972 J; exact analytical w*q²L³/(6Ys)=6.47380203485396e-7 J and −q*w*(L²/2+qL³/(3Ys))=−.014286616760406974 J. These are independently accounted missing static potential portions, original raw omission remains documented. Rigid translation mass .004854 kg, load .04761774 N, moment and IBP/reaction gates all reproduced.

## Modal and time checks
Seven complete saved eigensystems K/M SPD, all positive, mass ortho max8.9922e-10 (Ritz24 near 1e-9 gate), independently stricter vector-relative eigen residual max1.104e-8 (1e-7 unchanged); full16 target7.478e-10. FE32 and independent Ritz24 match, material-space MAC and full mass projection reproduced. Actual .777106774 Hz full16 target, MAC .999995376, outside width-uniform x subspace mass6.649e-20. Finite modal stability only, not all-mode continuum.

All 12 actual saved traces, 16128 steps with exact common144 frame outputs + separate t6 state. All held top coefficients exactly zero; Newmark discrete update identities checked on every saved coefficient state. Full mass/stiffness force residual max1.517e-20N; recomputed energy arrays exactly same. Max nonzero drift8.805e-15. Full eigenpair independent cosine reference from initial vector includes actual static residual. Probe error finest21.5152nm, ratios3.998365/3.999590; full coefficient signed and half amplitude symmetry checked. No force reset, no dynamic solver reexecution, and no assertion this linearized system describes nonlinear folded cloth.

## Geometry scope and extra P1 angle proof
Exact binary represented base derivative difference relative to analytic vertical law ≤7.20e-15 and second derivative ≤3.86e-13, within original 1e-12 conservative arithmetic allowance. Exact rational re-evaluation of maximum all stored absolute coefficients yields same original derivative hull bounds for all affine substep and 24 fps chord interpolants: derivative bounds apply to any convex combination of endpoint coefficients. Piecewise cubic Hermite is C1 across s interfaces and width polynomial smooth; n remains continuous with positive cross magnitude. On convex material box (s,t,eta), ||D(H+eta*n)-R||2 is bounded by sum of deviation column norms including geometric normal derivative terms and d=.2195mm. Max .015181255, global bi-Lipschitz lower .984818745 from integrated derivative along line in convex domain, hence finite-thickness injectivity for manufactured chart across all declared affine time paths. This is not a certificate for arbitrary time interpolation or true nonlinear solved trajectory.

P1 proxy sampled on fixed rectangular ds=L/32, dt=w/2 grid, diagonal fixed. Axis-aligned leg secant derivatives bounded by same E,T, convex domain ensures global piecewise linear bi-Lipschitz lower. Edge bounds [.99499458,1.00500542], face area bounds squares; all old exact decimal AND represented binary edge/area/total constraints satisfied with room. Min nonincident rest triangle distance conservative min(ds,dt)/2 based on regular lattice and no shared vertex, transformed lower≥9.32807mm and >2*thickness radius. Independent actual angle lower arcsin((lo/hi)^2*sin(rest min angle)) ≥36.0227°, stronger than just source rest angle, no change of gate 20°. All displayed frame displacement chord bounds also preserved. No actual thick exported P1 mesh or test of collision response/obstacles, only analytic proxy definition. Independently unverified synthetic FD rerun (stored preflight hash verified); no material coefficient calibration, no actual tears, wind, heavy curtains, visual acceptance or historic textile. All prior unrelated HOLDs unchanged.

## Exact independent stdout
```json
{
  "scope": "bounded near-flat vertical F4 linearized coupon; no general cloth/tear/contact/actual render",
  "manifest_files": 37,
  "array_checks": 173,
  "steps": 16128,
  "source_weight_N": 0.04761774,
  "mass_kg": 0.004854000000000001,
  "static": {
    "8": {
      "relative_K": 3.80473727592704e-15,
      "relative_M": 1.2027218166458335e-15,
      "force_diff_N": 1.7735812818386876e-14,
      "absolute_energy": [
        6.473802034840283e-07,
        -0.01428661676040697
      ],
      "analytic_energy": [
        6.473802034853963e-07,
        -0.014286616760406974
      ],
      "scaled_K_min": 0.005030387090065868,
      "scaled_quadrature_difference": 5.674542694216534e-12,
      "base_derivative_exact_error": [
        3.660533856310018e-15,
        9.761423616826717e-14
      ]
    },
    "16": {
      "relative_K": 4.544227631984638e-15,
      "relative_M": 1.2027218166458335e-15,
      "force_diff_N": 2.1841903286023978e-14,
      "absolute_energy": [
        6.473802034840986e-07,
        -0.014286616760406972
      ],
      "analytic_energy": [
        6.473802034853963e-07,
        -0.014286616760406974
      ],
      "scaled_K_min": 0.0012795637459770979,
      "scaled_quadrature_difference": 2.4146586388505607e-12,
      "base_derivative_exact_error": [
        7.196344880509933e-15,
        3.8594957011291217e-13
      ]
    }
  },
  "modal": {
    "fe8": {
      "min_eigenvalue": 23.997383540677145,
      "max_eigenvalue": 29132.759262172247,
      "frequency_Hz": 0.7796542991384968,
      "mass_orth_error": 1.2212453270876722e-15,
      "vector_rel_resid_max": 3.194626253810913e-14,
      "first_vector_rel_resid": 3.194626253810913e-14,
      "producer_fro_rel_resid_max": 4.3163727788361817e-16,
      "MAC": 0.9999466300420811
    },
    "fe16": {
      "min_eigenvalue": 23.840816568382294,
      "max_eigenvalue": 180580.31387934004,
      "frequency_Hz": 0.7771067741482427,
      "mass_orth_error": 1.9984014443252818e-15,
      "vector_rel_resid_max": 1.4617695002128856e-13,
      "first_vector_rel_resid": 1.4617695002128856e-13,
      "producer_fro_rel_resid_max": 3.219315035422299e-16,
      "MAC": 0.9999953760166566
    },
    "fe32": {
      "min_eigenvalue": 23.775203782800602,
      "max_eigenvalue": 1477493.373230535,
      "frequency_Hz": 0.776036691885626,
      "mass_orth_error": 2.4424906541753444e-15,
      "vector_rel_resid_max": 1.3228514810853361e-12,
      "first_vector_rel_resid": 1.3228514810853361e-12,
      "producer_fro_rel_resid_max": 4.678629405240855e-16,
      "MAC": 1.0
    },
    "ritz16": {
      "min_eigenvalue": 23.76473893997219,
      "max_eigenvalue": 312311.46780177084,
      "frequency_Hz": 0.7758658837629635,
      "mass_orth_error": 3.207167864616167e-11,
      "vector_rel_resid_max": 8.699506240171637e-10,
      "first_vector_rel_resid": 1.4383879610700488e-14,
      "producer_fro_rel_resid_max": 1.3288538628478766e-15,
      "MAC": 0.9999997133366221
    },
    "ritz24": {
      "min_eigenvalue": 23.75092720594663,
      "max_eigenvalue": 5971846.868105972,
      "frequency_Hz": 0.7756403897924469,
      "mass_orth_error": 8.99219254613115e-10,
      "vector_rel_resid_max": 1.1035981726085545e-08,
      "first_vector_rel_resid": 1.3868679508660339e-13,
      "producer_fro_rel_resid_max": 1.027461677389927e-14,
      "MAC": 0.9999993840432647
    },
    "full8": {
      "min_eigenvalue": 23.997383544230843,
      "max_eigenvalue": 706625325.2650666,
      "frequency_Hz": 0.7796542991962252,
      "mass_orth_error": 3.774758283725532e-15,
      "vector_rel_resid_max": 9.99192535012362e-10,
      "first_vector_rel_resid": 5.616706599687437e-10,
      "producer_fro_rel_resid_max": 7.968763879683172e-16,
      "target_index": 0,
      "cluster": [
        0
      ],
      "out_of_subspace_mass": 6.217396041037346e-20,
      "MAC": 0.9999466300410768,
      "target_Hz": 0.7796542991385389
    },
    "full16": {
      "min_eigenvalue": 23.840816568788824,
      "max_eigenvalue": 2811791130.9927373,
      "frequency_Hz": 0.7771067741548683,
      "mass_orth_error": 3.1086244689504383e-15,
      "vector_rel_resid_max": 1.4785866017914032e-09,
      "first_vector_rel_resid": 7.478249619886136e-10,
      "producer_fro_rel_resid_max": 6.198063778218901e-16,
      "target_index": 0,
      "cluster": [
        0
      ],
      "out_of_subspace_mass": 6.649286298277311e-20,
      "MAC": 0.9999953760166989,
      "target_Hz": 0.777106774148209
    }
  },
  "temporal": {
    "96_zero": {
      "steps": 576,
      "force_N": 3.86399848595356e-26,
      "Newmark_x_m": 8.332343311396937e-30,
      "Newmark_v_m_s": 3.1554436208840472e-30,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 0.0,
      "probe_error_m": 1.1648450200312524e-18,
      "max_displacement": 6.328534693431487e-18,
      "J_upper": 0.0004079474489429995,
      "P1_edge": [
        0.9998640464219827,
        1.0001359535780174
      ],
      "P1_gap_m": 0.009373725435206088,
      "actual_P1_angle_lower_deg": 36.846538870483066
    },
    "96_pos": {
      "steps": 576,
      "force_N": 1.3711345833678987e-20,
      "Newmark_x_m": 9.277657750394758e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 5.097484056921873e-15,
      "probe_error_m": 3.4406753915676367e-07,
      "max_displacement": 0.00012524859845352722,
      "J_upper": 0.01518125522229302,
      "P1_edge": [
        0.9949945797634899,
        1.0050054202365102
      ],
      "P1_gap_m": 0.009328074185282717,
      "actual_P1_angle_lower_deg": 36.02274423492339
    },
    "96_neg": {
      "steps": 576,
      "force_N": 1.3711345833678987e-20,
      "Newmark_x_m": 9.277657750394758e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 5.097484056921873e-15,
      "probe_error_m": 3.4406753915676367e-07,
      "max_displacement": 0.00012524859845352722,
      "J_upper": 0.015181255222293022,
      "P1_edge": [
        0.9949945797634899,
        1.0050054202365102
      ],
      "P1_gap_m": 0.009328074185282717,
      "actual_P1_angle_lower_deg": 36.02274423492339
    },
    "96_half": {
      "steps": 576,
      "force_N": 6.855672916839493e-21,
      "Newmark_x_m": 4.638828875197379e-21,
      "Newmark_v_m_s": 1.3552527156068805e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 5.097484056921873e-15,
      "probe_error_m": 1.7203376957838184e-07,
      "max_displacement": 6.262429922676671e-05,
      "J_upper": 0.007782513655947551,
      "P1_edge": [
        0.9974293130927363,
        1.0025706869072637
      ],
      "P1_gap_m": 0.009350899810244402,
      "actual_P1_angle_lower_deg": 36.43154554928762
    },
    "192_zero": {
      "steps": 1152,
      "force_N": 9.985006907834957e-27,
      "Newmark_x_m": 2.092330291582293e-30,
      "Newmark_v_m_s": 6.310887241768095e-30,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 0.0,
      "probe_error_m": 1.0746532594319222e-18,
      "max_displacement": 6.516732672328124e-18,
      "J_upper": 0.0004079474489430029,
      "P1_edge": [
        0.9998640464219827,
        1.0001359535780174
      ],
      "P1_gap_m": 0.009373725435206088,
      "actual_P1_angle_lower_deg": 36.846538870483066
    },
    "192_pos": {
      "steps": 1152,
      "force_N": 1.5167183711772315e-20,
      "Newmark_x_m": 9.343832199399e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 8.80474518922869e-15,
      "probe_error_m": 8.605205014416791e-08,
      "max_displacement": 0.00012524859845340966,
      "J_upper": 0.015181255222285235,
      "P1_edge": [
        0.9949945797634925,
        1.0050054202365075
      ],
      "P1_gap_m": 0.009328074185282741,
      "actual_P1_angle_lower_deg": 36.02274423492382
    },
    "192_neg": {
      "steps": 1152,
      "force_N": 1.5167183711772315e-20,
      "Newmark_x_m": 9.343832199399e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 8.80474518922869e-15,
      "probe_error_m": 8.605205014416791e-08,
      "max_displacement": 0.00012524859845340972,
      "J_upper": 0.015181255222285242,
      "P1_edge": [
        0.9949945797634925,
        1.0050054202365075
      ],
      "P1_gap_m": 0.009328074185282741,
      "actual_P1_angle_lower_deg": 36.02274423492382
    },
    "192_half": {
      "steps": 1152,
      "force_N": 7.583591855886158e-21,
      "Newmark_x_m": 4.6719160996995e-21,
      "Newmark_v_m_s": 1.3552527156068805e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 8.80474518922869e-15,
      "probe_error_m": 4.3026025072083955e-08,
      "max_displacement": 6.262429922670792e-05,
      "J_upper": 0.007782513655943673,
      "P1_edge": [
        0.9974293130927376,
        1.0025706869072624
      ],
      "P1_gap_m": 0.009350899810244414,
      "actual_P1_angle_lower_deg": 36.43154554928784
    },
    "384_zero": {
      "steps": 2304,
      "force_N": 3.871729322824726e-27,
      "Newmark_x_m": 5.300159206953673e-31,
      "Newmark_v_m_s": 6.310887241768095e-30,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 0.0,
      "probe_error_m": 1.1844208063204966e-18,
      "max_displacement": 6.652397397776591e-18,
      "J_upper": 0.00040794744894302645,
      "P1_edge": [
        0.9998640464219827,
        1.0001359535780174
      ],
      "P1_gap_m": 0.009373725435206088,
      "actual_P1_angle_lower_deg": 36.846538870483066
    },
    "384_pos": {
      "steps": 2304,
      "force_N": 1.368487605407729e-20,
      "Newmark_x_m": 9.735088629136583e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 6.8352627126906926e-15,
      "probe_error_m": 2.151521888674733e-08,
      "max_displacement": 0.000125248598453308,
      "J_upper": 0.015181255222268904,
      "P1_edge": [
        0.9949945797634978,
        1.0050054202365022
      ],
      "P1_gap_m": 0.009328074185282791,
      "actual_P1_angle_lower_deg": 36.022744234924716
    },
    "384_neg": {
      "steps": 2304,
      "force_N": 1.368487605407729e-20,
      "Newmark_x_m": 9.735088629136583e-21,
      "Newmark_v_m_s": 2.710505431213761e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 6.8352627126906926e-15,
      "probe_error_m": 2.151521888674733e-08,
      "max_displacement": 0.00012524859845330788,
      "J_upper": 0.015181255222268894,
      "P1_edge": [
        0.9949945797634978,
        1.0050054202365022
      ],
      "P1_gap_m": 0.009328074185282791,
      "actual_P1_angle_lower_deg": 36.022744234924716
    },
    "384_half": {
      "steps": 2304,
      "force_N": 6.842438027038645e-21,
      "Newmark_x_m": 4.867544314568291e-21,
      "Newmark_v_m_s": 1.3552527156068805e-20,
      "energy_recompute_difference_J": 0.0,
      "relative_energy_drift": 6.8352627126906926e-15,
      "probe_error_m": 1.0757609443373664e-08,
      "max_displacement": 6.262429922665723e-05,
      "J_upper": 0.007782513655935554,
      "P1_edge": [
        0.9974293130927403,
        1.0025706869072597
      ],
      "P1_gap_m": 0.00935089981024444,
      "actual_P1_angle_lower_deg": 36.43154554928829
    }
  },
  "time_ratio": {
    "pos": [
      3.998365391415169,
      3.9995898065054387
    ],
    "neg": [
      3.998365391415169,
      3.9995898065054387
    ],
    "half": [
      3.998365391415169,
      3.9995898065054387
    ]
  },
  "most_strict_P1_angle_lower_deg": 36.02274423492339,
  "elapsed_s": 1.7880814919917611
}

```
