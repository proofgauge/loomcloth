# Frozen small F4 raw chart geometry and modal audit — 2026-12-25
Read-only independent actual evaluation of frozen coordinates/angles and stored matrices. 9.376 s CPU1, 165 exact array receipt checks, all nine original modal arms and combined raw agree. No original solver, previous runner, original gradient/Hessian assembler import, angle integration or shape generation. Old HOLDs and original all-DOF failure unchanged.

## Proven exact missing boundary term, no threshold relaxation
For arbitrary nonhomogeneous test displacement, ∫_0^L δz(s) ds = L δz(0) + ∫_0^L (L−s)δz_s ds by integration by parts. Therefore gravity virtual work per full width is −qwL δz(0) − qw∫(L−s)δz_s ds. Existing reduced expression in reference.py lines 358–366 includes second integral inside Ce/Rtheta and the actual slope/moment boundary term but not −qwL δz(0). It is correct for homogeneous clamp variations, incomplete for the explicitly required all-DOF comparison. Width Legendre integral gives only P0; only top value z flat coefficient index2=(s-value0,width0,z) gets −W where W=qLw=1.1904435e-5 N. All nine actual g−g_reduced vectors have exactly this dominant component to ~1.8e-19 N, all free max2.29760e-19 N. Analytical addition −W to a separate diagnostic reduced-vector copy yields full maximum2.29760e-19 N. No actual array, source or original threshold was changed; original all-DOF comparison still fails as implemented. Direct support/rigid force and moment agree with physical reactions, so the issue is mathematical missing nonhomogeneous boundary term in test formulation, not a new physical equilibrium failure. Do not hide it by comparing only free DOFs or setting tolerance ≥W.

## Full independent virtual work/Hessian
Source raw total energy uses low-strain secant F4 constitutive surrogate, not measured compression/true historical heavy curtain. At frozen width-uniform H_s=e*tau, H_t=e_y, H_ss=e_s*tau+K*n, K=e*theta_s. Express virtual V_s in local triad (a,b,c), V_t=(d,e_t,f), V_ss=(A,B,C), V_st,n and V_tt,n. Independent variations dKss=C−e_s*c/e, dKst=n·V_st, dKtt=n·V_tt. The second curvature variation is 2 e_s*b*f/e +2e_s*c*a/e²−K(c²/e²+f²)−2c A/e−2f B, from exact derivative of unit cross product. Thus full Hessian is membrane strain, shear and prestress plus Bs dKss² +4D dKst²+Bt dKtt² + Bs K δ²Kss. Source direct gravity linear in displacement. Independently evaluated frozen angle exact cache membership, scalar algebraic root with explicit correction, independent Hermite polynomial derivatives, width Gauss10 tensor Gram on all nine fixed existing s quadrature nodes. All raw H matrix relative difference ≤6.362e-15, direct physical g≤2.796e-19 N, reduced g≤8.705e-20 N, total energy partition differences≤6.62e-24 J. No original material_tensor or assembler used. All free L2/W1.809e-11..8.726e-11, discrete scaled minimum eigenvalues n8p2 4.5379553e-7, n16p2 1.1385464e-7, n8p4 4.5379553e-7; all >1e-8 and quadrature differences≤2.90e-14. All force/energy quadrature thresholds pass. Support −W and moment ~3.54361083527e-7 Nm match independent gravity; all original all-DOF weak_pass remain false. These are finite-basis stability of frozen static state and diagnostic mathematical correction only, not continuum stability or physical motion acceptance.

## Continuous and represented actual geometry
Frozen moment Bernstein controls, exact primitive and derivative bounds independently re-derived. Previous correction certificate interval records locked, sampled angle cache counts/containment and 265 saved exact query bounds checked. Independent exact 4187-interval midpoint construction with dyadic 2^-80 outward rounding reproduces every stored actual row coordinate enclosure and proxy0.5059868nm, no geometry new output. Previous continuous correction certificate is accepted as its locked interval source, not a fresh solver proof. Exact pair distances across all 1771 nonincident closed planar triangles independently checked via separating-axis strict separation and finite point-edge projection; all squared distance records exact, shared vertex/edge counts167/78, min ref2.080125736mm. All 114 dedup edges and 16 row norms exact minimum/maximum over flat-to-same-chart affine chord; all64 face actual cross product vectors affine because width remains unchanged, true squared area min/max independent and enclosed by original quartic certificates, total endpoint ratio exact rational; entire metric scalar vector exact match. 
Cone/tube proof: actual homotopy tangent x>=m=.9827481, |z|<=D=.18575, min tangent-direction cosine c=.9310133. For s2>s1, projection of centerline displacement on tangent at s1 at least m*c*Δs; for normal offsets with halfthickness d=.2195mm, contribution ≥−d Utheta Δs (η terms at s1 perpendicular), so tube margin m*c−d*Utheta=.91286875>0. Width t independent, at equal s normal offsets distinct, hence injectivity for this chart family only. Curve separation1.90321435mm minus full thickness1.46421435mm, rounded-node clearance proxy1.90321334mm, P1 min gap2.04434724mm. Exact represented P1 monotone x, row-wise width axis orthogonal; singular values each triangle are row axial stretch and 1, hence true angle lower bound33.5256°>20 (stronger than original rest angle). Actual max flat-to-chart step8.35409mm≤12.5mm. No actual thick mesh/caps export or arbitrary time/path/contact proof.
 
All geometry and independent modal diagnostics support the small static raw F4 equilibrium reference under this law, but formal original aggregate HOLD preserved. This is not a full validated cloth/curtain, not nonlinear dynamics, tear or collision-response, no art or historical material claim. No new source changes, no geometry or re-execution; potential corrected formula adoption requires a separately approved scoped test preserving original failure.

## Exact independent stdout
```json
{
  "scope": "geometry and finite modal diagnostics PASS, unchanged original all-DOF IBP gate HOLD; no solver",
  "raw_array_receipts": 165,
  "raw_hashes": {
    "loomcloth-frozen-geometry-modal-private-20261225/actual/geometry-raw.npz": "3fb663e23964c2d085eaedcea5eb0d1d552c14b382ac7e748d2d8f78b9eb5ead",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/full-weak-raw.npz": "dd0ba1ed9c7274f1a019c805ca87af0059355c9e9550504bb3fac9d9d14ccf86",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/input-readback-raw.npz": "b57ea0321733a0d124a1780c78be79ca338ee6f2f0256d316975643ec75d6af9",
    "loomcloth-moment-readback-private-20261225/actual/theta-cache-raw.npz": "574764b8be845552f7bbf374d5d4b0f919350fc8879fc335c6406aab0c77b4f9",
    "loomcloth-moment-readback-private-20261225/actual/correction-certificate-raw.npz": "65353926196f62ae7e0280ab9ca7d8c90261d8499ce44b3082a260f0af32c498",
    "loomcloth-moment-readback-private-20261225/actual/root-raw.npz": "ca8563c1862305a8cf556f09f0d98f20174ea924a3f4393650ca583169917382",
    "loomcloth-moment-readback-private-20261225/actual/geometry-nodes-raw.npz": "c43405a5e8307bdac471874108e2837f64e9a1bafe97664b7ebe38c54d60b37a",
    "loomcloth-moment-primary-strip-private-20261225/actual/mu-raw.npz": "26ffef286371e2e2f1d0325dba0f1a126ff0b882733391c7839336149171ed0c",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p2_q8-raw.npz": "11cef45dadaa1fd99ac3e639ce06bdfe00534b2b4c5923b9c7e4d4c642509585",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p2_q16-raw.npz": "1028290f7c1b4027df6773f3787ed345b26b7605cd063b1c39b408e915524581",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p2_q32-raw.npz": "561b443312961752e5d78f66bcd6f9b33ab3912ee952a541068d34305a39a79d",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n16_p2_q8-raw.npz": "782c6e6782d605843700cb5d922433c7d836c598a3f99c06b6bc229fa0ddf213",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n16_p2_q16-raw.npz": "20a4a7d1aafc90af62f1ad0c8c0859113a2b84c0d0f541459c9ec39c9752df78",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n16_p2_q32-raw.npz": "d8efa947702962ba79c30ae8f649f1b1165616ebafa25a39cf73d06e5a49f53f",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p4_q8-raw.npz": "b4d527102eb331900688417449a624ecf028197cddf86a0a65822126815e576f",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p4_q16-raw.npz": "9e1c52f58e0d3c81283c2af8b656c17eca5f222f261589edf9a4a4c3baffb9b1",
    "loomcloth-frozen-geometry-modal-private-20261225/actual/n8_p4_q32-raw.npz": "c451581f7fb03daaa322f24facac75952cdaa4aff077359cf079bb1abb5d48f6"
  },
  "geometry": {
    "intervals": 4187,
    "ref_pairs": 1771,
    "edges": 114,
    "exact_faces": 64,
    "proxy_bound_m": 5.059867623958512e-10,
    "tube_margin": 0.9128687535940508,
    "ref_min_gap_m": 0.0020801257358446087,
    "curve_gap_m": 0.0019032143511347654,
    "surface_gap_minus_thickness_m": 0.0014642143511347655,
    "P1_gap_m": 0.0020443472420514095,
    "P1_angle_lower_deg": 33.52562041641495,
    "step_m": 0.008354091490718406,
    "exact_metrics_match": true
  },
  "modal": {
    "n8_p2_q8": {
      "weakL2_W": 5.811210885298575e-11,
      "original_IBP_error_N": 1.1904434999999993e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 3.9776115017110725e-20,
      "corrected_formula_diff_N": 3.9776115017110725e-20,
      "independent_direct_g_N": 9.486769009248164e-20,
      "independent_reduced_g_N": 3.803058753782486e-20,
      "independent_H_relative": 1.902387401894263e-15,
      "energy_error_J": 0.0
    },
    "n8_p2_q16": {
      "weakL2_W": 4.287724279111149e-11,
      "original_IBP_error_N": 1.1904435000000022e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 9.124230486516938e-20,
      "corrected_formula_diff_N": 9.124230486516938e-20,
      "independent_direct_g_N": 9.147955830346444e-20,
      "independent_reduced_g_N": 2.0982393124316936e-20,
      "independent_H_relative": 5.435392576840764e-16,
      "energy_error_J": 6.617444900424222e-24
    },
    "n8_p2_q32": {
      "weakL2_W": 1.808626321911231e-11,
      "original_IBP_error_N": 1.1904434999999905e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 2.051303054590741e-19,
      "corrected_formula_diff_N": 2.051303054590741e-19,
      "independent_direct_g_N": 1.8973538018496328e-19,
      "independent_reduced_g_N": 4.3522073238329894e-20,
      "independent_H_relative": 2.445926659578339e-15,
      "energy_error_J": 0.0
    },
    "n16_p2_q8": {
      "weakL2_W": 7.909722350165465e-11,
      "original_IBP_error_N": 1.1904434999999954e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 7.74238425000714e-20,
      "corrected_formula_diff_N": 1.0842021724855044e-19,
      "independent_direct_g_N": 1.6432439176733427e-19,
      "independent_reduced_g_N": 7.606117507565445e-20,
      "independent_H_relative": 1.3000489109804477e-15,
      "energy_error_J": 0.0
    },
    "n16_p2_q16": {
      "weakL2_W": 8.726217630851419e-11,
      "original_IBP_error_N": 1.1904434999999922e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 7.56381735772309e-20,
      "corrected_formula_diff_N": 7.792703114739563e-20,
      "independent_direct_g_N": 2.0328790734103208e-19,
      "independent_reduced_g_N": 4.196478624863685e-20,
      "independent_H_relative": 3.6429192995512944e-16,
      "energy_error_J": 0.0
    },
    "n16_p2_q32": {
      "weakL2_W": 5.869690831331845e-11,
      "original_IBP_error_N": 1.190443499999983e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 2.297598548356524e-19,
      "corrected_formula_diff_N": 2.297598548356524e-19,
      "independent_direct_g_N": 2.795208725939191e-19,
      "independent_reduced_g_N": 8.704414647666499e-20,
      "independent_H_relative": 1.3000489109804477e-15,
      "energy_error_J": 0.0
    },
    "n8_p4_q8": {
      "weakL2_W": 5.811210885298575e-11,
      "original_IBP_error_N": 1.1904434999999993e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 3.9776115017110725e-20,
      "corrected_formula_diff_N": 3.9776115017110725e-20,
      "independent_direct_g_N": 9.486769009248164e-20,
      "independent_reduced_g_N": 3.803058753782486e-20,
      "independent_H_relative": 4.567230998220909e-15,
      "energy_error_J": 0.0
    },
    "n8_p4_q16": {
      "weakL2_W": 4.2877242791111546e-11,
      "original_IBP_error_N": 1.1904435000000022e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 9.124230486516938e-20,
      "corrected_formula_diff_N": 9.124230486516938e-20,
      "independent_direct_g_N": 9.147955830346444e-20,
      "independent_reduced_g_N": 2.0982393124316936e-20,
      "independent_H_relative": 2.1205001063168653e-15,
      "energy_error_J": 6.617444900424222e-24
    },
    "n8_p4_q32": {
      "weakL2_W": 1.8086263219112454e-11,
      "original_IBP_error_N": 1.1904434999999905e-05,
      "missing_boundary_index": 2,
      "free_IBP_error_N": 2.051303054590741e-19,
      "corrected_formula_diff_N": 2.051303054590741e-19,
      "independent_direct_g_N": 1.8973538018496328e-19,
      "independent_reduced_g_N": 4.3522073238329894e-20,
      "independent_H_relative": 6.361500318950546e-15,
      "energy_error_J": 0.0
    }
  },
  "support": {
    "n8_p2": {
      "min_scaled_eig": 4.5379553038385536e-07,
      "actual_scaled_quad_diff": [
        1.84294315783149e-14,
        2.140080515913165e-14
      ],
      "force_N": [
        -2.7681460232744162e-17,
        0.0,
        -1.1904434999989891e-05
      ],
      "net_N": [
        0.0,
        0.0,
        -1.1904435000000001e-05
      ],
      "moment_Nm": [
        6.195270858816728e-25,
        3.5436108352697415e-07,
        -1.440597714291484e-36
      ],
      "force_quad_diff_N": 3.459213735159598e-16,
      "energy_quad_diff_J": 6.617444900424222e-24
    },
    "n16_p2": {
      "min_scaled_eig": 1.1385463956123267e-07,
      "actual_scaled_quad_diff": [
        1.9057571319178636e-14,
        2.0862721156600714e-14
      ],
      "force_N": [
        -1.0177947894207673e-17,
        0.0,
        -1.190443500000045e-05
      ],
      "net_N": [
        0.0,
        0.0,
        -1.1904435e-05
      ],
      "moment_Nm": [
        6.195270858822222e-25,
        3.543610835269946e-07,
        -5.296777544805228e-37
      ],
      "force_quad_diff_N": 8.065857475943682e-16,
      "energy_quad_diff_J": 3.308722450212111e-24
    },
    "n8_p4": {
      "min_scaled_eig": 4.5379552985736064e-07,
      "actual_scaled_quad_diff": [
        2.4399397892445896e-14,
        2.891556762099064e-14
      ],
      "force_N": [
        -2.7681460232744162e-17,
        0.0,
        -1.1904434999989891e-05
      ],
      "net_N": [
        0.0,
        0.0,
        -1.1904435000000001e-05
      ],
      "moment_Nm": [
        6.195270858816728e-25,
        3.5436108352697415e-07,
        -1.440597714291484e-36
      ],
      "force_quad_diff_N": 3.459213735159598e-16,
      "energy_quad_diff_J": 6.617444900424222e-24
    }
  },
  "source_W": 1.1904435e-05,
  "elapsed_s": 9.376346937002381
}

```
