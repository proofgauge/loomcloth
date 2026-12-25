# Validated numerical reference cases

**Research only · 2026-12-25.** Two narrowly scoped references, not a general cloth engine. Use [validated-cases.json](validated-cases.json) as the allowlist; no change to Loomcloth's package, public API, presets or renderer.

| Case | Fixed fixture | Recorded result |
|---|---|---|
| [static-raw-f4-strip](https://github.com/proofgauge/loomcloth/blob/e7852a2528aac65b5fa1b3dfa7250a2e762efe7f/research/boundary-complete-comparator-20261225/evidence.json) | 60 × 5 mm, warp along length, horizontal clamp, 2.5% gravity | Scoped static acceptance: 9/9 complete variational comparisons; worst difference 2.30e-19 N. Earlier [raw HOLD](https://github.com/proofgauge/loomcloth/blob/e7852a2528aac65b5fa1b3dfa7250a2e762efe7f/research/frozen-geometry-modal-20261225/RESULT.md) remains unchanged. |
| [vertical-linear-f4-coupon](https://github.com/proofgauge/loomcloth/blob/14431422e90cbd5c00c2fadbcb9fc653c2f36e02/research/loomcloth-vertical-gravity-independent-20261225/EVIDENCE.md) | 600 × 50 mm, full gravity, fixed top, linearized near-flat motion, releases −60/0/+30/+60 µm | Scoped linearized acceptance: all 12 traces / 16,128 internal steps independently read back; fixed 96/192/384 Hz, 6 s, 144 samples at 24 fps and separate t=6 s state. No native video rendered. |

Both use the same surrogate derived from Petrak et al., [Materials 2021, Tables 1–3](https://www.mdpi.com/1996-1944/14/21/6259) (F4 modern wool, 2026-12-25 reference). The FAST secants and effective shear term are not measured local compression/tangent or damping laws; mixed bending coupling and fixture dimensions are authored. No claim about ancient heavy curtain, nonlinear large folds, wind, general finite-thickness collision response, tearing or visual quality. The geometric/finite-modal checks apply only to the specified charts, interpolation and finite spaces.

**Not accepted:** [X1 nonlinear exact-stiff-block](https://github.com/proofgauge/loomcloth/blob/6f958029e6a783df0ddbf9ba2ee607dfd4f9f0e0/research/vertical-exact-stiff-independent-20261225/x1-quick-result.json) (60 µm, 0.5 s). Absolute fine-grid discrepancies improved, but its prescribed time-convergence ratios failed. It is HOLD and must not be used as an accepted trajectory or substitute for the linear coupon.

## Reuse contract

- Index only. Start with the public pinned plans, source, result/evidence and manifest hashes; complete reproduction/independent replay also needs authorized original raw receipts/arrays, not distributed here. A hash alone is not a complete dataset or evidence of a reproduced run.
- Only the listed IDs, dimensions, loads, release amplitudes and discrete rates have acceptance. Future readers must reject unknown schema versions, fields and case IDs, malformed/nonfinite data, missing/or mismatching SHA-256, unexpected dtype/shape and unsupported settings. No fallback or arbitrary parameters. Use bounded, non-pickled numeric arrays; don't fetch or execute untrusted manifest content.
- Timings are actual single-CPU research runs or saved-only audits, not render speed, real-time guarantees or estimates for full clothing/curtains. The static boundary comparator took 0.125 s elapsed; the earlier independent geometry/weak audit 11.569 s. Vertical producer 6.066 s and independent saved-only audit 1.788 s.
- Production integration requires separate review, tests and explicit approval. No automatic promotion of any HOLD.
