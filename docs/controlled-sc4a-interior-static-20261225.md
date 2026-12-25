# SC4A-interior: one strict static feasibility certificate

**PASS: one static endpoint and its represented remainder/outer
chords satisfy the complete declared geometry and numeric screen.**
No state was accepted into a simulation, no actual motion/production
solver or six-tick result is claimed. Previous SC4A remains HOLD.
No retry, post-solution geometric nudge, change to physical gate,
new simulation, rendering, or publication.

## Independent stronger exploration policy

The actual SC3B remainder is frozen as in SC4A: fraction begin
0.0627288818359375, duration 0.006508827209472656 s, event position and
velocity, rejected endpoint, fixed driver pins, original material and
contact sets. Source SHA and saved arrays are read back exactly; the
original 210 candidate pairs, 257 leaves, certified lower clearance
2.006211200808395 mm and every integer axis are reproduced, as are
1888 original leaf rows (768 zero-time, 314 all fixed, 508 distinct
variable rows) and 776 optimizer constraints.

Numerical policy fixed before the single solve. The original independent
normalized primal/KKT tolerance tau=1e-8 defines a stronger search
target lower_g >= 2*tau; every lower_g is a conservative residual bound
on represented binary coordinates. The strengthened primal deficit
must remain <=tau and every final exact lower bound must be >=tau.
Thus the original physical residual is positive; 2*tau is a
predeclared numerical contract, not fitted to prior deficits.
The physical guard remains exactly 2.001 mm, nominal thickness 2 mm,
and every original .92–1.08 edge/face/.98–1.02 area limit, step, pin,
clock and independent contact gate is unchanged. Fixed/t0 rows use
the unchanged original exact sign/squared comparisons.

Exact rational arithmetic for represented coordinates, edge min
(clamped exact rational; coincident case handled), face cross
products/Bernstein quantities and contact integer dot products.
Square-root bounds are proven by comparing exact squares; each
float residual is outward rounded down by an exact rational comparison.
The canonical per-axis bound takes the strongest conservative exact
bound across all corresponding original leaf endpoints. The original
analytic Jacobian is the derivative of the nominal continuous constraint,
used to propose SQP steps; no claim that it differentiates the tiny
outward-rounding step function. The final exact unchanged leaf check
and independently fresh complete chord/material/static gates do not
trust the optimizer. See Shewchuk 1997
https://people.eecs.berkeley.edu/~jrs/papers/robust-predicates.pdf#page=1,
Rump 2010 https://www.tuhh.de/ti3/rump/intlab/ActaNumerica2010.pdf#page=12,
and SciPy optimizer documented termination criterion
https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html
(read 2026-12-25).

## Actual one-thread result

- Exact square enclosure 6, float lower-bound conversions 4, edge min
  branches 4 all pass. Analytic directional comparison near active
  bounds max 3.5863e-10. Frozen old contact rows and source identical.
- One SLSQP 5 iterations/8 evaluations, 0.3533 s solve.
  Max normalized stationarity 1.34929e-9, strengthened primal max
  violation 1.98235e-15, dual 0, complementarity 6.01755e-15.
  All 776 exact original lower bounds >=tau; smallest
  1.999999801765114e-8, no negative residuals. Nominal minus rigorous
  lower maximum 2.84217e-14. Search target permits only the already
  declared KKT residual while retaining a strict positive original bound.
- Edge minimum .847179065 (rejected endpoint) -> .9207480684.
  Face minimum .830429376 -> .9200000199999984; outer face
  .9200000199999993. Upper unchanged edge 1.065487567 and face
  1.065543689; total area .996916547. All old material gates pass.
- All original frozen 257 leaves exact pass, minimum certified
  axis clearance 2.0010000225000003 mm. Fresh complete exact
  remainder/outer certificate passes, independent lower bounds
  2.0010000225001256 mm / 2.0315445988413005 mm, 210 candidates
  each, 257/219 leaves. Static finite audit crossing/overlap/unresolved
  all zero. This is certified represented chord, not unseen solver path
  or arbitrary physical thickness/shell proof.
- Pin/clock errors zero, remainder step 4.758134 mm, outer 4.740162 mm,
  secant displacement integral error 4.34e-19 m.
  Added free kinetic change -4.4347180e-5 J, estimated pin work
  +4.3437417e-5 J; difference -8.7784597e-5 J, noninjective within
  numerical diagnostic. Added velocity correction max .169174 m/s,
  free impulse residual 4.962e-13 Ns, total reaction residual
  7.451e-14 Ns. No calibrated internal energy or physical motion claim.
- Same t9–13 prefix maxima accel 178.084247 vs SC1 ON 207.158163 m/s²;
  jerk 25042.981704 vs 31510.521641 m/s³ (all and free). Lower than
  reference maxima, not a natural-drape or visual assessment.
- Total actual wall 1.9543 s, CPU 1.9458 s, max RSS 73,840 KiB.
  Old SC4A was 1.566 s and HOLD; no change to that record.

## Exact private SHA-256

- source 88b76d96077ef2887b93c370baf84fa621b017ed1aee817a00cb783172fac740
- actual-interior/evidence.json 7ac97dafee2d4c0a7dc68d1bb16af568372f333ba4427e8977f8e638f7669f78
- actual-interior/unaccepted-static-candidate.npz 38178d282cffb177d5a0c160c60f1c7bb372bd1c3d265d0a81c4f1d4b2495f93
- unchanged input SC4A static-input.npz bc6dfb1cd54d7f614d090b6b8ff6e81972bcb38fe83f0d16fd6ed62da11c2bbd
- unchanged SC4A frozen-certificates.json 9b38776a35a25d03b8c9ac4f5d8a682f6d80cfa7b2f6d4163adddce65c145830

Decision: static numerical feasibility demonstrated on the one saved
rejected remainder only. Physical response/continuation remains HOLD;
an independent reviewer should reproduce the strict finite proofs.

## Independent exact readback (no re-solve)
The prior SC4A failed remains failed. New stricter-search policy was frozen before calculation using original normalized primal tolerance τ=1e−8, not observed rounding deficit. Physical gates unchanged. Exact source and original input/frozen data hashes independently verified; both original and candidate pins/prefix exact. All 1888 frozen rows, 1082 fixed/zero, 508 variable, 210 pairs/257 leaves partition complete, dot² strictly above old minimum; minimum exact frozen gap2.0010000225000003mm. Independent integer isqrt enclosure 2^-160 of all776 variable residual bounds min1.9999998094117586e−8≥τ, all fixed material constraints original pass. Actual edge .920748068, face .9200000199999981/.9200000199999993, total .9969165474336307. Fresh all eligible exact verification remainder/outer independent lower2.001145393/2.001330172mm, strict0; independent KKT station~1.34929e−9. This is **strict static local feasibility PASS**, not an actual accepted state, dynamics, energy or a complete waveform: candidate changed by 1.101124mm from rejected q*, equivalent secant only. Source archive and original data losslessly compressed (.npz.gz and .json.gz). All earlier real motion remains HOLD. No render, no production, no re-solve. 
