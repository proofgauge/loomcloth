# S5D fixed fine-fold + actual coarse differential transport, one combined test

2026-12-25. The [S5C static fine-pleat comparison](controlled-curtain-s5c-fine-fold-20261225.md) passed exact material/shape gates and improved visible fold variation. But [S5C gust excerpt](controlled-curtain-s5c-time-20261225.md) projected the angle field toward fixed bands and almost erased the lower local shape variation. This single authored combination uses the accepted static fine shape and the existing measured *source animation positions*, not a new wind force or physical solver. No parameter search, no physics/tear, no full six-second claim.

Source 48 actual coarse and regenerated fine displays (t4–5.958333s, 24fps) from S5C time evidence, exact raw archive SHA verified. Same mesh connectivity (6,141v/12,000tri), source IDs, rest, UV, fixed top, vertical height and projected thin-graph/arc guards. C1(t4) stored source (not re-generated or retuned), and material-coordinate displacement D(t)=C0(t)−C0(t4). Desired fine pose Q*=C1(t4)+D(t) on the regular 81×61 lattice. One positive scalar root on desired row tangent angles preserves exact original .135m edges and C0(t) actual projected width, same mean depth and y; every x edge positive. At t4 literal source C1 bytes, not a recalculation. Top row fixed exactly, diagonal aux vertices use same interpolation as static C1. No change in gust source strength/clock; no random noise/subdivision/shader alteration. Predeclared local centered peak depth RMS retention≥0.5 of C0 at **both** lower80% and hem, with all old material/finite graph/inter-display chord gates. This is an authored local displacement diagnostic (ours), not measured real cloth dynamics.

## Actual combined numerical result

48/48 samples and represented inter-display chords pass all unmodified geometry/material/arc/top gates. Start t4 C1 byte-identical. Width max error1.07e−14m, per-regular-edge arc relative7.77e−15, mean depth1.11e−16m, max sampled row-root scale step.000789. C1 and S5D have identical static artwork, but S5D preserves a substantial part of the coarse source local movement instead of imposing a fresh fine-mode blend at each time.

| actual row peak centered depth RMS | C0 coarse | prior C1 fine rebuild | S5D composed |
|---|---:|---:|---:|
| 20% (m) | .014530 | .014504 | .014469 |
| 40% (m) | .029696 | .025255 | .028023 |
| 60% (m) | .045192 | .017320 | .038604 |
| 80% (m) | .060498 | .005009 | .050083 |
| hem (m) | .075560 | .001179 | .062494 |

80% and hem retention 82.78%/82.71% of C0, both predeclared thresholds pass; prior fine rebuild only8.28%/1.56%. Centered spatiotemporal direction cosine .999338/.999064 respectively, peak frame timing offset zero. Common depth displacement fraction at lower and hem 96.08%/96.54% (C0 94.36/95.00%, previous C1 almost100%). This is a squared displacement decomposition, **not energy**. All old source row mean motion exactly preserved; no arbitrary exaggeration. It does not establish movement sourced by inertia or gravity.

| actual | S5D |
|---|---:|
| edge ratio min/max | .970363 / 1.034414 |
| face ratio min/max | .999561 / 1.004496 |
| total area min/max | 1.000304 / 1.000462 |
| max sampled step (mm) | 32.672 |
| max finite-diff speed (m/s) | .78412 |
| max jerk (m/s³) | 41.765 |
| p95 jerk | 7.745 |
| actual build and numeric check (s) | 2.908 and 3.741 |
| wall/CPU (s) | 7.352 / 7.317 |
| peak RSS KiB | 114536 |

C0 max jerk43.875 and previous C1 33.006; S5D smoother than C0 only in this numerical metric, but correlated motion is restored compared with misleading smooth C1. This is one useful combination proof: static fine folds + existing local coarse displacement and row-root reproject. Cannot claim physical dynamics, full source timeline, true thick/contact behavior, or realistic commercial visual result. The exact represented static/inter-display thin graph guarantee remains limited. No new full-length shape/animation export. Raw shapes remain local.

[Actual compact numeric evidence and all48 recorded gate/row data](qa/controlled-curtain-s5d-transport-20261225.json); archive SHA d45ff51124921e6163e35237b0471a205d5e61355238dbdfcdb7f060af0d5fc6. Source SHA256 f126240f85f9275b52a7f470367bfeb645e6caf904b6c6950f8cc2b35e7e3202. `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 120s python tools/probe_s5d_transport.py --static ORIGINAL_S5C_STATIC --time ORIGINAL_S5C_TIME --output NEW_DIR`. No other candidates or default changes. Separate one small actual silent visual excerpt permitted by numerical local gate; see its proof when complete.
