# Studio preview lighting cache contract (2026-12-25 JST)

**Scope:** a render-only Studio cache correction, not a cloth-material, lighting-model or artistic quality change. Baseline `72128e56df6bec375f59e5224b61255246bc1e99`.

## Failure and narrow fix

`_SimCache.frame` already excludes `RenderSpec.light` from its physical cache key;
`Scene.render` reads the scene's own `spec.light`. On a cache hit the scene retained
the first light value, both at the same simulation tick and when proceeding forward.
Adding light to the physical key would restart the simulation unnecessarily.

Under the existing cache lock, on a hit only, replace the scene's specification with
a shallow dataclass copy changing only `light` when it differs. The builder caller's
specification is not mutated. An omitted light (`None`) restores preset lighting.
Unchanged light retains the spec object. The physical cache key, rebuild/backward
condition, step size, time progression, Scene/render/physics, export and render-slot
guard are unchanged. HTTP preview still encodes JPEG; PNGs below are lossless
diagnostic encodings of the directly rendered preview arrays.

## Real civilian diagnostic

* Existing silk-curtain at preview resolution 160×120; 2 increments of 1/30 s.
  First request light=0.3; second request same tick light=2.0. Original output
  identical both times; repaired output changes 7,505/19,200 pixels (39.09%).
  Max absolute RGB8 channel difference 112; mean absolute difference 37.258.
  Mean image RGB8 99.854 to 137.112. No changed physics values.
* All copied cloth position, previous position, velocity, rest, active/pin masks,
  triangle indices, inverse mass arrays and all cache/scene/cloth time values
  compare exactly, both same tick and old versus repaired.
* Actual multiple-panel indigo-noren, 2→4 ticks: on light-only change, same scene
  object, exactly two further steps; image equals a fresh bright scene, state
  equals both fresh bright and fresh dim control. No state reset.
* Actual same-tick default reset matches fresh default render and full state;
  original request spec untouched, no extra steps, same texture/props/panels.
* Actual small HTTP handler JPEG (no socket) changes pixels, then restores old
  image when light returns; render slot released. Existing backward seek,
  off-grid backward rebuild, physical key invalidation remain as before.

![Original cached preview, requested light 2.0 but still 0.3](qa/studio-preview-light-old-20261225.png)
![Repaired cached preview, requested light 2.0](qa/studio-preview-light-new-20261225.png)

Observed directly: the repaired bright endpoint is visibly brighter (partially
white/clipped folds); this demonstrates the control, not an improvement in
exposure design. The image remains the same scene, pose and composition.

## Tests and limitations

Four new real/small cache tests, the existing eight input, eight export-budget,
five slot tests pass by direct invocation of exact source in a read-only Python
3.12 cloud environment (NumPy/Pillow already installed). 25/25, 22.12 seconds
including diagnostic comparisons/PNG encodings; no sockets, disk exports,
encoders, new dependencies or cost. Root may independently run full pytest.
See the machine evidence JSON for the named cases and image digests.

Remaining faults (worst first, separate scope):
1. This does not solve material/finite-contact/trajectory realism or fabric rendering quality.
2. The maximum light endpoint visibly clips portions of the ivory fabric; exposure range and artistic lighting are unchanged.
3. Off-grid repeated backward requests still incur the existing rebuild; the cache timing policy is deliberately not changed.
