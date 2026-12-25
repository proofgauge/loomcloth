"""Small research-harness checks, not a production acceptance policy.

Caller supplies pinned shapes, expected coordinate axes, limits and artifact
hashes. Invalid data raises PreflightError. Numerical inequality failure
returns passed=False. No file I/O and no evidence rewriting.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re
import numpy as np


class PreflightError(ValueError):
    pass


def _check(ok, message):
    if not bool(ok):
        raise PreflightError(message)


def _real_tree(x):
    """Reject disguised bools, strings, object, complex and masked inputs."""
    if type(x) in (list, tuple):
        _check(len(x) > 0, "empty numeric sequence")
        for v in x:
            _real_tree(v)
    elif type(x) is np.ndarray:
        _check(x.dtype.kind in "fiu", "non-real numeric dtype")
    elif type(x) in (int, float) or isinstance(x, (np.integer, np.floating)):
        _check(not isinstance(x, (bool, np.bool_)), "Boolean is not a number")
        if isinstance(x, (int, np.integer)):
            try:
                f = float(x)
                _check(math.isfinite(f) and int(f) == int(x), "lossy numeric integer")
            except (OverflowError, ValueError) as exc:
                raise PreflightError("lossy numeric integer") from exc
    else:
        raise PreflightError("expected plain real scalar, array or sequence")


def _array(x, shape):
    _real_tree(x)
    try:
        old = np.asarray(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreflightError("invalid numeric array") from exc
    _check(old.shape == shape and old.dtype.kind in "fiu", "wrong shape or dtype")
    _check(np.isfinite(old).all(), "nonfinite numeric input")
    # Research comparators explicitly use float64. Refuse lossy integer or
    # extended-precision casts rather than silently equating distinct values.
    try:
        with np.errstate(over="raise", invalid="raise"):
            a = old.astype(np.float64)
        _check(np.isfinite(a).all(), "nonfinite float64")
        if old.dtype.kind in "iu":
            _check(all(int(v) == int(y) for v, y in zip(old.flat, a.flat)),
                   "integer is not exactly representable in float64")
        elif old.dtype.itemsize > a.dtype.itemsize:
            _check(np.array_equal(a.astype(old.dtype), old), "lossy float64 cast")
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise PreflightError("failed finite lossless numeric conversion") from exc
    return a


def verify_xy_grid(xy, *, x_axis, y_axis):
    """Check exact represented XY values and row/column axes.

    Expected axes must be declared independently, in the precision being
    audited. Shape is (len(y_axis), len(x_axis), 2), X along columns.
    An internally monotone translated grid does not pass a frozen axis test.
    """
    _real_tree(x_axis)
    _real_tree(y_axis)
    try:
        sx, sy = np.asarray(x_axis).shape, np.asarray(y_axis).shape
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreflightError("invalid coordinate axes") from exc
    _check(len(sx) == len(sy) == 1 and min(sx[0], sy[0]) >= 2, "bad axis shape")
    x = _array(x_axis, sx)
    y = _array(y_axis, sy)
    a = _array(xy, (sy[0], sx[0], 2))
    _check(np.all(x[1:] > x[:-1]) and np.all(y[1:] > y[:-1]), "axes not ascending")
    _check(np.array_equal(a[:, :, 0], np.broadcast_to(x[None, :], a.shape[:2])),
           "X must follow frozen column axis")
    _check(np.array_equal(a[:, :, 1], np.broadcast_to(y[:, None], a.shape[:2])),
           "Y must follow frozen row axis")
    return True


@dataclass(frozen=True)
class Comparison:
    passed: bool
    error: float
    limit: float


def _norm(x, metric):
    flat = np.ravel(x)
    m = float(np.max(np.abs(flat)))
    if metric == "maxabs" or m == 0:
        return m
    if metric == "l2":
        return m * math.sqrt(float(np.sum((flat / m) ** 2)))
    raise PreflightError("unknown metric")


def compare_numeric(actual, reference, *, shape, atol, rtol, metric="maxabs"):
    """Finite scalar or declared nonempty vector; no broadcasting.

    Explicit vector sequences are normalized before abs/norm; a sequence is
    never accepted as a scalar. Compare error <= max(atol, rtol * ref_norm).
    Caller freezes that exact policy and metric. No implicit fallback.
    """
    _check(type(shape) is tuple and
           (shape == () or (len(shape) == 1 and type(shape[0]) is int and shape[0] > 0)),
           "shape must be scalar () or positive vector (n,)")
    _check(metric in ("maxabs", "l2"), "unknown metric")
    aa = float(_array(atol, ())); rr = float(_array(rtol, ()))
    _check(aa >= 0 and rr >= 0, "negative tolerance")
    a = _array(actual, shape); b = _array(reference, shape)
    try:
        with np.errstate(over="raise", invalid="raise"):
            error = _norm(a - b, metric); ref = _norm(b, metric)
            limit = max(aa, rr * ref)
    except (OverflowError, FloatingPointError) as exc:
        raise PreflightError("nonfinite comparison arithmetic") from exc
    _check(math.isfinite(error) and math.isfinite(ref) and math.isfinite(limit),
           "nonfinite comparison arithmetic")
    return Comparison(error <= limit, error, limit)


def _sha(data):
    _check(type(data) is bytes, "expected immutable bytes")
    return hashlib.sha256(data).hexdigest()


def _digest(s):
    _check(type(s) is str and re.fullmatch(r"[0-9a-f]{64}", s) is not None,
           "invalid SHA256")
    return s


def _strict_json(data):
    _sha(data)
    def pairs(items):
        out = {}
        for k, v in items:
            _check(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    def reject_constant(s):
        raise PreflightError("nonfinite JSON constant")
    try:
        obj = json.loads(data, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (ValueError, UnicodeError) as exc:
        raise PreflightError("invalid receipt JSON") from exc
    _check(type(obj) is dict, "receipt must be object")
    return obj


def verify_receipts(plan_bytes, raw_receipt_bytes, actual_artifacts, *,
                    pinned_plan_sha256, pinned_artifacts_sha256,
                    pinned_raw_receipt_sha256, required_scope,
                    readback_receipt_bytes=None):
    """Validate immutable manifests; preserve raw and independent scoped status.

    Raw receipt exact keys: plan_sha256, artifacts_sha256, passed.
    Readback adds raw_receipt_sha256 and scope to those keys.
    Independent readback may be narrower, then even raw PASS does not yield
    numerical eligibility. This returns no artistic or production approval.
    Artifact names are opaque identifiers, never paths read by this module.
    """
    _check(type(required_scope) is str and bool(required_scope.strip()), "missing scope")
    plan_hash = _digest(pinned_plan_sha256)
    raw_hash = _digest(pinned_raw_receipt_sha256)
    _check(_sha(plan_bytes) == plan_hash, "plan hash mismatch")
    _check(_sha(raw_receipt_bytes) == raw_hash, "raw receipt hash mismatch")
    _check(type(actual_artifacts) is dict and type(pinned_artifacts_sha256) is dict and
           bool(pinned_artifacts_sha256) and set(actual_artifacts) == set(pinned_artifacts_sha256),
           "artifact set mismatch")
    pinned = {}
    for name, digest in pinned_artifacts_sha256.items():
        _check(type(name) is str and bool(name), "invalid artifact identifier")
        pinned[name] = _digest(digest)
        _check(_sha(actual_artifacts[name]) == digest, "artifact hash mismatch")
    raw = _strict_json(raw_receipt_bytes)
    base = {"plan_sha256", "artifacts_sha256", "passed"}
    def verify_common(r, keys):
        _check(set(r) == keys and type(r["passed"]) is bool, "receipt schema mismatch")
        _check(r["plan_sha256"] == plan_hash and r["artifacts_sha256"] == pinned,
               "receipt provenance mismatch")
    verify_common(raw, base)
    result = {"raw_receipt_sha256":raw_hash, "raw_passed":raw["passed"],
              "independent_scoped_passed":None, "readback_scope":None,
              "numerically_eligible":False}
    if readback_receipt_bytes is not None:
        rb = _strict_json(readback_receipt_bytes)
        verify_common(rb, base | {"raw_receipt_sha256", "scope"})
        _check(rb["raw_receipt_sha256"] == raw_hash, "readback raw-receipt mismatch")
        _check(type(rb["scope"]) is str and bool(rb["scope"].strip()), "missing readback scope")
        result.update(independent_scoped_passed=rb["passed"], readback_scope=rb["scope"],
                      numerically_eligible=raw["passed"] and rb["passed"] and
                                           rb["scope"] == required_scope)
    return result
