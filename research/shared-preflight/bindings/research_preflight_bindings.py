"""Small call-binding and exact record-key companion; structural checks only."""
import inspect
from research_preflight import PreflightError, _strict_json


def verify_call_binding(original, wrapper, *, args, kwargs):
    """Bind both functions to independent caller-provided actual-call examples.

    No invocation or semantic forwarding test occurs here. A permissive
    variadic wrapper can bind and still fail: use a separate safe dummy call.
    """
    if type(args) is not tuple or type(kwargs) is not dict:
        raise PreflightError("binding requires a plain positional tuple and keyword dict")
    if any(type(k) is not str or not k for k in kwargs):
        raise PreflightError("invalid keyword name")
    for role, fn in (("original", original), ("wrapper", wrapper)):
        if not callable(fn):
            raise PreflightError(role + " not callable")
        if getattr(fn, "__signature__", None) is not None:
            raise PreflightError(role + " has an explicit synthetic signature")
        try:
            inspect.signature(fn, follow_wrapped=False).bind(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise PreflightError(role + " cannot bind actual call: " + str(exc)) from exc
    return True


def verify_record_keys(record, *, required, optional=()):
    """Check exact declared keys, not values or numerical acceptance."""
    if type(record) is not dict or any(type(k) is not str or not k for k in record):
        raise PreflightError("record must be a plain nonempty-string-key dict")
    if type(required) is not tuple or type(optional) is not tuple or not required:
        raise PreflightError("declare nonempty required and optional field tuples")
    names = required + optional
    if any(type(k) is not str or not k for k in names) or len(set(names)) != len(names):
        raise PreflightError("declared field names must be unique/disjoint nonempty strings")
    missing = set(required) - set(record)
    unexpected = set(record) - set(names)
    if missing or unexpected:
        raise PreflightError("record keys mismatch: missing=" + repr(sorted(missing)) +
                             "; unexpected=" + repr(sorted(unexpected)))
    return True


def verify_json_record(data, *, required, optional=()):
    """Strictly parse an immutable JSON object before checking declared keys."""
    record = _strict_json(data)
    verify_record_keys(record, required=required, optional=optional)
    return record
