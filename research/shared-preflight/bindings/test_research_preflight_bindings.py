"""Synthetic unit controls; never imports actual geometry or original solver."""
from pathlib import Path
import hashlib
import sys
import json
import resource
import functools
import unittest
import numpy as np

BASE=Path(__file__).resolve().parents[1]/"research-common-preflight-private-20261225"
COMMON=BASE/"research_preflight.py"
COMMON_SHA="524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b"
if hashlib.sha256(COMMON.read_bytes()).hexdigest()!=COMMON_SHA:
    raise RuntimeError("unchanged common source hash required")
sys.path.insert(0,str(BASE))
from research_preflight import PreflightError, compare_numeric
import research_preflight
if Path(research_preflight.__file__).resolve()!=COMMON:
    raise RuntimeError("unexpected common module source")
from research_preflight_bindings import verify_call_binding,verify_record_keys,verify_json_record

def need(ok,msg):
    if not bool(ok): raise PreflightError(msg)

def scatter(ctx,local,ids,dst):
    """New synthetic function with a four-argument mutation contract."""
    if ctx!={"marker":"dummy"}: raise ValueError("wrong context")
    for i in range(ids.shape[1]): np.add.at(dst,ids[:,i],local[:,i])
    return None

def make_wrapper(mode="good"):
    captures=[];vol=np.zeros((4,3));edge=np.zeros((4,3))
    if mode=="varargs_drop":
        def wrapper(*a,**kw): return scatter(*a[1:],**kw)
    else:
        def wrapper(ctx,local,ids,dst):
            ret=scatter(ctx,local,ids,dst)
            if mode=="double": scatter(ctx,local,ids,dst)
            scatter(ctx,local,ids,vol if len(captures)==0 else edge)
            captures.append((local.copy(),ids.copy()))
            return ret
    return wrapper,captures,vol,edge

def dummy_assay(factory):
    """Caller-specific dummy forwarding test on isolated synthetic state."""
    wrapper,captures,vol,edge=factory()
    ctx={"marker":"dummy"};ctx_ref=ctx.copy()
    loc=[np.arange(12,dtype=float).reshape(2,2,3)+100*i for i in range(3)]
    ids=[np.array([[0,1],[1,2]],dtype=np.int64) for _ in range(3)]
    loc_before=[x.copy() for x in loc];ids_before=[x.copy() for x in ids]
    dst=np.arange(12,dtype=float).reshape(4,3)+1
    reference=dst.copy();unchanged=dst[3].copy()
    vref=np.zeros_like(dst);eref=np.zeros_like(dst)
    for i in range(3):
        verify_call_binding(scatter,wrapper,args=(ctx,loc[i],ids[i],dst),kwargs={})
        want=scatter(ctx_ref,loc_before[i],ids_before[i],reference)
        scatter(ctx_ref,loc_before[i],ids_before[i],vref if i==0 else eref)
        try:got=wrapper(ctx,loc[i],ids[i],dst)
        except Exception as exc:raise PreflightError("dummy forwarding failed") from exc
        need(got is want and np.array_equal(dst,reference),"dummy destination/return mismatch")
        need(np.array_equal(dst[3],unchanged),"dummy untouched ID mutated")
        need(ctx==ctx_ref and np.array_equal(loc[i],loc_before[i]) and np.array_equal(ids[i],ids_before[i]),"dummy inputs mutated")
        need(len(captures)==i+1,"dummy capture count/order mismatch")
        cl,ci=captures[-1]
        need(np.array_equal(cl,loc_before[i]) and np.array_equal(ci,ids_before[i]),"dummy capture content mismatch")
        need(not np.shares_memory(cl,loc[i]) and not np.shares_memory(ci,ids[i]),"dummy capture aliases input")
    need(np.array_equal(vol,vref) and np.array_equal(edge,eref),"dummy observer accumulators mismatch")
    return True

# These are consumer contracts, separate from the producer builder below.
SUCCESS_REQ=("status","source_sha256","metrics")
SUCCESS_OPT=("note",)
HOLD_REQ=("status","source_sha256","reason")
HOLD_OPT=("detail",)
DUMMY_HASH="a"*64

def synthetic_producer(success,with_optional=False):
    if success:
        r={"status":"PASS","source_sha256":DUMMY_HASH,"metrics":{"energy":0.0}}
        if with_optional:r["note"]="synthetic"
    else:
        r={"status":"HOLD","source_sha256":DUMMY_HASH,"reason":"synthetic expected failure"}
        if with_optional:r["detail"]="no actual state"
    return r

def serialized(record):
    return json.dumps(record,allow_nan=False,sort_keys=True).encode("utf-8")

class BindingTests(unittest.TestCase):
    def test_positive_binding_and_three_dummy_assemblies(self):
        self.assertTrue(dummy_assay(make_wrapper))
        # Real keyword call form is tested separately, not assumed from positional bind.
        wrapper,*_=make_wrapper()
        self.assertTrue(verify_call_binding(scatter,wrapper,args=(),kwargs={"ctx":None,"local":None,"ids":None,"dst":None}))

    def test_negative_missing_ctx(self):
        def bad(local,ids,dst):pass
        with self.assertRaisesRegex(PreflightError,"wrapper cannot bind"):
            verify_call_binding(scatter,bad,args=(None,None,None,None),kwargs={})

    def test_negative_wraps_hides_missing_ctx(self):
        @functools.wraps(scatter)
        def bad(local,ids,dst):pass
        with self.assertRaisesRegex(PreflightError,"wrapper cannot bind"):
            verify_call_binding(scatter,bad,args=(None,None,None,None),kwargs={})

    def test_negative_variadic_wrong_forward(self):
        wrapper,*_=make_wrapper("varargs_drop")
        self.assertTrue(verify_call_binding(scatter,wrapper,args=(None,None,None,None),kwargs={}))
        with self.assertRaisesRegex(PreflightError,"dummy forwarding failed"):
            dummy_assay(lambda:make_wrapper("varargs_drop"))

    def test_negative_double_assemble(self):
        with self.assertRaisesRegex(PreflightError,"dummy destination/return mismatch"):
            dummy_assay(lambda:make_wrapper("double"))

    def test_positive_producer_success_and_hold_schema_roundtrip(self):
        for with_opt in (False,True):
            p=verify_json_record(serialized(synthetic_producer(True,with_opt)),required=SUCCESS_REQ,optional=SUCCESS_OPT)
            self.assertEqual(p["status"],"PASS");self.assertEqual(p["source_sha256"],DUMMY_HASH)
            self.assertTrue(verify_record_keys(p["metrics"],required=("energy",)))
            self.assertTrue(compare_numeric(p["metrics"]["energy"],0.0,shape=(),atol=0.0,rtol=0.0).passed)
            self.assertEqual("note" in p,with_opt)
            q=verify_json_record(serialized(synthetic_producer(False,with_opt)),required=HOLD_REQ,optional=HOLD_OPT)
            self.assertEqual(q["status"],"HOLD");self.assertEqual(q["source_sha256"],DUMMY_HASH)
            self.assertIs(type(q["reason"]),str);self.assertEqual("detail" in q,with_opt)

    def test_negative_producer_key_mismatch(self):
        p=synthetic_producer(True)
        p["source_sha"]=p.pop("source_sha256")
        with self.assertRaisesRegex(PreflightError,"missing=.*source_sha256.*unexpected=.*source_sha"):
            verify_json_record(serialized(p),required=SUCCESS_REQ,optional=SUCCESS_OPT)

if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_CPU,(10,10))
    unittest.main(verbosity=2)
