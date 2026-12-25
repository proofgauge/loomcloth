"""Fixed synthetic research-harness controls. No terrain or cloth generation."""
import hashlib
import json
import math
import unittest
import numpy as np
from research_preflight import verify_xy_grid, compare_numeric, verify_receipts, PreflightError


class ShapeControls(unittest.TestCase):
    def grid(self, x, y):
        X, Y = np.meshgrid(x, y, indexing="xy")
        return np.stack((X, Y), axis=-1)

    def test_square_nonuniform(self):
        x = np.array([0., 1., 3., 8.]); y = np.array([-3., -1., 0., 2.])
        xy = self.grid(x, y)
        self.assertTrue(verify_xy_grid(xy, x_axis=x, y_axis=y))
        # Directly exposes the original column broadcasting trap.
        self.assertFalse(np.array_equal(xy[:, :, 1], np.broadcast_to(y, (4,4))))

    def test_rectangular_both_orientations(self):
        for x, y in [(np.arange(5), np.arange(3)+19), (np.arange(3), np.arange(5)-2)]:
            with self.subTest(shape=(len(y),len(x))):
                xy=self.grid(x, y)
                self.assertTrue(verify_xy_grid(xy,x_axis=x,y_axis=y))
                self.assertTrue(verify_xy_grid(xy.tolist(),x_axis=x.tolist(),y_axis=y.tolist()))

    def test_wrong_grids(self):
        x=np.array([0., 1., 3., 8., 11.]); y=np.array([-3., -1., 4.])
        xy=self.grid(x,y)
        bad=[xy[::-1],xy[:,::-1],xy.transpose(1,0,2), xy[:,:,::-1],
             xy+np.array([.25,0]),xy+np.array([0,.25]),xy.reshape(-1,2)]
        for j,wrong in enumerate(bad):
            with self.subTest(case=j), self.assertRaises(PreflightError):
                verify_xy_grid(wrong,x_axis=x,y_axis=y)
        for i in range(2):
            wrong=xy.copy();wrong[1,2,i]+=.2
            with self.assertRaises(PreflightError):
                verify_xy_grid(wrong,x_axis=x,y_axis=y)

    def test_bad_axes_and_coordinate_values(self):
        x=np.arange(5,dtype=float);y=np.arange(3,dtype=float);xy=self.grid(x,y)
        for a,b in [(x[::-1],y),(np.zeros(5),y),(x,y[:,None]),(x[:-1],y)]:
            with self.assertRaises(PreflightError): verify_xy_grid(xy,x_axis=a,y_axis=b)
        for bad in [np.nan,np.inf,-np.inf]:
            v=xy.copy();v[0,0,0]=bad
            with self.assertRaises(PreflightError): verify_xy_grid(v,x_axis=x,y_axis=y)
        for bad in [xy.astype(complex),np.ma.array(xy,mask=False)]:
            with self.assertRaises(PreflightError):verify_xy_grid(bad,x_axis=x,y_axis=y)

    def test_expected_precision(self):
        x=np.array([.1,.3,1.]);y=np.array([.4,.9]);xy=self.grid(x,y).astype("f4")
        with self.assertRaises(PreflightError):verify_xy_grid(xy,x_axis=x,y_axis=y)
        self.assertTrue(verify_xy_grid(xy,x_axis=x.astype("f4"),y_axis=y.astype("f4")))


class NumericControls(unittest.TestCase):
    def test_scalar_exact_boundary_and_fail(self):
        a=compare_numeric(2.25,2.,shape=(),atol=.25,rtol=0)
        self.assertTrue(a.passed);self.assertEqual((a.error,a.limit),(.25,.25))
        self.assertFalse(compare_numeric(np.nextafter(2.25,3.),2.,shape=(),atol=.25,rtol=0).passed)
        self.assertTrue(compare_numeric(2.25,2.,shape=(),atol=.01,rtol=.125).passed)

    def test_list_vector_explicit_shape(self):
        a=compare_numeric([3,4],[0.,0.],shape=(2,),atol=5,rtol=0,metric="l2")
        self.assertTrue(a.passed);self.assertEqual(a.error,5)
        a=compare_numeric([3,4],np.array([0,0]),shape=(2,),atol=4,rtol=0)
        self.assertTrue(a.passed);self.assertEqual(a.error,4)
        self.assertFalse(compare_numeric([3,4],[0,0],shape=(2,),atol=4,rtol=0,metric="l2").passed)

    def test_no_broadcast_or_scalar_list(self):
        cases=[([1.],1.,()), (1.,[1.],()),([1.,2.],[1.],(2,)),
               ([[1.],[2.]], [1.,2.],(2,)),([],[],(0,)),
               ([1,2],[1,2],2),([1,2],[1,2],(True,)),
               (np.ones((2,2)),np.ones((2,2)),(2,2))]
        for a,b,sh in cases:
            with self.subTest(shape=sh),self.assertRaises(PreflightError):
                compare_numeric(a,b,shape=sh,atol=0,rtol=0)

    def test_malformed_and_nonfinite(self):
        cases=[np.nan,np.inf,-np.inf,True,np.bool_(False),"1",1+0j,None,
               np.array(1,dtype=object),np.ma.array(1,mask=False),2**53+1,10**1000]
        for value in cases:
            with self.subTest(kind=type(value).__name__), self.assertRaises(PreflightError):
                compare_numeric(value,0.,shape=(),atol=0,rtol=0)
        for value in [[1.,np.nan],[1.,np.inf],[True,2.],[2**53+1,0.],
                      [1+0j,2],np.ma.array([1,2],mask=[False,True])]:
            with self.assertRaises(PreflightError):
                compare_numeric(value,[0.,0.],shape=(2,),atol=0,rtol=0)

    def test_tolerances_and_overflow(self):
        for value in [np.nan,np.inf,-1,[0.],True]:
            with self.assertRaises(PreflightError):
                compare_numeric(1.,1.,shape=(),atol=value,rtol=0.)
        with self.assertRaises(PreflightError):compare_numeric(1e308,-1e308,shape=(),atol=0,rtol=0)
        with self.assertRaises(PreflightError):compare_numeric(1e308,1e308,shape=(),atol=0,rtol=10)
        with self.assertRaises(PreflightError):compare_numeric([1.7e308]*2,[0.,0.],shape=(2,),atol=0,rtol=0,metric="l2")
        with self.assertRaises(PreflightError):compare_numeric(0.,0.,shape=(),atol=0,rtol=0,metric="bogus")
        self.assertTrue(compare_numeric([1e308,0.],[0.,0.],shape=(2,),atol=1e308,rtol=0,metric="l2").passed)

    def test_precision_and_large_int(self):
        self.assertTrue(compare_numeric(2**53,2**53,shape=(),atol=0,rtol=0).passed)
        with self.assertRaises(PreflightError):
            compare_numeric(np.array([2**53+1],dtype="u8"),[2**53],shape=(1,),atol=0,rtol=0)
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            v=np.nextafter(np.longdouble(1),np.longdouble(2))
            with self.assertRaises(PreflightError):
                compare_numeric(v,1.,shape=(),atol=0,rtol=0)


class ReceiptControls(unittest.TestCase):
    @staticmethod
    def sha(b):return hashlib.sha256(b).hexdigest()
    @staticmethod
    def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":")).encode()
    def init(self,passed=False):
        plan=b"frozen plan";art={"a":b"actual bytes","b":b"second bytes"};ah={k:self.sha(v) for k,v in art.items()}
        raw={"plan_sha256":self.sha(plan),"artifacts_sha256":ah,"passed":passed};rb=self.enc(raw)
        kwargs=dict(pinned_plan_sha256=self.sha(plan),pinned_artifacts_sha256=ah,
                    pinned_raw_receipt_sha256=self.sha(rb),required_scope="whole")
        return plan,rb,art,kwargs,raw

    def test_raw_hold_not_promoted(self):
        plan,raw,art,k,record=self.init(False);original=raw
        readback=self.enc(dict(record,passed=True,raw_receipt_sha256=self.sha(raw),scope="whole"))
        ret=verify_receipts(plan,raw,art,readback_receipt_bytes=readback,**k)
        self.assertFalse(ret["raw_passed"]);self.assertTrue(ret["independent_scoped_passed"])
        self.assertFalse(ret["numerically_eligible"]);self.assertEqual(raw,original)

    def test_scoped_comparator_not_whole_pass(self):
        plan,raw,art,k,record=self.init(True)
        rb=self.enc(dict(record,passed=True,raw_receipt_sha256=self.sha(raw),scope="subset"))
        ret=verify_receipts(plan,raw,art,readback_receipt_bytes=rb,**k)
        self.assertTrue(ret["raw_passed"]);self.assertTrue(ret["independent_scoped_passed"])
        self.assertFalse(ret["numerically_eligible"]);self.assertEqual(ret["readback_scope"],"subset")

    def test_pending_and_independent_pass(self):
        plan,raw,art,k,record=self.init(True)
        a=verify_receipts(plan,raw,art,**k);self.assertIsNone(a["independent_scoped_passed"])
        self.assertFalse(a["numerically_eligible"])
        for verdict in [True,False]:
            rb=self.enc(dict(record,passed=verdict,raw_receipt_sha256=self.sha(raw),scope="whole"))
            a=verify_receipts(plan,raw,art,readback_receipt_bytes=rb,**k)
            self.assertEqual(a["numerically_eligible"],verdict)

    def test_tamper_and_missing_artifacts(self):
        plan,raw,art,k,_=self.init(True)
        cases=[(plan+b"!",raw,art),(plan,raw+b" ",art),
               (plan,raw,dict(art,a=b"changed")),(plan,raw,{"a":art["a"]}),
               (plan,raw,dict(art,c=b"new"))]
        for args in cases:
            with self.assertRaises(PreflightError):verify_receipts(*args,**k)

    def test_malformed_receipts_fail_closed(self):
        plan,raw,art,k,record=self.init(True)
        for val in [1,"true",None,[]]:
            bad=self.enc(dict(record,passed=val));kw=dict(k,pinned_raw_receipt_sha256=self.sha(bad))
            with self.assertRaises(PreflightError):verify_receipts(plan,bad,art,**kw)
        for bad in [raw[:-1]+b',"passed":false}',self.enc(dict(record,extra=1)),
                    raw.replace(b"true",b"NaN")]:
            kw=dict(k,pinned_raw_receipt_sha256=self.sha(bad))
            with self.assertRaises(PreflightError):verify_receipts(plan,bad,art,**kw)

    def test_readback_provenance_and_scope(self):
        plan,raw,art,k,record=self.init(True)
        for changes in [{"raw_receipt_sha256":"0"*64},{"plan_sha256":"0"*64},
                        {"artifacts_sha256":{}},{"scope":""},{"scope":None},
                        {"passed":1}]:
            rb=self.enc(dict(dict(record,raw_receipt_sha256=self.sha(raw),scope="whole"),**changes))
            with self.assertRaises(PreflightError):
                verify_receipts(plan,raw,art,readback_receipt_bytes=rb,**k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
