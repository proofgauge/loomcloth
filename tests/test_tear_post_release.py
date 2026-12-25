import numpy as np
import pytest
from loomcloth import tear, tear_post_release as post

def test_shift_fixed_clock_smooth_endpoints():
    assert post.shift_at(0)==post.shift_at(648)==0
    assert post.shift_at(864)==.75
    shifts=np.array([post.shift_at(t) for t in range(865)])
    assert np.all(np.diff(shifts)>=0) and np.all(np.diff(shifts)*144<=.75+1e-12)
    assert 0<shifts[649]<.00005
    for t in (True,-1,865,3.5):
        with pytest.raises(ValueError):post.shift_at(t)

def test_post_separation_metric_and_release_state_exact():
    view=post.PostReleaseView();c=view.fixture
    p=c.initial_pos.copy();v=np.zeros_like(p)
    for tick in (0,72,630,648,649,720,858,864):
        w=c.release_ticks>tick
        x,vel,rec=view.transform(tick,p,v,w,p)
        assert rec["material_gate"] and rec["projected_domain_chord_safe"]
        assert np.array_equal(x[:,1:],p[:,1:])
        if tick<=648:
            assert np.array_equal(x,p) and np.array_equal(vel,v)
        else:
            assert np.allclose(x[:c.count,0],p[:c.count,0]-post.shift_at(tick),atol=0,rtol=0)
            assert np.allclose(x[c.count:,0],p[c.count:,0]+post.shift_at(tick),atol=0,rtol=0)
            assert rec["edge_vector_delta_max_m"]<=1e-12 and rec["area_delta_max_m2"]<=1e-12
            assert np.isclose(rec["max_release_gap_m"],2*post.shift_at(tick))
    for tick in (648,858):
        w=c.release_ticks>tick;x,vv,_=view.transform(tick,p,v,w,p)
        f=view.frame(tick,x,vv,w)
        q=view.mesh(f)
        assert tear.topology_report(q,2)["euler"]==4
    assert view.base_material_hash==c._material_hash()

def test_reject_invalid_clock_or_pin_and_no_physical_stepping():
    view=post.PostReleaseView();c=view.fixture
    p=c.initial_pos.copy();v=np.zeros_like(p)
    with pytest.raises(ValueError):view.transform(650,p,v,np.ones(c.rows,bool),p)
    bad=p.copy();bad[c.pin_mask,0]+=.01
    with pytest.raises(ValueError):view.transform(650,bad,v,c.release_ticks>650,p)
    with pytest.raises(RuntimeError):c.step_tick()

