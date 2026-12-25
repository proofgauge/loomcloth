"""Original exact binary64 integer-grid batch proof. No geometric quantization."""
from fractions import Fraction
import numpy as np
import probe_sc5c_units as U

def dyadic_row(i,j,e0,e1,ell,limits):
    d=tuple(b-a for a,b in zip(e0,e1))
    a=sum(x*x for x in d); b=sum(x*y for x,y in zip(e0,d))
    c=sum(x*x for x in e0); z=sum(x*x for x in e1); l=ell*ell
    if not a or b>=0:
        t=Fraction(0); lo=Fraction(c,l)
    elif b<=-a:
        t=Fraction(1); lo=Fraction(z,l)
    else:
        t=Fraction(-b,a); lo=Fraction(c*a-b*b,a*l)
    hi=Fraction(max(c,z),l)
    bl,bh,dl,dh=limits
    return dict(edge=[i,j],minimum_squared_ratio=str(lo),maximum_squared_ratio=str(hi),
        min_fraction=str(t),exact_binary_pass=bool(bl<=lo and hi<=bh),exact_decimal_pass=bool(dl<=lo and hi<=dh),
        binary_low_margin_squared=str(lo-bl),binary_high_margin_squared=str(bh-hi),
        decimal_low_margin_squared=str(lo-dl),decimal_high_margin_squared=str(dh-hi))

def limits():
    return Fraction.from_float(float(U.LOW))**2,Fraction.from_float(float(U.HIGH))**2,Fraction(23,25)**2,Fraction(27,25)**2

def scaled_binary64(values):
    pairs=[float(v).as_integer_ratio() for v in values]
    den=max(d for _,d in pairs)
    return [n*(den//d) for n,d in pairs]

def exact_edge_dyadic(p,q,edge,L):
    i,j=map(int,edge)
    n=scaled_binary64([*p[i],*p[j],*q[i],*q[j],L])
    return dyadic_row(i,j,tuple(n[k+3]-n[k] for k in range(3)),tuple(n[k+9]-n[k+6] for k in range(3)),n[12],limits())

def exact_edges_dyadic(p,q,E,L):
    if not len(E): return []
    n=scaled_binary64([*p.ravel(),*q.ravel(),*L])
    v=len(p)*3; qoff=v; lbase=2*v
    lim=limits(); out=[]
    for k,edge in enumerate(E):
        i,j=map(int,edge); ai=3*i; aj=3*j
        out.append(dyadic_row(i,j,tuple(n[aj+c]-n[ai+c] for c in range(3)),
            tuple(n[qoff+aj+c]-n[qoff+ai+c] for c in range(3)),n[lbase+k],lim))
    return out

def dispatch(p,q,E,L):
    # Narrow internal plain-binary64 contract. Any other input invokes original
    # reference (including original validation/failure semantics); no aliasing.
    ok=(type(p) is np.ndarray and type(q) is np.ndarray and p.dtype==q.dtype==np.float64
        and p.ndim==q.ndim==2 and p.shape==q.shape and p.shape[1:]==(3,)
        and type(E) is np.ndarray and E.ndim==2 and E.shape[1:]==(2,) and E.dtype.kind in "iu"
        and type(L) is np.ndarray and L.dtype==np.float64 and L.shape==(len(E),)
        and np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(L).all()
        and np.all(L>0) and np.all(E>=0) and np.all(E<len(p)))
    if not ok:return [U.exact_squared_edge(p,q,e,l) for e,l in zip(E,L)]
    return exact_edges_dyadic(p,q,E,L)
