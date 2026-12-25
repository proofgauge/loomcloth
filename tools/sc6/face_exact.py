"""Exact rational norm-area certificate for linear-chord triangle deformation."""
from fractions import Fraction as Q
from math import comb,isqrt
from typing import NamedTuple
import numpy as np
def vec(a):return tuple(Q(float(v)) for v in a)
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def dot(a,b):return sum((x*y for x,y in zip(a,b)),Q(0))
def norm2(v):return dot(v,v)
def area2(tri):
 a,b,c=map(vec,tri);return norm2(cross(sub(b,a),sub(c,a)))
def power(tri0,tri1):
 a,b,c=map(vec,tri0);A,B,C=map(vec,tri1)
 u=sub(b,a);v=sub(c,a);du=sub(sub(B,A),u);dv=sub(sub(C,A),v)
 n=(cross(u,v),add(cross(du,v),cross(u,dv)),cross(du,dv))
 return [sum((dot(n[i],n[k-i]) for i in range(max(0,k-2),min(2,k)+1)),Q(0)) for k in range(5)]
def bernstein(p):
 n=len(p)-1
 return tuple(sum((Q(comb(k,i),comb(n,i))*p[i] for i in range(k+1)),Q(0)) for k in range(n+1))
def split(b):
 rows=[b]
 while len(rows[-1])>1:
  a=rows[-1];rows.append(tuple((a[i]+a[i+1])/2 for i in range(len(a)-1)))
 return tuple(row[0] for row in rows),tuple(row[-1] for row in rows[::-1])
# Most restrictive of mathematical decimal and actual old binary64 constants.
LOW=max(Q(23,25),Q(.92));HIGH=min(Q(27,25),Q(1.08))
TLOW=max(Q(49,50),Q(.98));THIGH=min(Q(51,50),Q(1.02))
class Result(NamedTuple):
 status:str;lower_sq:Q|None;upper_sq:Q|None;leaves:int;reason:str
def valid_f64(a,shape):
 return isinstance(a,np.ndarray) and a.dtype==np.dtype("float64") and a.shape==shape and bool(np.isfinite(a).all())
def certify_face(rest,p0,p1,maxdepth=12):
 if type(maxdepth) is not int or not 0<=maxdepth<=12 or not all(valid_f64(a,(3,3)) for a in (rest,p0,p1)):
  return Result("HOLD",None,None,0,"input outside fixed finite float64 triangle or depth contract")
 a=area2(rest)
 if not a>0:return Result("HOLD",None,None,0,"degenerate material rest")
 lo=LOW*LOW*a;hi=HIGH*HIGH*a
 stack=[(bernstein(power(p0,p1)),0)];mins=[];maxs=[]
 while stack:
  b,d=stack.pop()
  # Endpoints are actual polynomial values on this subinterval.
  if b[0]<lo or b[-1]<lo:return Result("FAIL",min(b[0],b[-1])/a,None,len(mins),"actual sampled area below lower bound")
  if b[0]>hi or b[-1]>hi:return Result("FAIL",None,max(b[0],b[-1])/a,len(mins),"actual sampled area above upper bound")
  if min(b)>=lo and max(b)<=hi:
   mins.append(min(b)/a);maxs.append(max(b)/a);continue
  if d==maxdepth:return Result("HOLD",None,None,len(mins),"quartic enclosure unresolved at fixed depth")
  c,e=split(b);stack.extend(((e,d+1),(c,d+1)))
 return Result("PASS",min(mins),max(maxs),len(mins),"true area norm over full represented chord")
def sqrt_enclosure(q,bits=96):
 if q<0:raise ValueError("negative squared area")
 n,d=q.numerator,q.denominator;k=isqrt((n<<(2*bits))//d);lo=Q(k,1<<bits)
 hi=lo if lo*lo==q else Q(k+1,1<<bits)
 assert lo*lo<=q<=hi*hi
 return lo,hi
def certify_total_endpoint(rest,p1,faces):
 if not isinstance(rest,np.ndarray) or rest.ndim!=2 or len(rest)==0 or rest.shape[1]!=3:
  return "HOLD",None,None
 if not valid_f64(rest,rest.shape) or not valid_f64(p1,rest.shape) or not isinstance(faces,np.ndarray) or faces.ndim!=2 or faces.shape[1]!=3 or len(faces)==0 or faces.dtype.kind not in "iu" or np.any(faces<0) or np.any(faces>=len(rest)):
  return "HOLD",None,None
 canonical=[tuple(sorted(map(int,f))) for f in faces]
 if any(len(set(f))!=3 for f in canonical) or len(set(canonical))!=len(canonical) or any(area2(rest[f])<=0 for f in faces):
  return "HOLD",None,None
 base=[sqrt_enclosure(area2(rest[f])) for f in faces];now=[sqrt_enclosure(area2(p1[f])) for f in faces]
 denlo=sum((x[0] for x in base),Q(0));denhi=sum((x[1] for x in base),Q(0))
 if denlo<=0:return "HOLD",None,None
 low=sum((x[0] for x in now),Q(0))/denhi;high=sum((x[1] for x in now),Q(0))/denlo
 status="PASS" if low>=TLOW and high<=THIGH else "FAIL" if high<TLOW or low>THIGH else "HOLD"
 return status,low,high
