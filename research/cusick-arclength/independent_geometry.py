import json,numpy as np,math
from pathlib import Path as P
from fractions import Fraction as Q
from collections import defaultdict,Counter
from itertools import combinations
d=P("loomcloth-tear-curtain-local/corrected/cusick-arclength");z=np.load(d/"actual-n5/actual.npz");a=json.load(open(d/"actual-n5/evidence.json"));R=z["rest"];ps=z["positions"];F=z["faces"];E=z["edges"];pins=z["pins"];N=len(R);F0=tuple(map(tuple,F.tolist()))
pairs=[(0,1),(1,2),(2,3),(3,4),(5,6),(6,7),(7,8),(7,9),(7,10)]
assert len(a["trials"])==len(pairs) and np.array_equal(ps[4].view(np.uint64),ps[5].view(np.uint64))
chords=[]
for (i,j),r in zip(pairs,a["trials"]):
 assert j==r["state_index"] and r["proof"]["passed"]
 chords.append(("arc_rejected" if j>=8 else "zero" if j<5 else "arc_search",ps[i],ps[j],r["proof"]))
print("all represented proof paths",Counter(c[0] for c in chords),flush=True)
ed=defaultdict(list)
for i,j,k in F0:
 for v,w in ((i,j),(j,k),(k,i)):ed[tuple(sorted((v,w)))].append((v,w))
B=[v[0] for v in ed.values() if len(v)==1]
un=[];ad=[]
for a1,b1 in combinations(B,2):
 s=set(a1)&set(b1)
 if not s:un.append((*a1,*b1))
 else:v=next(iter(s));ad.append((v,next(x for x in a1 if x!=v),next(x for x in b1 if x!=v)))
def ints(p,q):
 raw=[float(v).as_integer_ratio() for v in np.concatenate((R,p,q)).ravel()];S=max(d for _,d in raw);z=[x*(S//d) for x,d in raw];v=list(zip(z[::3],z[1::3],z[2::3]));return v[:N],v[N:2*N],v[2*N:],S
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,n):return tuple(x*n for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def cc(p,q,fc):
 i,j,k=fc;u=sub(p[j],p[i]);v=sub(p[k],p[i]);U=sub(q[j],q[i]);V=sub(q[k],q[i])
 return mul(cross(u,v),2),add(cross(u,V),cross(U,v)),mul(cross(U,V),2)
def orient(p,q,fc):return tuple(x[2] for x in cc(p,q,fc))
def dt(p,q,fc):
 i,j,k=fc;u=sub(p[j],p[i])[:2];v=sub(p[k],p[i])[:2];U=sub(q[j],q[i])[:2];V=sub(q[k],q[i])[:2]
 return (2*dot(u,v),dot(u,V)+dot(U,v),2*dot(U,V))
def same(a,b):return min(a)>0 and min(b)>0 or max(a)<0 and max(b)<0
lo=max(Q(.92),Q(23,25))**2;hi=min(Q(1.08),Q(27,25))**2;tlo=max(Q(.98),Q(49,50));thi=min(Q(1.02),Q(51,50))
def cmp(a,b,s):return a*s.denominator>=b*s.numerator
def sqrtbs(v):z=math.isqrt(v<<160);return z,z+1
def boxes(p,q,I,m):
 a=p[I];b=q[I];lo=np.minimum(a.min(1),b.min(1));hi=np.maximum(a.max(1),b.max(1));return np.nextafter(lo-m,-np.inf),np.nextafter(hi+m,np.inf)
def broad(p,q,A,B,same):
 l,u=boxes(p,q,A,.00044);L,U=boxes(p,q,B,0.);o=np.argsort(L[:,0]);s=L[o,0];res=[]
 for i in range(len(A)):
  j=o[:np.searchsorted(s,u[i,0],"right")];j=j[(U[j]>=l[i]).all(1)&(L[j]<=u[i]).all(1)]
  if same:j=j[j>i]
  j=j[~np.any(A[i][None,:,None]==B[j][:,None,:],axis=(1,2))];res.extend((i,int(k)) for k in j)
 return res
def nearest(P):
 a,b,c,d=P;u=b-a;v=d-c;w=a-c;uu=u@u;vv=v@v;uv=u@v;det=uu*vv-uv*uv
 def closest(p,x,y):e=y-x;t=min(max(float((p-x)@e/(e@e)),0),1);return x+t*e
 cs=[p-closest(p,c,d) for p in (a,b)]+[closest(p,a,b)-p for p in (c,d)]
 if det>0:
  s=(uv*(w@v)-vv*(w@u))/det;t=(uu*(w@v)-uv*(w@u))/det
  if 0<=s<=1 and 0<=t<=1:cs.append(a+s*u-c-t*v)
 return min(cs,key=lambda x:x@x)
nc=ec=fc=tc=0;gp=defaultdict(lambda:1.);step=defaultdict(lambda:Q(0));types=Counter();area_failed=0;vfcount=0
for name,p,q,src in chords:
 assert src["passed"]
 X,P1,P2,S=ints(p,q);assert np.array_equal(q[pins].view(np.uint64),R[pins].view(np.uint64));mx=max(dot(sub(x,y),sub(x,y)) for x,y in zip(P1,P2));assert mx*6400<=S*S;step[name]=max(step[name],Q(mx,S*S))
 for i,j in E:
  u=sub(P1[i],P1[j]);v=sub(P2[i],P2[j]);ds=sub(v,u);d2=dot(ds,ds);ud=dot(u,ds);aa=dot(u,u);bb=dot(v,v);rs=dot(sub(X[i],X[j]),sub(X[i],X[j]))
  n,d=(aa*d2-ud*ud,d2) if d2 and -d2<ud<0 else (min(aa,bb),1)
  assert cmp(n,d*rs,lo) and cmp(rs,max(aa,bb),1/hi);ec+=1
 for i,j,l,m in un:
  a1=[P1[i],P1[j],P2[i],P2[j]];b1=[P1[l],P1[m],P2[l],P2[m]]
  if any(max(x[c] for x in a1)<min(x[c] for x in b1) or max(x[c] for x in b1)<min(x[c] for x in a1) for c in (0,1)):continue
  assert same(orient(P1,P2,(i,j,l)),orient(P1,P2,(i,j,m))) or same(orient(P1,P2,(l,m,i)),orient(P1,P2,(l,m,j)))
 for v in ad:
  o=orient(P1,P2,v);dv=dt(P1,P2,v);assert min(o)>0 or max(o)<0 or max(dv)<0
 rl=rh=el=eh=0
 for f in F0:
  c0,c1,c2=cc(P1,P2,f);assert min(c[2] for c in (c0,c1,c2))>0;cr=cc(X,X,f)[0];rs=dot(cr,cr);n0=dot(c0,c0)
  if not all(cmp(rs,dot(c,c),1/hi) and dot(c,c0)>0 and cmp(dot(c,c0)**2,n0*rs,lo) for c in (c0,c1,c2)):area_failed+=1
  else:fc+=1
  ll,hh=sqrtbs(rs);rl+=ll;rh+=hh;ll,hh=sqrtbs(dot(c2,c2));el+=ll;eh+=hh
 assert cmp(el,rh,tlo) and cmp(rl,eh,1/thi);tc+=1
 vf=broad(p,q,np.arange(N)[:,None],F,False);ee=broad(p,q,E,E,True);gt=src["guard"];assert len(vf)==gt["vf"] and len(ee)==gt["ee"];vfcount+=len(vf)
 if vf:print("unexpected VF",name,len(vf));raise ValueError("need VF exact")
 for i,j in ee:
  e1,e2=E[i],E[j];v=np.r_[e1,e2];axis=nearest((p[v]+q[v])*.5);raw=[float(x).as_integer_ratio() for x in axis];D=max(d for _,d in raw);ax=[n*(D//d) for n,d in raw];nn=dot(ax,ax);sep=min(dot(ax,sub(P[i],P[j])) for P in (P1,P2) for i in e1 for j in e2);assert sep>0 and sep*sep*1000000**2>=440**2*nn*S*S;gp[name]=min(gp[name],sep/math.sqrt(nn)/S);nc+=1;types[name]+=1
print("independent disk",N,len(F),len(E),len(B),"chords",tc,"edge",ec,"face",fc,"needed quartic",area_failed,"VF",vfcount,"nonincident EE",nc,"by type",types,"min queried lower",dict(gp),"max exact step mm",{k:math.sqrt(float(v))*1000 for k,v in step.items()})
