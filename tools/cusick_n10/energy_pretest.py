"""No static continuation: verify vectorized energy and preconditioner."""
from pathlib import Path
import json,numpy as np
from geometry import mesh,topology,ck
from energy import setup,full,curvature
def run():
 r,p,F,pins=mesh(5);E,meta=topology(r,F);d=setup(r,F,E,pins)
 flat=full(p,d,0.);ck(abs(flat["energy_J"])<1e-18 and np.max(abs(flat["gradient"]))<1e-9,"flat zero energy")
 # Nonplanar small surrogate within declared domain; finite difference
 # a deterministic 12-coordinate appertaining to free vertices only.
 rad=np.linalg.norm(r,axis=1);q=p.copy();q[:,2]=-.001*(rad/.15)**2;q[pins]=p[pins]
 x=full(q,d,.25,True);ck(x["descent"]<0,"preconditioner descent")
 ids=np.flatnonzero(~pins);rng=np.random.default_rng(12345);sample=rng.choice(ids,size=12,replace=False)
 es=[]
 for j,i in enumerate(sample):
  axis=j%3;h=1e-7;pp=q.copy();pp[i,axis]+=h;a=full(pp,d,.25)["energy_J"];pp[i,axis]-=2*h;b=full(pp,d,.25)["energy_J"]
  es.append(abs((a-b)/(2*h)-x["gradient"][i,axis]))
 error=max(es);scale=float(np.max(abs(x["gradient"])));ck(error/max(scale,1e-12)<1e-5,"combined analytic gradient")
 t=.3;R=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
 e,g,_=curvature(q,d);er,gr,_=curvature(q@R.T+np.array([.5,.2,1.]),d)
 ck(abs(e-er)<1e-10 and np.max(abs(gr-g@R.T))<1e-8,"bend rigid energy/gradient")
 fnet=float(np.linalg.norm(g.sum(0)));tor=float(np.linalg.norm(np.cross(q,g).sum(0)));ck(fnet<1e-9 and tor<1e-9,"bend force torque")
 y=dict(passed=True,mesh=meta,stencil_cond=d["cond_max"],stencil_size=[d["stencil_min"],d["stencil_max"]],
        gradient_relative_err=error/max(scale,1e-12),rigid_bend_energy_err=abs(e-er),bend_net_force=fnet,bend_net_torque=tor,
        descent=x["descent"],preconditioner_nnz=x["preconditioner_nnz"],
        scope="F4 surrogate N5 gradient numerical pretest only; mixed and compression ours")
 Path(__file__).with_name("energy-pretest.json").write_text(json.dumps(y,indent=2)+"\n");print(y)
if __name__=="__main__":run()
