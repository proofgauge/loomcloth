from pathlib import Path
import json,hashlib,math,numpy as np
from face_exact import *
R=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
def test_fixed_and_rotation():
 assert certify_face(R,R,R).status=="PASS"
 P=R.copy();P[2]=[0.,.8,.6]
 c=certify_face(R,R,P);assert c.status=="PASS"
 assert float(c.lower_sq)>=.92**2
 # Old start-normal endpoint area projection is .8, below .92.
 assert P[2,1]<.92
def test_actual_compression_and_upper():
 P=R.copy();P[2,1]=.9;assert certify_face(R,R,P).status=="FAIL"
 P=R.copy();P[2,1]=1.09;assert certify_face(R,R,P).status=="FAIL"
def test_hidden_mid_chord_degeneracy():
 P=R.copy();P[2,1]=-1.;assert area2(P)==area2(R)
 assert certify_face(R,R,P).status=="FAIL"
def test_total_endpoint():
 F=np.array([[0,1,2]]);assert certify_total_endpoint(R,R,F)[0]=="PASS"
 P=R.copy();P[2,1]=.95
 assert certify_total_endpoint(R,P,F)[0]=="FAIL"
def load_case(name,hash_expected,npz_expected):
 root=Path(__file__).resolve().parent.parent
 p=root/name
 e=next(p.glob('actual-*/evidence.json'));n=e.parent/'actual.npz'
 assert hashlib.sha256(e.read_bytes()).hexdigest()==hash_expected
 assert hashlib.sha256(n.read_bytes()).hexdigest()==npz_expected
 d=json.loads(e.read_text());a=d['records'][-1]
 assert d['numeric_pass'] is False
 z=np.load(n,allow_pickle=False)
 return z['rest'],z['faces'],np.array(a['events'][-1]['positions_at_event']),np.array(a['last_rejected_segment_candidate']),z['positions'][-1]
def test_actual_saved_controls():
 old=load_case('sc3b-certified-progress','3a23ccfc04d28a0e1e1efb35374a3b180de8a1443df58df3b270ca036ec3d780','5df65b182cf16f0db9c14bceecfeca2b610526265cd4571a891ee4dd96a9ab49')
 new=load_case('sc5c-material-contact-actual','7956ffd3413a4d99b86a0a0377ca7a7dcc08a8a5118fa0afaea8a4240a67cef6','d6c04bdb23e3caede940d01edd8672cb5b2d67a05c389a9fd918538b8da0696a')
 for name,(r,f,s,e,o) in [('SC3B',old),('SC5C',new)]:
  result=[certify_face(r[t],s[t],e[t]) for t in f]
  status=[x.status for x in result]
  if name=='SC3B':assert 'FAIL' in status
  else:
   assert all(a=='PASS' for a in status)
   assert certify_total_endpoint(r,e,f)[0]=='PASS'
   outer=[certify_face(r[t],o[t],e[t]) for t in f]
   assert all(a.status=='PASS' for a in outer)

def test_fail_closed_contract():
 assert certify_face(R,R,R,-1).status=="HOLD"
 assert certify_face(R,R,R,1.5).status=="HOLD"
 assert certify_face(R,R,R,13).status=="HOLD"
 assert certify_face(R.astype("float32"),R,R).status=="HOLD"
 P=R.copy();P[0,0]=np.inf
 assert certify_face(R,R,P).status=="HOLD"
 assert certify_face(R,R,R[:2]).status=="HOLD"
 F=np.array([[0,1,2]])
 assert certify_total_endpoint(R,P,F)[0]=="HOLD"
 assert certify_total_endpoint(R,R,F.astype(float))[0]=="HOLD"
 assert certify_total_endpoint(R,R,np.array([[0,1,3]]))[0]=="HOLD"
 assert certify_total_endpoint(R,R,np.array([[0,1,1]]))[0]=="HOLD"
 assert certify_total_endpoint(R,R,np.array([[0,1,2],[2,1,0]]))[0]=="HOLD"
 P=R.copy();P[2]=P[1]
 assert certify_total_endpoint(P,P,F)[0]=="HOLD"
