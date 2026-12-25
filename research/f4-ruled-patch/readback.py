"""Read-only final comparison of the original saved 48 fixture records. No geometry generation."""
from pathlib import Path
import hashlib,json,numpy as np
R=Path(__file__).resolve().parent; P=R/'actual'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'evidence.json')=='d64b4bb9f1c802668be5bad7213b3de618171d4ed13b65212c117eb2b33dfda5'
assert sha(P/'patches.npz')=='f87d6d7cb1317a588e5f8c677601b9f5d3a94c95f4db6b410346eba1d7f0290f'
x=json.loads((P/'evidence.json').read_text());z=np.load(P/'patches.npz',allow_pickle=False)
assert not x['passed'] and x['stop_reason']=="bad operand type for abs(): 'list'" and len(x['groups'])==4
assert all(a['rejected'] for a in x['negative_controls']) and len(x['negative_controls'])==8
out={'original_passed':x['passed'],'original_stop_reason':x['stop_reason'],'comparison_scope':'stored data only; no re-evaluation of geometry, material force, physics or quadrature','fixture_count':0,'resolution_comparison':{},'retained_old_failures':{}}
for direction in ('warp','weft'):
 a,b=[g for g in x['groups'] if g['direction']==direction];assert a['n']==4 and b['n']==16 and len(a['fixtures'])==len(b['fixtures'])==12;res=[]
 for n,group in [(4,a),(16,b)]:
  for r in group['fixtures']:
   key=f'{direction}_{n}_{r["name"]}';pos=z[key+'_positions'];uv=z[key+'_uv'];F=z[key+'_faces'];params=z[key+'_params'];assert pos.shape==uv.shape==(3*(n+1),3) and F.shape==(4*n,3) and np.all((0<=F)&(F<len(pos))) and np.isfinite(pos).all() and np.isfinite(uv).all() and params.tolist()==r['parameters']
   assert [q['order'] for q in r['quad']]==[8,16,32];out['fixture_count']+=1
   for k,v in [('old_edge_failure',r['old_straight_geometry']['edge_failures']>0),('old_face_failure',r['old_straight_geometry']['face_failures']>0),('old_area_failure',r['old_straight_geometry']['total_area']!='PASS'),('old_aspect_failure',not r['old_straight_geometry']['old_aspect_pass']),('actual_curved_area_failure',not r['actual_curved_area_gate'])]:out['retained_old_failures'][k]=out['retained_old_failures'].get(k,0)+int(v)
 for one,two in zip(a['fixtures'],b['fixtures']):
  assert one['name']==two['name'];q=one['quad'][-1];r=two['quad'][-1];errs={k:abs(q[k]-r[k]) for k in ('membrane_J','bend_J','area_m2')};assert all(v<=max(1e-16,1e-8*abs(q[k])) for k,v in errs.items())
  g=np.array(q['parameter_gradient']);h=np.array(r['parameter_gradient']);gd=float(np.max(np.abs(g-h)));assert gd<=max(1e-10,1e-8*float(np.max(np.abs(g))))
  K1=f'{direction}_4_{one["name"]}';K2=f'{direction}_16_{one["name"]}';P1=z[K1+'_positions'].reshape(5,3,3);P2=z[K2+'_positions'].reshape(17,3,3)[::4];shape_d=float(np.max(abs(P1-P2)));assert shape_d<=1e-12
  res.append({'name':one['name'],**errs,'parameter_gradient_abs_diff':gd,'common_saved_node_abs_diff_m':shape_d})
 out['resolution_comparison'][direction]=res
out['stored_resolution_gate_passed']=True
print(json.dumps(out,indent=2,allow_nan=False))
