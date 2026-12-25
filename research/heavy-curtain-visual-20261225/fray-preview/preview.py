"""Actual saved V3 geometry readback, same camera before/after thread mesh; no simulation."""
from pathlib import Path
import numpy as np,time,sys
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(ROOT/'loomcloth-clock-root-qa/src'))
from fray import build_fray
from loomcloth.render import Camera,Light,Lighting,Material,rasterize,shade,vertex_normals

def read_obj(p):
 v=[];f=[];uv=[];ns=[]
 for line in p.open():
  if line.startswith('v '):v.append([float(a) for a in line.split()[1:]])
  elif line.startswith('vt '):uv.append([float(a) for a in line.split()[1:]])
  elif line.startswith('vn '):ns.append([float(a) for a in line.split()[1:]])
  elif line.startswith('f '):f.append([int(x.split('/')[0])-1 for x in line.split()[1:]])
 return np.array(v,float),np.array(f,np.int64),np.array(uv,float),np.array(ns,float)

def render(p,f,uv,cam,material,size=(640,480),normals=None):
 if normals is None:normals=vertex_normals(p,f)
 attr=np.c_[normals,uv,np.ones(len(p)),p].astype(np.float32)
 a,c,d=rasterize(p,f,attr,cam,*size)
 light=Lighting(key=Light((-0.50,0.73,0.55),(1.,.88,.71),1.7),fill=Light((.72,.12,.60),(.68,.78,1.),.34),rim=Light((.25,.45,-.84),(1.,.75,.51),.42),ambient_top=(.18,.17,.19),ambient_bottom=(.09,.085,.09),exposure=1.05)
 color=shade(a,c,cam,material,light,None,10.8/18.)
 return np.clip(color,0,1),c,d

def main():
 p=ROOT/'loomcloth-tear-curtain-local/corrected/actual-v3';z=np.load(p/'material.npz',allow_pickle=False);X=np.load(p/'tick_positions.npy',mmap_mode='r');W=np.load(p/'tick_welds.npy',mmap_mode='r');I=z['weld_pairs'];rel=z['release_ticks'];bg=np.array([.10,.088,.08]);
 cloth=Material(name='heavy cloth',base=(.24,.045,.027),roughness=.88,specular=.035,sheen=.16,sheen_color=(.8,.50,.38),weave=.09,weave_freq=900.,weave_kind='plain',fuzz=.025)
 yarn=Material(name='frayed yarn',base=(.31,.071,.043),roughness=.92,specular=.025,sheen=.19,sheen_color=(.79,.55,.42),weave=0.,fuzz=.03)
 i=143;k=i*6;L,R=X[k,I[:,0]],X[k,I[:,1]];fr=build_fray(L,R,~W[k],k/144,row_age=np.maximum(0,(k-rel)/144));v,f,uv,n=read_obj(p/f'frame_{i:03d}.obj');center=(L[22]+R[22])/2;print('threads',len(fr.records),'center',center,flush=True)
 cam=Camera(eye=(float(center[0])+.25,float(center[1])+.08,float(center[2])+3.1),target=tuple(center),fov=45)
 color,c,d=render(v,f,uv,cam,cloth,normals=n)
 base=np.broadcast_to(bg,color.shape).copy();base[c]=color[c]
 co,cc,dd=render(fr.positions,fr.faces,fr.uv,cam,yarn);choose=cc&(dd<d);new=base.copy();new[choose]=co[choose]
 def image(x):return Image.fromarray(np.rint(np.clip(x,0,1)*255).astype('uint8'))
 im0=image(base);im1=image(new);im0.save(HERE/'v3-actual-close-before.png');im1.save(HERE/'v3-actual-close-fray.png');sheet=Image.new('RGB',(1280,510),(28,25,23));sheet.paste(im0,(0,30));sheet.paste(im1,(640,30));dr=ImageDraw.Draw(sheet);dr.text((12,8),'V3 actual / original tear edges',fill=(235,230,220));dr.text((652,8),'Same actual V3 pose / authored fine fray',fill=(235,230,220));sheet.save(HERE/'comparison.jpg',quality=95)
 print('actual visible strand pixels',int(choose.sum()),flush=True)
if __name__=='__main__':main()
