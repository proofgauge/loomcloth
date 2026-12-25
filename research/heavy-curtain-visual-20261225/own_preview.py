"""Small actual CPU visual preview of saved authored curtain mesh (not physics)."""
from pathlib import Path
import sys,time,argparse
sys.path.insert(0,str(Path(__file__).parent/'fray-preview'))
from preview import render,Camera,Material
from fray_stable import build_fray
from heavy_tear import shell
import numpy as np
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('--poses',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--close',action='store_true');a=p.parse_args()
 d=np.load(a.poses,allow_pickle=False);i=a.index;k=int(d['frame_indices'][i]);P=d['positions'][i];F=d['faces'];UV=d['uv'];sl=d['seam_left'];sr=d['seam_right'];w=d['released'][i];age=d['row_age'][i]
 cloth=Material(name='heavy cloth',base=(.24,.045,.027),roughness=.88,specular=.035,sheen=.16,sheen_color=(.8,.50,.38),weave=.09,weave_freq=900.,weave_kind='plain',fuzz=.025)
 yarn=Material(name='frayed yarn',base=(.31,.071,.043),roughness=.92,specular=.025,sheen=.19,sheen_color=(.79,.55,.42),weave=0.,fuzz=.03)
 if a.close:
  row=int(w.sum());center=(P[sl[row]]+P[sr[row]])/2;cam=Camera(eye=tuple(center+[.6,.6,4.2]),target=tuple(center+[0,.3,0.]),fov=43)
 else:cam=Camera(eye=(1.5,-8.3,28.5),target=(0.,-9.,0.),fov=42)
 st=time.monotonic();pp,f,n,uv,c=shell(P,F,UV,sl,sr,d['boundary'],d['seam_id'],w);fr=build_fray(P[sl],P[sr],w,k/24,row_age=age,thickness=.09)
 rgb,mask,z=render(pp,f,uv,cam,cloth,size=(320,360),normals=n);base=np.broadcast_to(np.array([.10,.088,.08]),rgb.shape).copy();base[mask]=rgb[mask]
 if len(fr.faces):
  col,msk,depth=render(fr.positions,fr.faces,fr.uv,cam,yarn,size=(320,360));sel=msk&(depth<z);base[sel]=col[sel]
 Image.fromarray(np.rint(np.clip(base,0,1)*255).astype('uint8')).save(a.output)
 print(k,a.output,time.monotonic()-st,flush=True)
if __name__=='__main__':main()
