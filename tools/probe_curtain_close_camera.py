"""One fixed close-camera diagnostic of stored S5B/C/D thin poses.
No new geometry or force; original renderer code with Camera dependency only replaced.
C0 is the exact PL-subdivided representation of S5B on the shared lattice.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,math,resource,sys,time,types
from pathlib import Path
from PIL import Image
import numpy as np
from loomcloth.render import Camera,vertex_normals
STATIC="6403590c35f506e46f00aab2d2c5c4395c22ff60e4a53ba8d8122cd45f3ca628"
TIME="332bb4e7e134f952bde1cd65fe036c21ee7c20b1bdc124cb003164dbd9a039fb"
D="d45ff51124921e6163e35237b0471a205d5e61355238dbdfcdb7f060af0d5fc6"
TEAR="d3668848de5ab4dca773a6ec57398ac62b45ad8e2f8e8730ebae08c0bab4bf3a"
W,H=320,352
INDEX=(0,32,47)
TARGET=(0.,-16.15,0.)
DIST=5.
AZ=35.
FOV=42.
EYE=(DIST*math.sin(math.radians(AZ)),TARGET[1],DIST*math.cos(math.radians(AZ)))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def arr_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def load_module(path):
    spec=importlib.util.spec_from_file_location("curtain_stored_renderer",path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def project(P,cam):
    rot,eye,_=cam.matrices();q=(P-eye)@rot.T
    z=-q[:,2];f=.5*H/np.tan(np.deg2rad(cam.fov)/2.)
    return np.column_stack((W*.5+f*q[:,0]/z,H*.5-f*q[:,1]/z)),z
def pixel_metrics(A,B):
    a,ma,za,uva=A;b,mb,zb,uvb=B
    both=ma&mb;union=ma|mb;assert both.any() and union.any()
    diff=np.abs(a.astype(np.int16)-b.astype(np.int16))
    dv=diff[both];dz=abs(za[both]-zb[both]);duv=abs(uva[both]-uvb[both])
    return dict(mask_iou=float(both.sum()/union.sum()),pixel_mae_full_255=float(diff.mean()),
       common_mae_255=float(dv.mean()),common_p95_abs_channel_255=float(np.quantile(dv,.95)),
       changed_common_pixel_gt4_fraction=float((dv.max(1)>4).mean()),
       depth_change_common_mean_m=float(dz.mean()),depth_change_common_p95_m=float(np.quantile(dz,.95)),
       uv_shift_common_avg=duv.mean(0).tolist(),uv_shift_common_p95=np.quantile(duv,.95,axis=0).tolist())
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--static",type=Path,required=True);ap.add_argument("--time",type=Path,required=True);ap.add_argument("--transport",type=Path,required=True);ap.add_argument("--renderer",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cpu=time.process_time()
    for p,s in ((args.static,STATIC),(args.time,TIME),(args.transport,D),(args.renderer,TEAR)):
        assert sha(p)==s
    with np.load(args.static,allow_pickle=False) as z:
        F=z["faces"].copy();UV=z["uv"].copy();REG=z["regular"].copy()
        c0,c1=z["C0"].copy(),z["C1"].copy()
    with np.load(args.time,allow_pickle=False) as z:
        P={"B":z["C0"][list(INDEX)].copy(),"C":z["C1"][list(INDEX)].copy()}
        assert np.array_equal(z["source_display_indices"],np.arange(96,144))
    with np.load(args.transport,allow_pickle=False) as z:
        P["D"]=z["positions"][list(INDEX)].copy()
        assert np.array_equal(z["source_display_indices"],np.arange(96,144)) and np.array_equal(z["faces"],F) and np.array_equal(z["uv"],UV)
    assert all(v.shape==(3,6141,3) and np.isfinite(v).all() for v in P.values())
    assert np.array_equal(P["B"][0],c0) and np.array_equal(P["C"][0],c1) and np.array_equal(P["D"][0],c1)
    cam=Camera(eye=EYE,target=TARGET,fov=FOV)
    renderer=load_module(args.renderer)
    # Preserve original function body, every material/light/background parameter.
    # Isolate globals and replace just one constructor and transparent observer.
    orig=renderer.render_frame;g=orig.__globals__.copy();g["Camera"]=lambda **kwargs:cam
    capture={}
    raster=g["rasterize"]
    def observe(*a,**k):
        attrs,cov,depth=raster(*a,**k)
        capture.update(cov=cov.copy(),depth=depth.copy(),uv=attrs[:,:,3:5].copy())
        return attrs,cov,depth
    g["rasterize"]=observe
    render=types.FunctionType(orig.__code__,g,orig.__name__,orig.__defaults__,orig.__closure__)
    # Full mesh in front of near plane; original rasterizer does not clip triangles.
    preflight={k:[float(project(v,cam)[1].min()) for v in a] for k,a in P.items()}
    assert min(min(v) for v in preflight.values())>0.1
    # Fixed target & same perspective. Report nominal center scale, not a crop.
    focal=.5*H/np.tan(np.deg2rad(FOV)/2);nom=focal/DIST
    assert 80<=nom<=100 and 3<=H/nom<=4
    report=dict(camera=dict(eye=EYE,target=TARGET,azimuth_deg=AZ,distance_m=DIST,fov_y_deg=FOV,nominal_px_m=float(nom),view_plane_width_m=float(W/nom),view_plane_height_m=float(H/nom)),
       unchanged_full_geometry=True,near_min_m=preflight,indices=[96+i for i in INDEX],images=[],comparisons={},failure=None)
    cache={};pix={};marks=REG[48::6].ravel()
    for j,i in enumerate(INDEX):
        for arm,a in P.items():
            if time.monotonic()-start>105:
                report["failure"]="declared wall cap before next image";break
            X=a[j];before=arr_sha(X);t=time.monotonic()
            frame=renderer.MeshFrame(X,F,vertex_normals(X,F),UV,np.arange(len(X)),np.arange(len(F)),np.zeros(len(F),bool))
            im=render(frame,W,H,False)
            assert before==arr_sha(X) and (H,W,3)==im.shape and np.isfinite(im).all()
            raw=np.uint8(np.clip(im,0,1)*255+.5);name=f"{arm}_{96+i:03d}.png"
            Image.fromarray(raw).save(out/name)
            ma,za,uva=(capture[k] for k in ("cov","depth","uv"));cache[arm,j]=(raw,ma,za,uva)
            pix[arm,j]=project(X[marks],cam)[0]
            report["images"].append(dict(name=name,actual_shape_sha256=before,sha256=sha(out/name),raw_rgb_sha256=arr_sha(raw),coverage=int(ma.sum()),wall_s=time.monotonic()-t))
            print("IMAGE",name,report["images"][-1]["wall_s"],flush=True)
        if report["failure"]:break
    if report["failure"] is None:
        for arm in P:
            for j in (1,2):
                m=pixel_metrics(cache[arm,0],cache[arm,j])
                q0,q1=pix[arm,0],pix[arm,j]
                valid=((q0[:,0]>0)&(q0[:,0]<W)&(q0[:,1]>0)&(q0[:,1]<H)&(q1[:,0]>0)&(q1[:,0]<W)&(q1[:,1]>0)&(q1[:,1]<H))
                d=np.linalg.norm(q1[valid]-q0[valid],axis=1)
                m.update(projected_fixed_material_landmarks_in_both_view=int(valid.sum()),
                         landmark_screen_displacement_px_mean=float(d.mean()),landmark_screen_displacement_px_p95=float(np.quantile(d,.95)))
                report["comparisons"][f"{arm}_096_to_{96+INDEX[j]}"]=m
        for j,i in enumerate(INDEX):
            for a,b in (("B","C"),("B","D"),("C","D")):report["comparisons"][f"{a}_{b}_at_{96+i}"]=pixel_metrics(cache[a,j],cache[b,j])
        assert np.array_equal(cache["C",0][0],cache["D",0][0])
        sheet=Image.new("RGB",(W*3,H*3))
        for j in range(3):
            for k,arm in enumerate(P):sheet.paste(Image.fromarray(cache[arm,j][0]),(k*W,j*H))
        sheet.save(out/"comparison.png")
        report["sheet_sha256"]=sha(out/"comparison.png")
    report.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  status="camera-only actual discrete diagnostic; no dynamics or art acceptance")
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":run()
