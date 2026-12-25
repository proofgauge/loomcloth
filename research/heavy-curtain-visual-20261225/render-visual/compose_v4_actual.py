"""Compose V4 visual preview from the exact previously rendered 96+48 PNGs only."""
from pathlib import Path
import hashlib,json,sys,shutil,subprocess,time
from fractions import Fraction
from collections import Counter
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent; ROOT=D.parent
OUT=D/'actual-v4-full-stage-v3-preview-144'
SOURCES=['actual-v3-shell-stage-v3-preview-144','actual-v4-settle-stage-v3-preview-48']
PINS=['04ea49a178a637f8e29b9b590529fa22422a2022bfb0f2a50f0eedb1530681c9','dcadce440e2e0885cc91a70e20c6cfe64cff5df61689b0058231e77d88cdcc71']
FULLSHA='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'; RENDERSHA='dd7a1aebbf572cf475d2329f633bc8cb4d9226047e1a209db6c899691f5f0910'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
arrsha=lambda p:hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
run=lambda args:subprocess.check_output(args,text=True)
def main():
 t0=time.monotonic(); mp=ROOT/'actual-v4-full/manifest.json'; m=json.loads(mp.read_text()); full=ROOT/'actual-v4-full/poses.npz'; assert sha(full)==m['poses_sha256']==FULLSHA and m['first96_byte_exact'] and m['last48_byte_exact'] and m['same_topology']; assert [m['source_v3_sha256'],m['source_late_sha256']]==PINS
 assert sha(D/'render_heavy_v7_stable.py')==RENDERSHA
 base=[json.loads((D/name/'evidence.json').read_text()) for name in SOURCES]; assert [e['input_sha'] for e in base]==PINS
 input_paths=[ROOT/'actual-v3-full/preview-poses.npz',ROOT/'actual-v4-settle-excerpt/preview-poses.npz']; assert [sha(p) for p in input_paths]==PINS
 keys=['source_sha','resolution','samples','cpu_threads','denoise','material','preview_support','camera','scope']; assert all(base[0][k]==base[1][k] for k in keys); assert base[0]['source_sha']==RENDERSHA and base[0]['resolution']==[320,360] and base[0]['samples']==6 and base[0]['cpu_threads']==4 and not base[0]['denoise']
 maps=[{r['index']:r for r in e['frames']} for e in base]; assert len(maps[0])==144 and len(maps[1])==48
 with np.load(full,allow_pickle=False) as a, np.load(input_paths[0],allow_pickle=False) as b, np.load(input_paths[1],allow_pickle=False) as c:
  assert np.array_equal(a['frame_indices'],np.arange(144)); A=a['positions']; assert np.array_equal(A[:96],b['positions'][:96]) and np.array_equal(A[96:],c['positions']);
  for k in ['released','row_age']:
   assert np.array_equal(a[k][:96],b[k][:96]) and np.array_equal(a[k][96:],c[k])
  for k in ['faces','uv','seam_left','seam_right','boundary','seam_id']:
   assert np.array_equal(a[k],b[k]) and np.array_equal(a[k],c[k])
  records=[]
  for i in range(144):
   s=0 if i<96 else 1; r=maps[s][i]; p=D/SOURCES[s]/r['file']; assert r['file']==f'frame_{i:03}.png'; assert sha(p)==r['sha256'] and r['source_pose']==arrsha(A[i])==m['records'][i]['source_pose_sha256']; assert m['records'][i]['frame']==i
   with Image.open(p) as im:
    assert im.size==(320,360); pix=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
   records.append(dict(frame=i,pts_rational=f'{i}/24',source=SOURCES[s]+'/'+p.name,original_input_sha=PINS[s],source_pose_sha=r['source_pose'],png_sha=r['sha256'],decoded_png_rgb_sha=pix))
 OUT.mkdir(exist_ok=False)
 for r in records:
  p=D/r['source']; dst=OUT/p.name; shutil.copyfile(p,dst); assert sha(dst)==r['png_sha']
 manifest=dict(scope='Original V3 actual PNG 0–95 + V4 actual PNG 96–143 direct copy; new H264 encoding only; no interpolation/rerender/audio; art HOLD',fps=24,duration_s=6,full_geometry_sha=FULLSHA,full_geometry_manifest_sha=sha(mp),source_renderer_sha=RENDERSHA,source_receipts_sha=[sha(D/s/'evidence.json') for s in SOURCES],source_input_sha=PINS,source_settings={k:base[0][k] for k in keys},records=records,unique_png_pixels=len(set(r['decoded_png_rgb_sha'] for r in records)),unique_poses=len(set(r['source_pose_sha'] for r in records)))
 (OUT/'frame-manifest.json').write_text(json.dumps(manifest,indent=2))
 video=OUT/'curtain-v4-6s-preview.mp4'; subprocess.run(['ffmpeg','-v','error','-nostdin','-framerate','24','-start_number','0','-i',str(OUT/'frame_%03d.png'),'-frames:v','144','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart','-an',str(video)],check=True)
 check=json.loads(run(['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,codec_type,width,height,r_frame_rate,nb_read_frames,duration,time_base','-show_entries','format=duration','-of','json',str(video)])); (OUT/'ffprobe.json').write_text(json.dumps(check,indent=2)); streams=check['streams']; assert len(streams)==1; s=streams[0]; assert s['codec_type']=='video' and s['codec_name']=='h264' and s['width']==320 and s['height']==360 and Fraction(s['r_frame_rate'])==24 and int(s['nb_read_frames'])==144 and float(s['duration'])==float(check['format']['duration'])==6
 pts=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=pts,best_effort_timestamp,pts_time','-of','json',str(video)])); (OUT/'decoded-pts.json').write_text(json.dumps(pts,indent=2)); vals=[int(f['pts']) for f in pts['frames']]; assert len(vals)==144 and all(Fraction(p)*Fraction(s['time_base'])==Fraction(i,24) for i,p in enumerate(vals))
 md=run(['ffmpeg','-v','error','-nostdin','-i',str(video),'-map','0:v:0','-f','framemd5','-']); (OUT/'decoded-framemd5.txt').write_text(md); hashes=[line.split(',')[-1].strip() for line in md.splitlines() if line and not line.startswith('#')]; assert len(hashes)==144
 sheet=OUT/'decoded-contact-sheet.png'; subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(video),'-vf',"select='eq(n,0)+eq(n,24)+eq(n,48)+eq(n,72)+eq(n,96)+eq(n,112)+eq(n,124)+eq(n,143)',scale=240:270,tile=4x2:padding=3:margin=3:color=black",'-frames:v','1',str(sheet)],check=True)
 result=dict(video_sha=sha(video),video_bytes=video.stat().st_size,manifest_sha=sha(OUT/'frame-manifest.json'),contact_sheet_sha=sha(sheet),all_actual_pngs=144,unique_source_poses=manifest['unique_poses'],unique_png_pixels=manifest['unique_png_pixels'],unique_decoded_video_frames=len(set(hashes)),pts_exact=True,fps=24,duration_s=6,wall_s=time.monotonic()-t0,art='relative best 6.5/10 HOLD independent visual review; no commercial pass')
 (OUT/'composition-evidence.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
