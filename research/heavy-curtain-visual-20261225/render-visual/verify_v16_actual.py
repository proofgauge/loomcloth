"""Validate and record one completed exact V4-geometry/V16-material alternative preview."""
from pathlib import Path
from fractions import Fraction
from collections import defaultdict
import json,hashlib,time
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;ROOT=D.parent; OUT=D/'actual-v16-undyed-stage-v3-preview-144';OLD=D/'actual-v4-full-stage-v3-preview-144';VID=OUT/'curtain-v16-undyed-6s-preview.mp4';GEO=ROOT/'actual-v4-full/poses.npz'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); arrsha=lambda p:hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
G='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32';R='d78cd35fa4b34963e2d979205ef170bbcc072d023ebe8fcdc1d33a95fede7dee';F='a6185d20de03eaf7e0dba4288b0b2ec13a6d31f27c20fdb42a9dfd783f907274'
def main():
 t=time.monotonic(); assert sha(GEO)==G and sha(D/'render_heavy_v16_undyed.py')==R and sha(ROOT/'fray_stable.py')==F
 receipt=json.loads((OUT/'evidence.json').read_text()); prior=json.loads((OLD/'frame-manifest.json').read_text()); assert receipt['input_sha']==G and receipt['source_sha']==R and prior['full_geometry_sha']==G and receipt['resolution']==[320,360] and receipt['samples']==6 and receipt['cpu_threads']==4 and not receipt['denoise'] and receipt['preview_support']
 assert 'natural undyed oat-gray' in receipt['material']; assert len(receipt['frames'])==len(prior['records'])==144
 assert sha(OLD/'curtain-v4-6s-preview.mp4')=='8a1da1d7673087f3ee556fbfda96e091bed693885b6c8e073a3b266c36fcd9f0'
 baseline=[json.loads((D/s/'evidence.json').read_text()) for s in ['actual-v3-shell-stage-v3-preview-144','actual-v4-settle-stage-v3-preview-48']]
 for k in ['resolution','samples','cpu_threads','denoise','preview_support','camera','scope']:
  assert receipt[k]==baseline[0][k]==baseline[1][k]
 bmap=[{f['index']:f for f in x['frames']} for x in baseline]
 rows=[]
 with np.load(GEO,allow_pickle=False) as a:
  P=a['positions'];assert np.array_equal(a['frame_indices'],np.arange(144));
  for i,(rr,old) in enumerate(zip(receipt['frames'],prior['records'])):
   assert rr['index']==old['frame']==i and rr['source_pose']==old['source_pose_sha']==arrsha(P[i]); p=OUT/rr['file']; assert p.name==f'frame_{i:03}.png'; assert sha(p)==rr['sha256']; bk=bmap[0 if i<96 else 1][i]; assert all(rr[k]==bk[k] for k in ['cloth_faces','cloth_vertices','exposed_fibre_faces','source_pose']);
   with Image.open(p) as im:
    assert im.size==(320,360);pix=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
   rows.append(dict(frame=i,pts_rational=f'{i}/24',geometry_pose_sha=rr['source_pose'],png_sha=rr['sha256'],raw_rgb_sha=pix,old_rust_png_sha=old['png_sha'],cloth_vertices=rr['cloth_vertices'],cloth_faces=rr['cloth_faces'],fray_faces=rr['exposed_fibre_faces']))
 assert len(list(OUT.glob('frame_*.png')))==144
 probe=json.loads((OUT/'ffprobe.json').read_text()); assert len(probe['streams'])==1; s=probe['streams'][0]; assert s['codec_type']=='video' and s['codec_name']=='h264' and s['width']==320 and s['height']==360 and Fraction(s['r_frame_rate'])==24 and int(s['nb_read_frames'])==144 and float(s['duration'])==float(probe['format']['duration'])==6
 pts=json.loads((OUT/'decoded-pts.json').read_text()); vals=[int(f['pts']) for f in pts['frames']];assert len(vals)==144 and all(Fraction(v)*Fraction(s['time_base'])==Fraction(i,24) for i,v in enumerate(vals));
 hashes=[l.split(',')[-1].strip() for l in (OUT/'decoded-framemd5.txt').read_text().splitlines() if l and not l.startswith('#')];assert len(hashes)==144
 dup=defaultdict(list)
 for i,h in enumerate(hashes):dup[h].append(i)
 result=dict(scope='V16 separate undyed material preview only, no historic colour claim or physics improvement; 144 actual same V4 poses, no synthesized video frames',full_geometry_sha=G,renderer_source_sha=R,stable_fray_sha=F,red_v4_video_sha=sha(OLD/'curtain-v4-6s-preview.mp4'),video_sha=sha(VID),video_bytes=VID.stat().st_size,all_raw_frames=144,unique_poses=len(set(r['geometry_pose_sha'] for r in rows)),unique_raw_rgb_frames=len(set(r['raw_rgb_sha'] for r in rows)),unique_decoded_video_frames=len(set(hashes)),decoded_duplicate_groups=[v for v in dup.values() if len(v)>1],exact_display_pts=True,fps=24,duration_s=6,audio_streams=0,render_wall_s=receipt['wall_seconds'],verify_wall_s=time.monotonic()-t,contact_sheet_sha=sha(OUT/'decoded-contact-sheet.png'),reference_visual_analogues=[dict(url='https://www.azur-scenic.com/wp-content/uploads/6301-Wool-Serge-750-FT-EN-4.pdf',scope='modern heavy wool descriptive reference only'),dict(url='https://romneymarshwools.co.uk/shop/product/marsh-fern-british-romney-wool-fabric',scope='undyed Romney color family descriptive reference only')],recipe='All diffuse/roughness/sheens authored, no photo RGB or textures sampled, no lighting or shape change',review='Independent motion/art review required; prior high f72 static relative material GO, 6.8/10 HOLD',rows=rows)
 dest=OUT/'verified-frame-manifest.json'; assert not dest.exists();dest.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));print('MANIFEST_SHA',sha(dest))
if __name__=='__main__':main()
