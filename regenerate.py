"""Offline reproduction of the original V4 raw authored poses and explicit data pack."""
from pathlib import Path
import argparse,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parent;S=ROOT/'source'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);w=a.output.resolve()
    def run(script,*args):subprocess.run([sys.executable,str(script),*map(str,args)],check=True)
    run(S/'heavy_tear_v2c.py','poses','--s5d',S/'inputs/s5d.npz','--static',S/'inputs/s5c.npz','--output',w/'v2c')
    run(S/'local_tension_v3.py','--poses',w/'v2c/poses.npz','--output',w/'v3','--frames',','.join(map(str,range(144))))
    run(S/'post_swing_v4.py','--poses',w/'v3/preview-poses.npz','--output',w/'late')
    run(S/'assemble_v4.py','--v3',w/'v3/preview-poses.npz','--late',w/'late/preview-poses.npz','--output',w/'v4')
    assert sha(w/'v4/poses.npz')=='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
    run(ROOT/'pack_geometry.py','--poses',w/'v4/poses.npz','--output',w/'data','--chunk','12')
if __name__=='__main__':main()
