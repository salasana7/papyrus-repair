"""Fetch the PHerc. 1447 subvolumes or rerun reconstruction on a local copy."""
from pathlib import Path
import concurrent.futures as cf, hashlib, urllib.request, json,sys,argparse,subprocess,types
import numpy as np,zarr
from PIL import Image
from fill import repair,load_mesh,save_mesh
from check import root,common
GROUPS=['w058','w060']
BASE='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/'
PREFIX={'ct':'volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/',
        'm7':'representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ensure(cache,kind,download):
    def get(record):
        k,h=record
        if k not in ['.zattrs','.zgroup','0/.zarray']:
            parts=k.split('/')
            assert len(parts)==4 and parts[0]=='0' and all(j.isdigit() for j in parts)
        p=cache/kind/k
        if not p.is_file() and download:
            p.parent.mkdir(parents=True,exist_ok=True)
            with urllib.request.urlopen(BASE+PREFIX[kind]+k,timeout=90) as r:raw=r.read()
            if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('Hash mismatch '+k)
            with p.open('xb') as f:f.write(raw)
        if not p.exists() or sha(p)!=h:raise ValueError(f'Missing or incorrect source {p}')
    hashes=json.load(open(root/'data'/(kind+'-hashes.json')))
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(get,hashes.items()))
    print('Verified',kind,len(hashes))
def load_reader(checkpoint,source):
    import torch
    from slab import use_depth_slabs
    if sha(checkpoint)!='ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a':raise ValueError('Expected Reader V3 checkpoint')
    pkg=types.ModuleType('vesuvius');pkg.__path__=[str(source.resolve())];sys.modules['vesuvius']=pkg
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    torch.set_num_threads(4)
    state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')
    cfg=InkConfig.from_mapping(state['config'])
    with torch.device('meta'):net=make_model(cfg)
    net.load_state_dict(state['model'],strict=True,assign=True)
    return use_depth_slabs(net.eval(),2,64)
def ink(net,a):
    import torch
    y=np.zeros(a.shape[1:],'f4')
    with torch.inference_mode():
        for i in range(0,1152,384):
            for j in range(0,1536,384):
                x=a[:,i:i+384,j:j+384]
                lo,hi=np.percentile(x,[1,99]);t=np.clip(x.astype('f4'),lo,hi)
                mid=np.median(t);mad=np.median(np.abs(t-mid))
                b=((t-mid)/(1.4826*mad or x.std() or 1)).astype('f4')
                s=net(torch.from_numpy(np.ascontiguousarray(b))[None,None])['ink']
                if isinstance(s,(tuple,list)):s=s[0]
                y[i:i+384,j:j+384]=s[0,0].numpy()
    return y
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path);parser.add_argument('out',type=Path)
    parser.add_argument('--download',action='store_true',help='Fetch missing public blocks')
    parser.add_argument('--render',type=Path,help='Path to vc_render_tifxyz for the optional ink rerun')
    parser.add_argument('--source',type=Path,help='Villa vesuvius/src/vesuvius')
    parser.add_argument('--weights',type=Path,help='Reader V3 .pth')
    args=parser.parse_args()
    if args.out.exists():parser.error('Choose a fresh output directory')
    if args.render and not (args.source and args.weights):parser.error('Ink rerun needs --source and --weights')
    ensure(args.cache,'m7',args.download)
    v=zarr.open_array(str(args.cache/'m7/0'),mode='r')
    for g in GROUPS:
        d=root/'examples'/g
        p=load_mesh(d/'masked');q,h,info=repair(p,v)
        assert len(info)==12 and all(r['status']=='proposed' for r in info)
        for method,result in [('guided',q),('harmonic',h)]:
            e=np.max(abs(result-load_mesh(d/method)))
            print(g,method,'max difference',e)
            if e>.01:raise AssertionError(e)
            save_mesh(args.out/g/method,result,json.loads((d/'masked/meta.json').read_text()))
    if args.render:
        ensure(args.cache,'ct',args.download)
        net=load_reader(args.weights,args.source)
        for g in GROUPS:
            for m in ['guided','harmonic','villa','published']:
                mesh=(args.out/g/m if m in ['guided','harmonic'] else root/'examples'/g/m)
                q=args.out/g/(m+'-render');q.mkdir()
                subprocess.run([str(args.render),'-v',str(args.cache/'ct'),'-s',str(mesh),'--scale','1','-g','0','--surface-interpolation','linear','-n','24','--cache-gb','1','--voxel-size','8.64','--voxel-unit','micrometer','--tif-output',str(q)],check=True)
                a=np.stack([np.array(Image.open(t)) for t in sorted(q.glob('*.tif'))])[20:3:-1]
                assert a.shape==(17,1152,1536)
                y=ink(net,a)
                np.savez_compressed(args.out/g/(m+'.npz'),logits=y)
                saved=np.load(root/'examples'/g/(m+'.npz'))['logits']
                print(g,m,'max absolute logit difference',float(abs(y-saved).max()))
            print(json.dumps(common(g,args.out),indent=1))
if __name__=='__main__':main()
