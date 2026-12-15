"""Recompute the exploratory V4 scores from the CT renders already made by replay.py."""
import argparse,torch,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from check import root,inkstat
from replay import load_reader,sha
from fill import load_mesh
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rerun_dir',type=Path)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True,help='V3 for the architecture')
    parser.add_argument('--v4',type=Path,required=True)
    a=parser.parse_args()
    assert sha(a.v4)=='d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb'
    model=load_reader(a.weights,a.source)
    model.load_state_dict(torch.load(a.v4,map_location='cpu',weights_only=True,mmap=True)['model'],strict=True,assign=True)
    model.eval()
    win=np.maximum(.0001,np.outer(np.hanning(384),np.hanning(384))).astype('f4')
    expected=json.load(open(root/'data/secondary-v4.json'))
    with torch.inference_mode():
        for g in expected:
            case=root/'examples'/g
            with np.load(case/'labels.npz') as labels:
                valid=labels['certainty']&(load_mesh(case/'masked')[...,0]<0).repeat(4,0).repeat(4,1)
                lab=labels['ink']
            for m in expected[g]:
                folder=a.rerun_dir/g/(m+'-render')
                ct=np.stack([np.array(Image.open(x)) for x in sorted(folder.glob('*.tif'))])[20:3:-1]
                assert ct.shape==(17,1152,1536)
                values=np.zeros(ct.shape[1:],'f4');mass=np.zeros_like(values)
                for i in range(0,769,192):
                    for j in range(0,1153,192):
                        x=ct[:,i:i+384,j:j+384]
                        lo,hi=np.percentile(x,[1,99]);t=np.clip(x.astype('f4'),lo,hi)
                        mid=np.median(t);mad=np.median(np.abs(t-mid))
                        b=((t-mid)/(1.4826*mad or x.std() or 1)).astype('f4')
                        s=model(torch.from_numpy(np.ascontiguousarray(b))[None,None])['ink']
                        if isinstance(s,(tuple,list)):s=s[0]
                        sl=np.s_[i:i+384,j:j+384]
                        values[sl]+=s[0,0].numpy()*win;mass[sl]+=win
                sm=gaussian_filter(values/mass,4)
                r=inkstat(sm[valid],lab[valid])
                print(g,m,r,'reference recall',expected[g][m]['recall'],flush=True)
                assert np.isclose(r['recall'],expected[g][m]['recall'],atol=.001)
if __name__=='__main__':main()
