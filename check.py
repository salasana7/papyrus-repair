"""Recompute paired geometry and ink metrics from the packaged arrays. No models or network."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter
from fill import load_mesh
root=Path(__file__).resolve().parent
def inkstat(value,lab):
    v=value.ravel();lab=lab.ravel()
    pos=int(lab.sum());neg=int(len(lab)-pos)
    if not pos or not neg:return None
    order=np.argsort(-v,kind='stable')
    ends=np.r_[np.nonzero(np.diff(v[order]))[0],len(order)-1]
    tp=lab[order].cumsum()[ends];fp=ends+1-tp
    ap=(tp/(ends+1)*np.diff(np.r_[0,tp])).sum()/pos
    k=np.searchsorted(fp,.05*neg,side='right')-1
    hits=int(tp[k]) if k>=0 else 0
    return dict(ink=pos,background=neg,hits=hits,false=int(fp[k]) if k>=0 else 0,ap=float(ap),recall=hits/pos)
def common(group,base=None):
    folder=root/'examples'/group
    p=load_mesh(folder/'masked')
    mask=p[...,0]<0
    assert mask.sum()==49152
    ref=load_mesh(folder/'published')
    a,b=np.gradient(ref.astype('f8'),axis=(0,1));axis=np.cross(a,b)
    axis/=np.linalg.norm(axis,axis=-1,keepdims=True).clip(1.e-6)
    with np.load(folder/'labels.npz') as labels:
        valid=labels['certainty']&mask.repeat(4,0).repeat(4,1)
        ink=labels['ink']
    metrics={}
    for m in ['harmonic','villa','guided','published']:
        q=load_mesh(folder/m)
        assert np.array_equal(p[~mask],q[~mask])
        err=np.abs(((q-ref)*axis).sum(-1))[mask]
        row=dict(median_normal=float(np.median(err)),inside3=int((err<=3).sum()),over10=int((err>10).sum()))
        src=folder if base is None else base/group
        values=gaussian_filter(np.load(src/(m+'.npz'))['logits'],4)
        row.update(inkstat(values[valid],ink[valid]))
        metrics[m]=row
    return metrics
def main():
    manifest=root/'checksums.sha256'
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            h,f=line.split('  ',1)
            assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    for g in ('w058','w060'):
        results=common(g)
        for m,r in results.items():
            expected=json.loads((root/'metrics.json').read_text())[g][m]
            for key,v in r.items():assert np.isclose(v,expected[key],atol=1.e-6),(g,m,key,v)
            print(g,m,'  within three voxels %.1f%%  ink recall %.1f%%  average precision %.3f'%(r['inside3']/491.52,100*r['recall'],r['ap']))
    print('All packaged results match.')
if __name__=='__main__':main()
