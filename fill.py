"""Propose surfaces for enclosed rectangular holes in native-resolution tifxyz meshes."""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy.ndimage import label,find_objects,gaussian_filter as blur,map_coordinates as mc
from scipy.fft import dstn,idstn
from PIL import Image
import zarr
def load_mesh(src):
    p=np.stack([np.array(Image.open(src/(k+'.tif'))) for k in 'xyz'],axis=-1).astype('f4')
    if p.ndim!=3 or p.shape[-1]!=3:raise ValueError('Expected three single-channel TIFFs')
    return p
def solve(rhs,weight=0):
    a,b=rhs.shape[:2]
    k=4*np.sin(.5*np.pi*np.arange(1,a+1)/(a+1))[:,None]**2+4*np.sin(.5*np.pi*np.arange(1,b+1)/(b+1))[None,:]**2
    if rhs.ndim==3:k=k[:,:,None]
    return idstn(dstn(rhs,type=1,axes=(0,1),norm='ortho')/(weight+k),type=1,axes=(0,1),norm='ortho').astype('f4')
def harmonic(p):
    r=np.zeros_like(p[1:-1,1:-1],dtype='f8')
    r[0]+=p[0,1:-1];r[-1]+=p[-1,1:-1];r[:,0]+=p[1:-1,0];r[:,-1]+=p[1:-1,-1]
    out=p.copy();out[1:-1,1:-1]=solve(r)
    return out
def sample(volume,xyz):
    idx=np.moveaxis(xyz[...,::-1],-1,0)
    lo=idx.reshape(3,-1).min(1).astype(int)
    hi=idx.reshape(3,-1).max(1).astype(int)+2
    if (lo<0).any() or (hi>np.array(volume.shape)).any():raise ValueError('Region leaves the input volume')
    region=volume[tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))]
    return mc(region,idx-lo.astype('f4')[:,None,None,None],order=1,output='f4')/255
def guided(p,volume):
    zz,xx=np.gradient(p,axis=(0,1))
    n=np.cross(zz,xx).mean((0,1));n/=max(1.e-7,float(np.linalg.norm(n)))
    offsets=np.arange(-48,49,2,dtype='f4')
    a=sample(volume,p[:,:,None,:]+offsets[None,None,:,None]*n)
    if a.max()<=0:raise ValueError('No surface signal near the proposed fill')
    # Infer local tilt from gradients in the interpolated coordinate system.
    g=np.gradient(blur(a,(.75,.75,.9)),4,4,2)
    t=np.empty((*a.shape,3,3),'f4')
    for k in range(3):
        for j in range(k+1):
            t[...,k,j]=t[...,j,k]=blur(g[k]*g[j],(3,3,5))
    # Power iteration only needs the leading normal.
    v=np.zeros_like(t[...,0]);v[...,2]=1
    for _ in range(7):
        v=np.einsum('...ij,...j->...i',t,v)
        v/=np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-11)
    gradient=-4*v[...,:2]*np.sign(v[...,2:])/np.maximum(abs(v[...,2:]),.55)
    gradient=np.clip(gradient,-4,4)
    s=np.zeros(a.shape[:2],'f4')
    i,j=np.indices(s.shape,dtype='f4')
    def interp(x,h):return mc(x,[i,j,24+h/2],order=1,mode='nearest')
    for step in range(15):
        dz,dx=[interp(gradient[...,k],s) for k in range(2)]
        # Divergence of the desired changes on both sides of each interior point.
        div=.5*((dz[:-2,1:-1]-dz[2:,1:-1])+(dx[1:-1,:-2]-dx[1:-1,2:]))
        if step<6:
            h=solve(div,.0008)
        else:
            shifts=np.arange(-6,7,dtype='f4')
            f=np.stack([interp(a,s+r)-.010*r*r for r in shifts])
            k=np.exp(10*(f-f.max(0)))
            choice=s+(k*shifts[:,None,None]).sum(0)/k.sum(0)
            h=solve(div+.34*choice[1:-1,1:-1],.34)
        s[1:-1,1:-1]=np.clip(h,-37,37)
    return p+s[...,None]*n,dict(peak_support=float(interp(a,s)[1:-1,1:-1].mean()),max_shift=float(abs(s).max()))
def repair(points,volume):
    bad=(points[...,0]==-1)|~np.isfinite(points).all(-1)
    ids,_=label(bad)
    result=points.copy();base=points.copy();reports=[]
    for num,region in enumerate(find_objects(ids),1):
        sy,sx=region;y,x=sy.start,sx.start;end,right=sy.stop,sx.stop
        desc=dict(top=y,left=x,height=end-y,width=right-x)
        if not y or not x or end==len(bad) or right==bad.shape[1]:
            reports.append(dict(**desc,status='border'));continue
        crop=np.s_[y-1:end+1,x-1:right+1]
        if not np.all(ids[region]==num) or np.any(bad[crop].sum()!=(end-y)*(right-x)):
            reports.append(dict(**desc,status='nonrectangular'));continue
        if max(end-y,right-x)>96:
            reports.append(dict(**desc,status='too large'));continue
        r=harmonic(points[crop]);base[region]=r[1:-1,1:-1]
        try:proposal,metrics=guided(r,volume)
        except ValueError as e:
            reports.append(dict(**desc,status=str(e)));continue
        result[region]=proposal[1:-1,1:-1]
        reports.append(dict(**desc,status='proposed',**metrics))
    assert np.array_equal(points[~bad],result[~bad])
    return result,base,reports
def save_mesh(dest,p,meta):
    dest.mkdir(parents=True,exist_ok=False)
    for c,k in enumerate('xyz'):Image.fromarray(p[...,c].astype('f4')).save(dest/(k+'.tif'))
    a=p[(p[...,0]!=-1)&np.isfinite(p).all(-1)]
    data={k:meta[k] for k in ['scale','voxel_size_um','volume','coordinate_frame'] if k in meta}
    data.update(format='tifxyz',type='seg',uuid=dest.name,bbox=[a.min(0).tolist(),a.max(0).tolist()])
    (dest/'meta.json').write_text(json.dumps(data,indent=2))
def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh',type=Path);parser.add_argument('surface_zarr',type=Path,help='Native level 0 ZYX uint8 array')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    meta=json.loads((args.mesh/'meta.json').read_text())
    if not np.allclose(meta['scale'],[.25,.25]):parser.error('Expected scale 0.25 per axis.')
    vol=zarr.open_array(str(args.surface_zarr),mode='r')
    if vol.ndim!=3 or vol.dtype!=np.uint8:parser.error('Expected uint8 ZYX.')
    p=load_mesh(args.mesh);start=time.monotonic();q,base,report=repair(p,vol)
    save_mesh(args.out,q,meta)
    (args.out/'repair.json').write_text(json.dumps(report,indent=1))
    print('Proposals',sum(t['status']=='proposed' for t in report),'of',len(report),'in',round(time.monotonic()-start,2),'s')
if __name__=='__main__':run()
