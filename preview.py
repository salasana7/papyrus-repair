"""Preview a rectangular replacement in a new tifxyz folder."""
from pathlib import Path
import argparse,json,numpy as np,zarr
from fill import load_mesh,repair,save_mesh
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh',type=Path);parser.add_argument('surface_zarr',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--box',type=int,nargs=4,metavar=('ROW','COL','HEIGHT','WIDTH'),required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output path')
    meta=json.loads((args.mesh/'meta.json').read_text())
    if not np.allclose(meta['scale'],[.25,.25]):parser.error('Expected a mesh with scale 0.25 along both axes.')
    p=load_mesh(args.mesh);i,j,h,w=args.box
    if min(i,j,h,w)<1 or i+h>=p.shape[0] or j+w>=p.shape[1] or max(h,w)>96:
        parser.error('Box must fit inside the mesh with a one-vertex margin and sides <=96.')
    crop=np.s_[i-1:i+h+1,j-1:j+w+1]
    r=p[crop].copy();r[1:-1,1:-1]=-1
    array=zarr.open_array(str(args.surface_zarr),mode='r')
    if array.ndim!=3 or array.dtype!=np.uint8:parser.error('Expected uint8 ZYX.')
    result,_,records=repair(r,array)
    if len(records)!=1 or records[0]['status']!='proposed':
        parser.error('The box needs an intact outer ring and a surface prediction. '+str(records))
    p[crop]=result
    save_mesh(args.output,p,meta)
    records[0].update(top=i,left=j)
    (args.output/'repair.json').write_text(json.dumps(records,indent=2))
    print('Wrote proposal to',args.output)
if __name__=='__main__':main()
