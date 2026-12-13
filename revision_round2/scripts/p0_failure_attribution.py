"""Descriptive geometry diagnostics; never used for candidate selection."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
def anchors(z,n,p):
    from utils.pseudo_label_v2 import _histogram_mode
    floor=z[(n>=p.floor_normal_min)&(z<=np.quantile(z,.25))]
    ceil=z[(n>=p.ceiling_normal_min)&(z>=np.quantile(z,.90))]
    return _histogram_mode(floor,p.histogram_bin,float(np.quantile(z,.02))),_histogram_mode(ceil,p.histogram_bin,float(np.quantile(z,.98)))
def region_stats(z,n,seg,p):
    _,inv=np.unique(seg,return_inverse=True);count=np.bincount(inv);lo=np.full(len(count),np.inf);hi=np.full(len(count),-np.inf);np.minimum.at(lo,inv,z);np.maximum.at(hi,inv,z);span=hi-lo
    total=np.bincount(inv,weights=n,minlength=len(count))/count;var=np.maximum(0,np.bincount(inv,weights=n*n,minlength=len(count))/count-total*total)
    return {'region_count':len(count),'median_span_m':float(np.median(span)),'point_fraction_span_ge_1m':float(np.mean(span[inv]>=p.wall_vertical_span)),'point_weighted_normal_z_std':float(np.average(np.sqrt(var),weights=count))}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root));sys.path.insert(0,str(root/'revision_cpu/scripts'))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    from utils.pseudo_label_v2 import apply_axis_alignment,estimate_normals,load_seg_indices
    from route_a.methods import load_frozen_geospl_parameters
    from align_raw import estimate_up
    pars=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json');sel=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate'];rows=[]
    for phase,split in [('dev','scannetv2_development15.txt'),('holdout','scannetv2_final_holdout30.txt')]:
        ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
        for i,sid in enumerate(ids,1):
            d=root/'data/scannet/scans'/sid;v=read_ply_vertices(d/f'{sid}_vh_clean_2.ply');xyz=np.column_stack([v[k] for k in ('x','y','z')]).astype(np.float32);official=apply_axis_alignment(xyz,read_axis_alignment(d/f'{sid}.txt'));on,_=estimate_normals(official,pars.normal_k);oz=official[:,2];on=np.abs(on[:,2]);of,oc=anchors(oz,on,pars)
            auto,_=estimate_up(xyz);an,_=estimate_normals(auto,pars.normal_k);az=auto[:,2];an=np.abs(an[:,2]);af,ac=anchors(az,an,pars)
            official_seg=load_seg_indices(d,sid)
            with np.load(out/'predictions/p0/official'/sel/f'{sid}.npz') as z:own=z['segment_ids']
            r={'phase':phase,'scene_id':sid,'official_floor_anchor_m':of,'official_ceiling_anchor_m':oc,'auto_floor_anchor_m':af,'auto_ceiling_anchor_m':ac,'floor_anchor_shift_m':af-of,'ceiling_anchor_shift_m':ac-oc}
            for prefix,seg in [('official',official_seg),('selected',own)]:
                for k,val in region_stats(oz,on,seg,pars).items():r[prefix+'_'+k]=val
            rows.append(r);print(phase,i,len(ids),sid,flush=True)
    with (out/'tables/p0_geometry_failure_attribution.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
