from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root));sys.path.insert(0,str(root/'revision_cpu/scripts'))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    from utils.pseudo_label_v2 import generate_v2_pseudo_labels
    from route_a.methods import load_frozen_geospl_parameters
    from align_raw import estimate_up
    from fast_frozen import exact_median_acceleration
    selected=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate'];pars=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    cases=[];t0=time.perf_counter()
    for phase,split in [('dev','scannetv2_development15.txt'),('holdout','scannetv2_final_holdout30.txt')]:
        ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
        for i,sid in enumerate(ids,1):
            d=root/'data/scannet/scans'/sid;v=read_ply_vertices(d/f'{sid}_vh_clean_2.ply');xyz=np.column_stack([v[k] for k in ('x','y','z')]).astype(np.float32)
            for alignment in ['official','autonomous']:
                with np.load(out/'predictions/p0'/alignment/selected/f'{sid}.npz') as z:expected=z['labels'];seg=z['segment_ids']
                if alignment=='official':inp=xyz;axis=read_axis_alignment(d/f'{sid}.txt')
                else:inp,_=estimate_up(xyz);axis=None
                with exact_median_acceleration():actual,_,_=generate_v2_pseudo_labels(inp,seg,axis,pars)
                mismatch=int(np.count_nonzero(actual!=expected));cases.append({'phase':phase,'scene_id':sid,'alignment':alignment,'points':len(xyz),'mismatches':mismatch})
                if mismatch:raise AssertionError(f'{sid} {alignment}: {mismatch} mismatches')
            print(phase,i,len(ids),sid,'EXACT',flush=True)
    result={'case_count':len(cases),'point_comparisons':sum(x['points'] for x in cases),'all_exact':True,'elapsed_seconds':time.perf_counter()-t0,'frozen_source_sha256':hashlib.sha256((root/'utils/pseudo_label_v2.py').read_bytes()).hexdigest(),'cases':cases}
    (out/'metrics/fast_frozen_equivalence.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('VERIFIED',len(cases),'cases',result['point_comparisons'],'points',flush=True)
if __name__=='__main__':main()
