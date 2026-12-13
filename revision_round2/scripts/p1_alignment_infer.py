"""Geometry-only alignment recovery and pseudo-label inference; never reads GT/axis/official segments."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from align_any import estimate_any

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['dev','holdout'],required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root));sys.path.insert(0,str(root/'revision_cpu/scripts'))
    from utils.scannet_io import read_ply_vertices
    from utils.pseudo_label_v2 import generate_v2_pseudo_labels
    from route_a.methods import load_frozen_geospl_parameters
    from align_raw import estimate_up
    from fast_frozen import exact_median_acceleration
    proof=json.loads((out/'metrics/fast_frozen_equivalence.json').read_text())
    if not proof.get('all_exact'):raise RuntimeError('Fast median reducer has not passed frozen-label equivalence')
    cfg=json.loads((out/'configs/alignment_lock.json').read_text());sel=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate'];pars=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    split='scannetv2_development15.txt' if a.phase=='dev' else 'scannetv2_final_holdout30.txt';ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
    for i,sid in enumerate(ids,1):
        d=root/'data/scannet/scans'/sid;v=read_ply_vertices(d/f'{sid}_vh_clean_2.ply');xyz=np.column_stack([v[k] for k in ('x','y','z')]).astype(np.float32)
        with np.load(out/'predictions/p0/autonomous'/sel/f'{sid}.npz') as z:seg=z['segment_ids']
        if len(seg)!=len(xyz):raise AssertionError(sid)
        for seed in [0]+cfg['rotation_seeds']:
            if seed:
                scene_int=int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4],'little');rot=Rotation.random(random_state=np.random.default_rng(seed+scene_int));points=rot.apply(xyz).astype(np.float32);mat=rot.as_matrix().tolist()
            else:points=xyz;mat=np.eye(3).tolist()
            for method in ['raw_z_prior','multi_axis']:
                target=out/'predictions/p1_align'/a.phase/method/f'{sid}_seed{seed}.npz';meta_path=target.with_suffix('.json')
                if meta_path.exists():
                    saved=json.loads(meta_path.read_text())
                    if saved.get('rejected') or target.exists():continue
                t=time.perf_counter();rejected=False;reason=[];diag={}
                try:
                    aligned,diag=estimate_up(points) if method=='raw_z_prior' else estimate_any(points,cfg)
                    rejected=bool(diag.get('rejected',False));reason=diag.get('reject_reasons',[])
                    if not rejected:
                        with exact_median_acceleration():labels,_,_=generate_v2_pseudo_labels(aligned,seg,None,pars)
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with target.with_suffix('.npz.tmp').open('wb') as f:np.savez_compressed(f,labels=labels.astype(np.uint8))
                        target.with_suffix('.npz.tmp').replace(target)
                except Exception as e:rejected=True;reason=['exception:'+repr(e)]
                target.parent.mkdir(parents=True,exist_ok=True)
                meta={'scene_id':sid,'phase':a.phase,'seed':seed,'method':method,'rotation_matrix':mat,'rejected':rejected,'reasons':reason,'diagnostics':diag,'seconds':time.perf_counter()-t,'exact_median_acceleration':True,'equivalence_proof':'metrics/fast_frozen_equivalence.json'}
                meta_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
                print(i,len(ids),sid,seed,method,'REJECT' if rejected else 'OK',round(meta['seconds'],2),flush=True)
if __name__=='__main__':main()
