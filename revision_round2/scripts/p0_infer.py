"""P0 prediction only: reads geometry/RGB and optional official alignment, never labels."""
from __future__ import annotations
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np,psutil
from mesh_planar import mesh_regions

def predict(root,out,sid,cfg,alignment):
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'revision_cpu/scripts'))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    from utils.pseudo_label_v2 import generate_v2_pseudo_labels
    from route_a.methods import load_frozen_geospl_parameters
    from region_grow import region_ids
    from align_raw import estimate_up
    d=root/'data/scannet/scans'/sid;mesh_path=d/f'{sid}_vh_clean_2.ply';mesh=read_ply_vertices(mesh_path)
    xyz=np.column_stack([mesh[k] for k in ('x','y','z')]).astype(np.float32)
    rgb=np.column_stack([mesh[k] for k in ('red','green','blue')]).astype(np.float32)/255
    pars=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    t=time.perf_counter()
    if cfg['algorithm']=='voxel_region_growing':
        seg=region_ids(xyz,cfg['voxel_m'],normal_cos=cfg['normal_cos']);info={'algorithm':'voxel_region_growing'}
    else:
        seg,info=mesh_regions(mesh_path,tile_m=cfg['tile_m'],normal_cos=cfg['normal_cos'],plane_offset_m=cfg['plane_offset_m'],rgb_distance_max=cfg.get('rgb_distance_max'),region_plane_max_m=cfg.get('region_plane_max_m'))
    segment_seconds=time.perf_counter()-t
    if len(seg)!=len(xyz) or np.any(seg<0):raise AssertionError('Unassigned or count mismatch')
    t=time.perf_counter()
    if alignment=='official':
        axis=read_axis_alignment(d/f'{sid}.txt');inp=xyz;align_info={'source':'official_axisAlignment'}
    elif alignment=='autonomous':
        inp,align_info=estimate_up(xyz);axis=None
    else:raise ValueError(alignment)
    alignment_seconds=time.perf_counter()-t
    t=time.perf_counter();labels,_,_=generate_v2_pseudo_labels(inp,seg,axis,pars);class_seconds=time.perf_counter()-t
    target=out/'predictions/p0'/alignment/cfg['id']/f'{sid}.npz';target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix('.npz.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,labels=labels.astype(np.uint8),segment_ids=seg.astype(np.int32))
    temp.replace(target)
    meta={'scene_id':sid,'candidate':cfg['id'],'alignment':alignment,'point_count':len(xyz),'segment_seconds':segment_seconds,'alignment_seconds':alignment_seconds,'classification_seconds':class_seconds,'total_seconds':segment_seconds+alignment_seconds+class_seconds,'rss_after_mb':psutil.Process().memory_info().rss/1e6,'segments':int(len(np.unique(seg))),'segment_details':info,'alignment_details':align_info}
    target.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return meta
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',choices=['dev','holdout'],required=True);ap.add_argument('--alignment',choices=['official','autonomous'],default='official');ap.add_argument('--candidate',default='all');ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
    root=a.root.resolve();out=a.out.resolve();lock=json.loads((out/'configs/p0_candidate_lock.json').read_text());configs=lock['candidates']
    if a.candidate!='all':configs=[c for c in configs if c['id']==a.candidate]
    if not configs:raise ValueError('Unknown candidate')
    if a.phase=='holdout' and a.candidate=='all':raise ValueError('Holdout requires one locked candidate')
    if a.phase == "holdout":
        selection = json.loads((out / "configs/p0_dev_selection.json").read_text())
        if a.candidate != selection["selected_candidate"] or a.limit:
            raise ValueError("Use the complete locked candidate on holdout.")
    split='scannetv2_development15.txt'  if a.phase=='dev' else 'scannetv2_final_holdout30.txt'
    ids=[x.strip() for x in (root/'data/scannet/splits'/split).read_text().splitlines() if x.strip()]
    if a.limit:ids=ids[:a.limit]
    for cfg in configs:
        for i,sid in enumerate(ids,1):
            target=out/'predictions/p0'/a.alignment/cfg['id']/f'{sid}.npz'
            if target.exists() and target.with_suffix('.json').exists():print(cfg['id'],i,len(ids),sid,'SKIP',flush=True);continue
            if psutil.disk_usage(str(out)).free<5*(2**30):raise RuntimeError('Output volume has less than 5 GiB free')
            try:
                meta=predict(root,out,sid,cfg,a.alignment);print(cfg['id'],i,len(ids),sid,meta['segments'],round(meta['total_seconds'],2),flush=True)
            except Exception as e:
                log=out/'logs/p0_failures.jsonl';log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('a',encoding='utf-8') as f:f.write(json.dumps({'candidate':cfg['id'],'scene_id':sid,'alignment':a.alignment,'error':repr(e)})+'\n')
                print('FAIL',cfg['id'],sid,repr(e),flush=True)
                raise
if __name__=='__main__':main()
