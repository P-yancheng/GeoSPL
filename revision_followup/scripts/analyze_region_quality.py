"""Score official and frozen autonomous mesh regions, including oracle mIoU.

Ground truth enters only this diagnostic script, never the archived p0 inference.
"""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def dump(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def metrics(cm):
    tp=np.diag(cm);support=cm.sum(1);pred=cm.sum(0);union=support+pred-tp
    iou=np.divide(tp,union,out=np.full(4,np.nan),where=union>0)*100
    acc=np.divide(tp,support,out=np.full(4,np.nan),where=support>0)*100
    return {'miou':float(np.nanmean(iou)),'oa':float(tp.sum()/cm.sum()*100),'macc':float(np.nanmean(acc)),
      **{c+'_iou':float(iou[i]) for i,c in enumerate(('floor','wall','ceiling','object'))}}

def analyze(gt,region_ids,faces):
    n=len(gt);valid=(gt>=0)&(gt<4);unique,inv=np.unique(region_ids,return_inverse=True)
    r=len(unique);sizes=np.bincount(inv,minlength=r)
    count=np.bincount(inv[valid]*4+gt[valid].astype(np.int64),minlength=r*4).reshape(r,4)
    valid_sizes=count.sum(1);majority=count.argmax(1)
    good=valid_sizes>0
    purity=count.max(1)[good]/valid_sizes[good]
    oracle=majority[inv]
    cm=np.bincount(gt[valid].astype(np.int64)*4+oracle[valid],minlength=16).reshape(4,4)
    edges=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]),axis=0)
    edges=edges[inv[edges[:,0]]==inv[edges[:,1]]]
    graph=coo_matrix((np.ones(len(edges)*2,dtype=np.uint8),
       (np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n)).tocsr()
    ncomp,comp=connected_components(graph,directed=False)
    # Number of distinct graph components within each semantic-agnostic region.
    keys=np.unique(inv.astype(np.int64)*ncomp+comp.astype(np.int64))
    component_per_region=np.bincount(keys//ncomp,minlength=r)
    return {'point_count':n,'valid_points':int(valid.sum()),'region_count':r,
      'mean_region_points':float(sizes.mean()),'median_region_points':float(np.median(sizes)),
      'p10_region_points':float(np.quantile(sizes,.1)),'p90_region_points':float(np.quantile(sizes,.9)),
      'p99_region_points':float(np.quantile(sizes,.99)),'singleton_region_fraction':float(np.mean(sizes==1)),
      'unassigned_vertex_fraction':float(np.mean(region_ids<0)),
      'unweighted_purity':float(np.mean(purity)),'weighted_oracle_oa':float(np.trace(cm)/cm.sum()),
      'cross_semantic_region_fraction':float(np.mean((count>0).sum(1)[good]>1)),
      'disconnected_region_fraction':float(np.mean(component_per_region>1)),
      'extra_connected_components':int(component_per_region.sum()-r),
      **{'oracle_'+k:v for k,v in metrics(cm).items()},
      'oracle_confusion_json':json.dumps(cm.tolist(),separators=(',',':'))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--max-scenes',type=int,default=0);a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import load_seg_indices
    from utils.label_mapping import map_nyu40_to_four
    all_ids=[]
    for phase,split in [('dev','scannetv2_development15.txt'),('holdout','scannetv2_final_holdout30.txt')]:
        ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
        all_ids.extend((phase,sid) for sid in ids)
    target=all_ids[:a.max_scenes] if a.max_scenes else all_ids
    scene_dir=out/'02_supersegment_diagnosis/scenes';scene_dir.mkdir(parents=True,exist_ok=True)
    for pos,(phase,sid) in enumerate(target,1):
        result=scene_dir/f'{sid}.json'
        if result.exists():print(pos,sid,'SKIP',flush=True);continue
        t=time.perf_counter();d=root/'data/scannet/scans'/sid
        scene=load_scannet_scene(d,sid);gt=map_nyu40_to_four(scene.raw_labels)
        official=load_seg_indices(d,sid)
        with np.load(root/'revision_round2/predictions/p0/official/MESH_rgb_45'/f'{sid}.npz',allow_pickle=False) as z:autonomous=z['segment_ids']
        mesh=o3d.io.read_triangle_mesh(str(d/f'{sid}_vh_clean_2.ply'))
        vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles,dtype=np.int32)
        if len(vertices)!=len(gt) or len(official)!=len(gt) or len(autonomous)!=len(gt):raise RuntimeError(f'{sid}: point/index mismatch')
        if np.max(np.abs(vertices-scene.xyz))>1e-5:raise RuntimeError(f'{sid}: mesh coordinates mismatch')
        if len(faces) and (faces.min()<0 or faces.max()>=len(gt)):raise RuntimeError(f'{sid}: triangle index out of range')
        a1=analyze(gt,official,faces);a2=analyze(gt,autonomous,faces)
        payload={'phase':phase,'scene_id':sid,'official':a1,'MESH_rgb_45':a2,'seconds':time.perf_counter()-t,
          'source_mesh':str(d/f'{sid}_vh_clean_2.ply'),'source_segments':str(d/f'{sid}_vh_clean_2.0.010000.segs.json'),
          'source_autonomous_regions':str(root/'revision_round2/predictions/p0/official/MESH_rgb_45'/f'{sid}.npz')}
        result.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        print(pos,len(target),sid,'oracle',round(a1['oracle_miou'],2),round(a2['oracle_miou'],2),'sec',round(payload['seconds'],2),flush=True)
    rows=[]
    for phase,sid in all_ids:
        result=scene_dir/f'{sid}.json'
        if not result.exists():continue
        x=json.loads(result.read_text(encoding='utf-8'))
        for method in ('official','MESH_rgb_45'):
            rows.append({'phase':phase,'scene_id':sid,'method':method,**x[method]})
    if rows:dump(out/'02_supersegment_diagnosis/region_quality_oracle_per_scene.csv',rows)
    print('diagnostic rows',len(rows))

if __name__=='__main__':main()
