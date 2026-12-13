from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from exp02_03 import labels_from_features

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import load_seg_indices,apply_axis_alignment,estimate_normals,_distance_to_convex_hull
    from route_a.methods import load_frozen_geospl_parameters
    from route_a.common import confusion_matrix,metrics_from_confusion
    from utils.label_mapping import map_nyu40_to_four
    p=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    ids=[x.strip() for x in (root/'data/scannet/splits/scannetv2_final_holdout30.txt').read_text().splitlines() if x.strip()]
    if a.limit:ids=ids[:a.limit]
    rows=[];totals={f'{axis}_{sign}{deg}':np.zeros((4,4),dtype=np.int64) for axis in 'xy' for deg in (3,5,10) for sign in ('p','m')}
    for i,sid in enumerate(ids,1):
        dest=out/'metrics/exp05_perturb'/f'{sid}.json';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            obj=json.loads(dest.read_text());rows.extend(obj['rows'])
            for k,v in obj['confusions'].items():totals[k]+=np.array(v)
            print(i,len(ids),sid,'SKIP',flush=True);continue
        t=time.perf_counter();scene_dir=root/'data/scannet/scans'/sid;scene=load_scannet_scene(scene_dir,sid)
        xyz=apply_axis_alignment(scene.xyz,scene.axis_alignment)
        normals,_=estimate_normals(xyz,p.normal_k)
        gt=map_nyu40_to_four(scene.raw_labels);seg=load_seg_indices(scene_dir,sid)
        _,inv=np.unique(seg,return_inverse=True);n=int(inv.max())+1
        order=np.argsort(inv,kind='stable');bounds=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1,len(inv)]
        def med(x):return np.array([np.median(x[order[bounds[j]:bounds[j+1]]]) for j in range(n)])
        local=[];conf={};preds={}
        for axis in 'xy':
            for deg in (3,5,10):
                for sign in ('p','m'):
                    key=f'{axis}_{sign}{deg}';angle=deg if sign=='p' else -deg
                    rot=Rotation.from_euler(axis,angle,degrees=True)
                    points=rot.apply(xyz);normal_z=np.abs(rot.apply(normals)[:,2]);z=points[:,2]
                    boundary=_distance_to_convex_hull(points[:,:2])
                    lo=np.full(n,np.inf);hi=np.full(n,-np.inf);np.minimum.at(lo,inv,z);np.maximum.at(hi,inv,z)
                    f=SimpleNamespace(z=z,abs_normal_z=normal_z,boundary_distance=boundary,inverse=inv,segment_z=med(z),segment_normal_z=med(normal_z),segment_boundary=med(boundary),segment_z_span=hi-lo,segment_count=n)
                    pred=labels_from_features(f,p,'robust');preds[key]=pred.astype(np.uint8)
                    cm=confusion_matrix(gt,pred);conf[key]=cm.tolist();totals[key]+=cm;m=metrics_from_confusion(cm)
                    row={'scene_id':sid,'axis':axis,'angle_deg':angle,'miou':m['miou_percent'],'oa':m['overall_accuracy_percent']}
                    for k,v in m['per_class_iou_percent'].items():row[k+'_iou']=v
                    local.append(row)
        dest.write_text(json.dumps({'rows':local,'confusions':conf,'seconds':time.perf_counter()-t},indent=2),encoding='utf-8')
        target=out/'predictions/exp05_perturb'/f'{sid}.npz';target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,**preds)
        rows.extend(local);print(i,len(ids),sid,'sec',round(time.perf_counter()-t,1),flush=True)
    if a.limit:return
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/exp05_perturb_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={k:metrics_from_confusion(v) for k,v in totals.items()}
    (out/'metrics/exp05_perturb_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps({k:round(v['miou_percent'],2) for k,v in summary.items()}),flush=True)
if __name__=='__main__':main()
