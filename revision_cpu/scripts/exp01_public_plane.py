"""Open3D robust planar patches (Ara\xfajo & Oliveira 2020) plus explicit four-class adaptation."""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np,psutil,open3d as o3d

def predict(xyz):
    points=np.asarray(xyz,dtype=np.float64)
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points)
    reduced=cloud.voxel_down_sample(.07)
    if len(reduced.points)>30000:
        reduced=reduced.select_by_index(np.linspace(0,len(reduced.points)-1,30000,dtype=int).tolist())
    reduced.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    patches=reduced.detect_planar_patches(normal_variance_threshold_deg=60,coplanarity_deg=75,outlier_ratio=.75,min_plane_edge_length=.25,min_num_points=30,search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    pred=np.full(len(points),3,dtype=np.uint8)
    assigned=np.zeros(len(points),bool)
    low=float(np.quantile(points[:,2],.20));high=float(np.quantile(points[:,2],.80))
    info=[]
    for box in sorted(patches,key=lambda b:-np.prod(b.extent)):
        normal=np.asarray(box.R)[:,2];center=np.asarray(box.center);extent=np.asarray(box.extent)
        vertical=abs(float(normal[2]))
        if vertical>.9:
            cls=0 if abs(center[2]-low)<abs(center[2]-high) else 2
        elif vertical<.35 and max(extent)>.8:cls=1
        else:continue
        idx=np.asarray(box.get_point_indices_within_bounding_box(cloud.points),dtype=np.int64)
        idx=idx[~assigned[idx]]
        pred[idx]=cls;assigned[idx]=True
        info.append({'class':int(cls),'assigned':len(idx),'center_z':float(center[2])})
    return pred,info,len(reduced.points),len(patches)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',choices=['dev','holdout'],required=True);ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import apply_axis_alignment
    from utils.label_mapping import map_nyu40_to_four
    from route_a.common import confusion_matrix,metrics_from_confusion
    split='scannetv2_dev3.txt' if a.phase=='dev' else 'scannetv2_final_holdout30.txt'
    ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
    if a.limit:ids=ids[:a.limit]
    proc=psutil.Process();rows=[];total=np.zeros((4,4),np.int64)
    for i,sid in enumerate(ids,1):
        dest=out/'metrics/exp01_public'/a.phase/f'{sid}.json';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            obj=json.loads(dest.read_text());rows.append(obj['metrics']);total+=np.array(obj['confusion']);print(i,sid,'SKIP',flush=True);continue
        scene=load_scannet_scene(root/'data/scannet/scans'/sid,sid)
        xyz=apply_axis_alignment(scene.xyz,scene.axis_alignment)
        t=time.perf_counter();pred,patch_info,reduced_count,patch_count=predict(xyz);elapsed=time.perf_counter()-t
        gt=map_nyu40_to_four(scene.raw_labels);cm=confusion_matrix(gt,pred);total+=cm;m=metrics_from_confusion(cm)
        row={'scene_id':sid,'point_count':len(xyz),'sample_count':reduced_count,'patch_count':patch_count,'seconds':elapsed,'rss_mb':proc.memory_info().rss/1e6,'miou':m['miou_percent'],'oa':m['overall_accuracy_percent']}
        for k,v in m['per_class_iou_percent'].items():row[k+'_iou']=v
        dest.write_text(json.dumps({'metrics':row,'confusion':cm.tolist(),'patches':patch_info},indent=2),encoding='utf-8')
        if a.phase=='holdout':
            p=out/'predictions/exp01_public'/f'{sid}.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,labels=pred)
        rows.append(row);print(i,len(ids),sid,'patches',patch_count,'miou',round(row['miou'],2),'sec',round(elapsed,1),flush=True)
    if a.limit:return
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables'/f'exp01_public_{a.phase}.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=metrics_from_confusion(total);(out/'metrics'/f'exp01_public_{a.phase}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',summary['miou_percent'],flush=True)
if __name__=='__main__':main()
