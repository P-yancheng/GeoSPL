from __future__ import annotations
import argparse,csv,json,sys,time
from dataclasses import replace
from pathlib import Path
import numpy as np

def modal(z,n,bin_width,fmin,cmin,mode):
    from utils.pseudo_label_v2 import _histogram_mode
    floor=z[(n>=fmin)&(z<=np.quantile(z,.25))]
    ceil=z[(n>=cmin)&(z>=np.quantile(z,.90))]
    return (_histogram_mode(floor,bin_width,float(np.quantile(z,.02))),
            _histogram_mode(ceil,bin_width,float(np.quantile(z,.98))))

def labels_from_features(f,p,aggregation='robust'):
    z=f.z;n=f.abs_normal_z;b=f.boundary_distance;inv=f.inverse
    fl,cl=modal(z,n,p.histogram_bin,p.floor_normal_min,p.ceiling_normal_min,'x')
    # Pointwise labels and majority voting have no segment span at decision
    # time. The mean and median variants below retain it; the matched no-span
    # comparison is implemented separately in route_a/methods.py.
    if aggregation in ('point','vote'):
        zv=z;nv=n;bv=b;span=np.zeros(len(z));ix=None
    else:
        ix=inv;span=f.segment_z_span
        if aggregation=='mean':
            ct=np.bincount(inv,minlength=f.segment_count)
            zv=np.bincount(inv,weights=z,minlength=f.segment_count)/ct
            nv=np.bincount(inv,weights=n,minlength=f.segment_count)/ct
            bv=np.bincount(inv,weights=b,minlength=f.segment_count)/ct
        else:
            zv=f.segment_z;nv=f.segment_normal_z;bv=f.segment_boundary
    result=np.full(len(zv),3,dtype=np.uint8)
    floor=(zv<=fl+p.floor_offset)&(nv>=p.floor_normal_min)
    ceiling=(~floor)&(zv>=cl-p.ceiling_offset)&(nv>=p.ceiling_normal_min)
    wall=(~floor)&(~ceiling)&(nv<=p.wall_normal_max)&((bv<=p.wall_boundary_distance)|(span>=p.wall_vertical_span))
    result[floor]=0;result[ceiling]=2;result[wall]=1
    if aggregation=='vote':
        votes=np.bincount(inv*4+result.astype(np.int64),minlength=f.segment_count*4).reshape(-1,4)
        return votes.argmax(axis=1).astype(np.uint8)[inv]
    return result if ix is None else result[ix]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dev-only',action='store_true')
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(root))
    from route_a.methods import load_frozen_geospl_parameters,prepare_geospl_features
    from route_a.common import confusion_matrix,metrics_from_confusion
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import load_seg_indices,generate_v2_pseudo_labels
    from utils.label_mapping import map_nyu40_to_four
    p=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    choices={}
    for field in p.__dataclass_fields__:
        v=getattr(p,field)
        for label,factor in [('low',.8),('high',1.2)]:
            new=max(4,int(round(v*factor))) if field=='normal_k' else v*factor
            choices[field+'_'+label]=replace(p,**{field:new})
    split_name='scannetv2_dev3.txt' if a.dev_only else 'scannetv2_final_holdout30.txt'
    ids=[x.strip() for x in (root/'data/scannet/splits'/split_name).read_text().splitlines() if x.strip()]
    rows=[];totals={k:np.zeros((4,4),dtype=np.int64) for k in ['B_Point','B_Vote','B_Mean','B_Robust']+list(choices)}
    for pos,sid in enumerate(ids,1):
        target=out/'metrics'/('dev' if a.dev_only else 'holdout')/f'{sid}.json';target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            obj=json.loads(target.read_text());rows.append(obj['metrics'])
            for k,cm in obj['confusions'].items():totals[k]+=np.array(cm,dtype=np.int64)
            print(pos,sid,'SKIP',flush=True);continue
        scene_dir=(root/'data/scannet/scans' if a.dev_only else root/'data/scannet/scans')/sid
        scene=load_scannet_scene(scene_dir,sid);seg=load_seg_indices(scene_dir,sid)
        if len(seg)!=len(scene.xyz):raise ValueError(f'{sid} point/segment mismatch')
        gt=map_nyu40_to_four(scene.raw_labels)
        start=time.perf_counter();features=prepare_geospl_features(scene.xyz,seg,scene.axis_alignment,p)
        feature_seconds=time.perf_counter()-start
        frozen,_,_=generate_v2_pseudo_labels(scene.xyz,seg,scene.axis_alignment,p)
        robust=labels_from_features(features,p,'robust')
        if not np.array_equal(frozen,robust):raise AssertionError(f'{sid}: frozen method mismatch {np.count_nonzero(frozen!=robust)}')
        if not a.dev_only:
            with np.load(root/'data/scannet/cache_holdout30'/f'{sid}.npz') as z:
                if not np.array_equal(frozen,z['b2_labels']):raise AssertionError(f'{sid}: cache B2 mismatch')
        preds={'B_Point':labels_from_features(features,p,'point'),'B_Vote':labels_from_features(features,p,'vote'),'B_Mean':labels_from_features(features,p,'mean'),'B_Robust':robust}
        for name,config in choices.items():
            f=prepare_geospl_features(scene.xyz,seg,scene.axis_alignment,config) if name.startswith('normal_k_') else features
            preds[name]=labels_from_features(f,config,'robust')
        c={k:confusion_matrix(gt,v) for k,v in preds.items()}
        met={k:metrics_from_confusion(cm) for k,cm in c.items()}
        row={'scene_id':sid,'point_count':len(seg),'segment_count':len(np.unique(seg)),'feature_seconds':feature_seconds}
        for key,m in met.items():row[key+'_miou']=m['miou_percent'];row[key+'_oa']=m['overall_accuracy_percent']
        target.write_text(json.dumps({'metrics':row,'confusions':{k:v.tolist() for k,v in c.items()}},indent=2),encoding='utf-8')
        rows.append(row)
        for k,cm in c.items():totals[k]+=cm
        print(pos,len(ids),sid,'robust',round(row['B_Robust_miou'],2),'sec',round(time.perf_counter()-start,1),flush=True)
    if a.dev_only:print('DEVELOPMENT PASS',len(rows));return
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/exp02_03_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={k:metrics_from_confusion(cm) for k,cm in totals.items()}
    (out/'metrics/exp02_03_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps({k:round(v['miou_percent'],3) for k,v in summary.items()}),flush=True)
if __name__=='__main__':main()
