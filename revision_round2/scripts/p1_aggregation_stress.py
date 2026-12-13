"""Paired mean/median region aggregation under locked artificial perturbations."""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np

MODES=['B_Mean_full','B_Robust_full','B_Point_no_span','B_Vote_no_span','B_Mean_no_span','B_Robust_no_span']
def medians(values,inv,count):
    order=np.argsort(inv,kind='stable');v=values[order];g=inv[order];bounds=np.r_[0,np.flatnonzero(np.diff(g))+1,len(g)]
    out=np.empty(count,dtype=np.float64)
    for lo,hi in zip(bounds[:-1],bounds[1:]):out[g[lo]]=np.median(v[lo:hi])
    return out
def modes_from_features(f,p,arrays=None):
    z,n,b=arrays if arrays is not None else (f.z,f.abs_normal_z,f.boundary_distance)
    inv=f.inverse;count=f.segment_count;ct=np.bincount(inv,minlength=count)
    if arrays is None:
        medz,medn,medb,span=f.segment_z,f.segment_normal_z,f.segment_boundary,f.segment_z_span
    else:
        medz,medn,medb=[medians(v,inv,count) for v in (z,n,b)]
        lo=np.full(count,np.inf);hi=np.full(count,-np.inf);np.minimum.at(lo,inv,z);np.maximum.at(hi,inv,z);span=hi-lo
    meanz,meann,meanb=[np.bincount(inv,weights=v,minlength=count)/ct for v in (z,n,b)]
    def classify(zv,nv,bv,sv):
        lab=np.full(len(zv),3,dtype=np.uint8)
        floor=(zv<=f.floor_level+p.floor_offset)&(nv>=p.floor_normal_min)
        ceil=(~floor)&(zv>=f.ceiling_level-p.ceiling_offset)&(nv>=p.ceiling_normal_min)
        wall=(~floor)&(~ceil)&(nv<=p.wall_normal_max)&((bv<=p.wall_boundary_distance)|(sv>=p.wall_vertical_span))
        lab[floor]=0;lab[ceil]=2;lab[wall]=1
        return lab
    point=classify(z,n,b,np.zeros(len(z)))
    votes=np.bincount(inv*4+point.astype(np.int64),minlength=count*4).reshape(-1,4).argmax(axis=1).astype(np.uint8)[inv]
    return {'B_Mean_full':classify(meanz,meann,meanb,span)[inv],'B_Robust_full':classify(medz,medn,medb,span)[inv],'B_Point_no_span':point,'B_Vote_no_span':votes,'B_Mean_no_span':classify(meanz,meann,meanb,np.zeros(count))[inv],'B_Robust_no_span':classify(medz,medn,medb,np.zeros(count))[inv]}
def bootstrap(x):
    x=np.asarray(x);rng=np.random.default_rng(20261203);b=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return [float(np.quantile(b,.025)),float(np.quantile(b,.975))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--phase',choices=['dev','holdout'],required=True);a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from route_a.methods import load_frozen_geospl_parameters,prepare_geospl_features
    from route_a.common import confusion_matrix,metrics_from_confusion
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import load_seg_indices,generate_v2_pseudo_labels
    from utils.label_mapping import map_nyu40_to_four
    lock=json.loads((out/'configs/p1_robustness_lock.json').read_text());p=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    split='scannetv2_development15.txt' if a.phase=='dev' else 'scannetv2_final_holdout30.txt';ids=[x.strip() for x in (root/'data/scannet/splits'/split).read_text().splitlines() if x.strip()]
    all_rows=[];total={}
    for i,sid in enumerate(ids,1):
        dest=out/'metrics/p1_stress'/a.phase/f'{sid}.json';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            data=json.loads(dest.read_text());all_rows.extend(data['rows'])
            for key,cm in data['confusions'].items():total[key]=total.get(key,np.zeros((4,4),np.int64))+np.asarray(cm)
            print(i,len(ids),sid,'SKIP',flush=True);continue
        d=root/'data/scannet/scans'/sid;s=load_scannet_scene(d,sid);seg=load_seg_indices(d,sid);gt=map_nyu40_to_four(s.raw_labels)
        base=prepare_geospl_features(s.xyz,seg,s.axis_alignment,p);frozen,_,_=generate_v2_pseudo_labels(s.xyz,seg,s.axis_alignment,p)
        rows=[];conf={}
        conditions=[('clean',0,0)]
        conditions += [('coord_gaussian',v,seed) for v in lock['coordinate_gaussian_sigma_m'] for seed in lock['seeds']]
        conditions += [('feature_contamination',v,seed) for v in lock['point_feature_contamination_fraction'] for seed in lock['seeds']]
        for typ,level,seed in conditions:
            t=time.perf_counter();rng=np.random.default_rng(seed)
            if typ=='coord_gaussian':
                noisy=s.xyz+rng.normal(0,level,size=s.xyz.shape).astype(np.float32)
                f=prepare_geospl_features(noisy,seg,s.axis_alignment,p);arr=None
            elif typ=='feature_contamination':
                f=base;n=len(f.z);ix=rng.choice(n,size=max(1,round(level*n)),replace=False)
                z=f.z.copy();normal=f.abs_normal_z.copy();boundary=f.boundary_distance.copy();z[ix]+=.5;normal[ix]=1-normal[ix];boundary[ix]+=.5;arr=(z,normal,boundary)
            else:f=base;arr=None
            preds=modes_from_features(f,p,arr)
            if typ=='clean' and not np.array_equal(preds['B_Robust_full'],frozen):raise AssertionError(sid+' clean frozen mismatch')
            for mode,pred in preds.items():
                cm=confusion_matrix(gt,pred);m=metrics_from_confusion(cm);key=f'{typ}|{level}|{seed}|{mode}';conf[key]=cm.tolist();total[key]=total.get(key,np.zeros((4,4),np.int64))+cm
                row={'scene_id':sid,'phase':a.phase,'perturbation':typ,'level':level,'seed':seed,'mode':mode,'miou':m['miou_percent'],'oa':m['overall_accuracy_percent'],'runtime_condition_seconds':None,'valid_points':m['valid_point_count']}
                for cls,val in m['per_class_iou_percent'].items():row[cls+'_iou']=val
                rows.append(row)
            elapsed=time.perf_counter()-t
            for row in rows[-len(MODES):]:row['runtime_condition_seconds']=elapsed
        dest.write_text(json.dumps({'rows':rows,'confusions':conf},indent=2),encoding='utf-8');all_rows.extend(rows)
        print(i,len(ids),sid,'conditions',len(conditions),'sec',round(sum(r['runtime_condition_seconds'] for r in rows[::len(MODES)]),1),flush=True)
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables'/f'p1_stress_{a.phase}_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    summary={key:metrics_from_confusion(cm) for key,cm in total.items()}
    (out/'metrics'/f'p1_stress_{a.phase}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    paired=[];condition_keys=sorted(set((r['perturbation'],r['level'],r['seed']) for r in all_rows))
    for typ,level,seed in condition_keys:
        rr=[r for r in all_rows if (r['perturbation'],r['level'],r['seed'])==(typ,level,seed)]
        a1={r['scene_id']:r for r in rr if r['mode']=='B_Mean_full'};b1={r['scene_id']:r for r in rr if r['mode']=='B_Robust_full'}
        delta=[a1[s]['miou']-b1[s]['miou'] for s in ids]
        paired.append({'perturbation':typ,'level':level,'seed':seed,'mean_minus_robust_scene_mean_pp':float(np.mean(delta)),'ci95_low':bootstrap(delta)[0],'ci95_high':bootstrap(delta)[1],'mean_wins':int(np.sum(np.asarray(delta)>0)),'robust_wins':int(np.sum(np.asarray(delta)<0)),'aggregate_mean_miou':summary[f'{typ}|{level}|{seed}|B_Mean_full']['miou_percent'],'aggregate_robust_miou':summary[f'{typ}|{level}|{seed}|B_Robust_full']['miou_percent']})
    with (out/'tables'/f'p1_stress_{a.phase}_paired.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    print('P1 DONE',a.phase,len(all_rows),flush=True)
if __name__=='__main__':main()
