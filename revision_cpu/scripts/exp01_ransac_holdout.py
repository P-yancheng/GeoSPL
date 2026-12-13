from __future__ import annotations
import argparse,csv,json,sys,time,hashlib
from pathlib import Path
import numpy as np
import psutil

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root))
    from route_a.methods import generate_ransac_context_labels,ransac_parameters_from_mapping
    from route_a.common import confusion_matrix,metrics_from_confusion,deterministic_scene_seed
    cfg=json.loads((root/'configs/route_a_evidence_v1.json').read_text(encoding='utf-8'))
    params=ransac_parameters_from_mapping(cfg['ransac_context_parameters'])
    ids=[s.strip() for s in (root/'data/scannet/splits/scannetv2_final_holdout30.txt').read_text().splitlines() if s.strip()]
    assert len(ids)==30
    report=[]; totals={k:np.zeros((4,4),dtype=np.int64) for k in ('FRG','RANSAC_Context','GeoSPL')}
    proc=psutil.Process()
    for i,sid in enumerate(ids,1):
        dest=out/'predictions'/f'{sid}.npz';dest.parent.mkdir(exist_ok=True)
        cache=root/'data/scannet/cache_holdout30'/f'{sid}.npz'
        if not cache.is_file():raise FileNotFoundError(cache)
        with np.load(cache,allow_pickle=False) as z:
            xyz=z['xyz'];gt=z['gt_labels'];b0=z['b0_labels'];b2=z['b2_labels']
        if not(len(xyz)==len(gt)==len(b0)==len(b2)):raise ValueError(sid)
        start=time.perf_counter()
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:pred=z['ransac']
            elapsed=None
        else:
            pred,diag=generate_ransac_context_labels(xyz,params,seed=deterministic_scene_seed(params.random_seed,sid))
            elapsed=time.perf_counter()-start
            np.savez_compressed(dest,ransac=pred.astype(np.uint8))
        row={'scene_id':sid,'point_count':len(xyz),'valid_point_count':int(np.isin(gt,range(4)).sum()),'ransac_seconds':elapsed,'rss_mb':round(proc.memory_info().rss/1e6,1)}
        for key,labels in [('FRG',b0),('RANSAC_Context',pred),('GeoSPL',b2)]:
            cm=confusion_matrix(gt,labels);totals[key]+=cm
            m=metrics_from_confusion(cm)
            row[key+'_miou']=m['miou_percent'];row[key+'_oa']=m['overall_accuracy_percent']
            for cls,value in m['per_class_iou_percent'].items():row[key+'_'+cls+'_iou']=value
        report.append(row)
        (out/'metrics'/f'{sid}.json').parent.mkdir(exist_ok=True)
        (out/'metrics'/f'{sid}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        print(f'{i:02d}/30 {sid} RANSAC={row["RANSAC_Context_miou"]:.2f} time={elapsed}',flush=True)
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/exp01_per_scene.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    summary={key:metrics_from_confusion(cm) for key,cm in totals.items()}
    rng=np.random.default_rng(91024)
    for left,right in [('GeoSPL','FRG'),('GeoSPL','RANSAC_Context')]:
        dif=np.array([r[left+'_miou']-r[right+'_miou'] for r in report]); boot=np.mean(dif[rng.integers(0,len(dif),(10000,len(dif)))],axis=1)
        summary[left+'_vs_'+right]={'mean_scene_delta_pp':float(dif.mean()),'ci95_pp':np.quantile(boot,[.025,.975]).tolist(),'wins':int((dif>0).sum()),'losses':int((dif<0).sum())}
    (out/'metrics/exp01_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps({k:v['miou_percent'] for k,v in summary.items() if 'miou_percent' in v}),flush=True)
if __name__=='__main__':main()
