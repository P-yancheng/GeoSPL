from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
def ci(x):
    x=np.asarray(x);rng=np.random.default_rng(20261203);b=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1);return float(np.quantile(b,.025)),float(np.quantile(b,.975))
def summarize(rows,name):
    x=np.array([r[name] for r in rows]);low,high=ci(x) if len(x)>=10 else (None,None)
    return {'n':len(rows),'mean_delta_pp':float(x.mean()),'wins':int((x>0).sum()),'losses':int((x<0).sum()),'ties':int((x==0).sum()),'ci95_low':low,'ci95_high':high,'small_group_descriptive_only':len(x)<10}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
    source=root/'experiments/route_a_evidence_v1/per_scene_metrics.csv';raw=list(csv.DictReader(source.open(encoding='utf-8-sig')));rows=[]
    for r in raw:
        sid=r['scene_id'];meta=root/'data/scannet_train/scans'/sid/f'{sid}.txt';typ=next((line.split('=',1)[1].strip() for line in meta.read_text(errors='ignore').splitlines() if line.startswith('sceneType')),'Unknown')
        with np.load(root/'data/scannet_train/cache_trainval1201'/f'{sid}.npz') as z:gt=z['gt_labels']
        valid=gt[(gt>=0)&(gt<4)];share=np.bincount(valid,minlength=4)/len(valid)
        row={'scene_id':sid,'room_type':typ,'modal_delta_pp':float(r['GeoSPL_full_miou_percent'])-float(r['GeoSPL_no_modal_anchors_miou_percent']),'span_delta_pp':float(r['GeoSPL_full_miou_percent'])-float(r['GeoSPL_no_vertical_span_miou_percent'])}
        for i,cls in enumerate(['floor','wall','ceiling','object']):row[cls+'_share']=float(share[i])
        rows.append(row)
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/historical_122_strata_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups={}
    for typ in sorted({r['room_type'] for r in rows}):groups['room:'+typ]=[r for r in rows if r['room_type']==typ]
    for cls in ['floor','wall','ceiling','object']:
        for label,lo,hi in [('low',0,.2),('medium',.2,.5),('high',.5,2)]:groups[f'{cls}:{label}']=[r for r in rows if lo<=r[cls+'_share']<hi]
    output=[]
    for group,rr in groups.items():
        if not rr:continue
        for field in ['modal_delta_pp','span_delta_pp']:
            output.append({'group':group,'contrast':field,**summarize(rr,field)})
    with (out/'tables/historical_122_strata_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    print('HISTORICAL',len(rows),'scenes',len(output),'strata rows')
if __name__=='__main__':main()
