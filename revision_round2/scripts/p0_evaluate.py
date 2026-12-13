"""Evaluate saved P0 predictions after inference; GT is opened only here."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np

def bootstrap_delta(a,b):
    x=np.asarray(a)-np.asarray(b);rng=np.random.default_rng(20261203);samples=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    return {'mean_pp':float(x.mean()),'ci95_pp':[float(np.quantile(samples,.025)),float(np.quantile(samples,.975))],'positive_scenes':int(np.sum(x>0)),'negative_scenes':int(np.sum(x<0))}
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['dev','holdout'],required=True);p.add_argument('--alignment',choices=['official','autonomous'],default='official');p.add_argument('--candidate',default='all');a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import read_ply_vertices
    from utils.label_mapping import map_nyu40_to_four
    from route_a.common import confusion_matrix,metrics_from_confusion
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    lock=json.loads((out/'configs/p0_candidate_lock.json').read_text());candidates=[c['id'] for c in lock['candidates']]
    if a.candidate!='all':candidates=[a.candidate]
    if a.phase=='holdout' and (len(candidates)!=1 or not (out/'configs/p0_dev_selection.json').exists()):raise ValueError('Holdout requires prior dev selection and one candidate')
    if a.phase=='holdout' and candidates[0]!=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate']:raise ValueError('Holdout candidate differs from dev lock')
    split='scannetv2_development15.txt' if a.phase=='dev' else 'scannetv2_final_holdout30.txt';ids=[x.strip() for x in (root/'data/scannet/splits'/split).read_text().splitlines() if x.strip()]
    rows=[];conf={c:np.zeros((4,4),np.int64) for c in candidates};complete={c:0 for c in candidates};per_scene={c:[] for c in candidates}
    for sid in ids:
        d=root/'data/scannet/scans'/sid;lab=read_ply_vertices(d/f'{sid}_vh_clean_2.labels.ply');gt=map_nyu40_to_four(lab['label']);valid=(gt>=0)&(gt<4)
        for candidate in candidates:
            pred_path=out/'predictions/p0'/a.alignment/candidate/f'{sid}.npz'
            if not pred_path.exists():raise FileNotFoundError(pred_path)
            with np.load(pred_path) as z:pred=z['labels'];seg=z['segment_ids']
            if len(pred)!=len(gt) or len(seg)!=len(gt) or np.any(seg<0):raise AssertionError(sid+' index/count/unassigned mismatch')
            cm=confusion_matrix(gt,pred);m=metrics_from_confusion(cm);conf[candidate]+=cm;complete[candidate]+=1;per_scene[candidate].append(m['miou_percent'])
            _,inv=np.unique(seg,return_inverse=True);counts=np.bincount(inv);valid_count=np.bincount(inv[valid],minlength=len(counts));by=np.bincount(inv[valid]*4+gt[valid],minlength=4*len(counts)).reshape(-1,4)
            purity=np.divide(by.max(axis=1),valid_count,out=np.zeros(len(counts)),where=valid_count>0)
            zraw=lab['z'];lo=np.full(len(counts),np.inf);hi=np.full(len(counts),-np.inf);np.minimum.at(lo,inv,zraw);np.maximum.at(hi,inv,zraw);span=hi-lo
            meta=json.loads(pred_path.with_suffix('.json').read_text())
            row={'phase':a.phase,'scene_id':sid,'candidate':candidate,'alignment':a.alignment,'point_count':len(gt),'valid_points':int(valid.sum()),'region_count':len(counts),'region_points_mean':float(counts.mean()),'region_points_median':float(np.median(counts)),'region_z_span_median_m':float(np.median(span)),'region_z_span_p95_m':float(np.quantile(span,.95)),'unweighted_purity':float(purity[valid_count>0].mean()),'weighted_oracle_oa':float(by.max(axis=1).sum()/valid.sum()),'unassigned_ratio':float(np.mean(seg<0)),'segment_seconds':meta['segment_seconds'],'total_seconds':meta['total_seconds'],'miou':m['miou_percent'],'oa':m['overall_accuracy_percent']}
            for k,v in m['per_class_iou_percent'].items():row[k+'_iou']=v
            dest=out/'metrics/p0'/a.phase/a.alignment/candidate/f'{sid}.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps({'row':row,'confusion':cm.tolist()},indent=2),encoding='utf-8')
            rows.append(row)
    summary={c:{**metrics_from_confusion(conf[c]),'completed_scenes':complete[c],'median_total_seconds':float(np.median([r['total_seconds'] for r in rows if r['candidate']==c])) if complete[c] else None,'median_regions':float(np.median([r['region_count'] for r in rows if r['candidate']==c])) if complete[c] else None,'median_unweighted_purity':float(np.median([r['unweighted_purity'] for r in rows if r['candidate']==c])) if complete[c] else None,'median_weighted_oracle_oa':float(np.median([r['weighted_oracle_oa'] for r in rows if r['candidate']==c])) if complete[c] else None} for c in candidates}
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables'/f'p0_{a.phase}_{a.alignment}_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'metrics'/f'p0_{a.phase}_{a.alignment}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if a.phase=='dev' and a.alignment=='official' and a.candidate=='all':
        base=summary['RG_hist_coarse'];eligible=[];rank=[]
        for c in candidates:
            v=summary[c];complete_ok=complete[c]==len(ids)
            structure=all(v['per_class_iou_percent'][k]>=base['per_class_iou_percent'][k]-5 for k in ['floor','wall','ceiling'])
            cost=v['median_total_seconds']<=2*base['median_total_seconds'] if v['median_total_seconds'] is not None else False
            item={'candidate':c,'dev_miou':v['miou_percent'],'complete':complete_ok,'structure_ok':structure,'cost_ok':cost,'eligible':bool(complete_ok and structure and cost)};rank.append(item)
            if item['eligible']:eligible.append(item)
        pool=eligible or [x for x in rank if x['complete']]
        if not pool:raise RuntimeError('No complete candidate')
        selected=max(pool,key=lambda x:x['dev_miou'])['candidate'];paired={c:bootstrap_delta(per_scene[c],per_scene['RG_hist_coarse']) for c in candidates if complete[c]==len(ids)}
        selection={'selected_candidate':selected,'selection_status':'eligible' if eligible else 'diagnostic_fallback','rule':lock['selection_rule'],'ranking':rank,'paired_vs_coarse':paired,'holdout_not_used':True}
        (out/'metrics/p0_dev_selection_recomputed.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
        print('SELECTED',selected,selection['selection_status'],flush=True)
    print('SUMMARY',json.dumps({k:round(v['miou_percent'],2) for k,v in summary.items()}),flush=True)
if __name__=='__main__':main()
