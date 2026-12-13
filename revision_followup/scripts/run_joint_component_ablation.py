"""Only missing 2x2 modal-anchor/vertical-span combination on internal122.

Frozen route_a and GeoSPL code is imported read-only. Each completed scene has
an independent JSON and compact label NPZ, so a failed run can resume.
"""
from __future__ import annotations
import argparse,csv,json,math,sys,time
from pathlib import Path
import numpy as np

NAMES={'B0_both_off':'joint','B1_modal_only':'GeoSPL_no_vertical_span',
       'B2_span_only':'GeoSPL_no_modal_anchors','B3_both_on':'GeoSPL_full'}

def dump_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def evaluate_one(root,out,sid,p):
    from utils.scannet_io import load_scannet_scene
    from utils.pseudo_label_v2 import load_seg_indices
    from utils.label_mapping import map_nyu40_to_four
    from route_a.common import confusion_matrix,metrics_from_confusion
    from route_a.methods import prepare_geospl_features,generate_geospl_ablation_labels,_ordered_labels
    archive=json.loads((root/'experiments/route_a_evidence_v1/scene_results'/f'{sid}.json').read_text(encoding='utf-8'))
    scene_dir=root/'data/scannet_train/scans'/sid
    t=time.perf_counter();scene=load_scannet_scene(scene_dir,sid)
    seg=load_seg_indices(scene_dir,sid);gt=map_nyu40_to_four(scene.raw_labels)
    if len(seg)!=len(gt):raise ValueError(f'{sid}: segment/label length mismatch')
    f=prepare_geospl_features(scene.xyz,seg,scene.axis_alignment,p)
    # Historical single-off combinations are checked against their archived
    # confusion matrices, but only the missing both-off predictions are saved.
    for method in ('GeoSPL_full','GeoSPL_no_modal_anchors','GeoSPL_no_vertical_span'):
        pred=generate_geospl_ablation_labels(f,p,method)
        cm=confusion_matrix(gt,pred)
        old=np.asarray(archive['method_results'][method]['confusion_matrix'])
        if not np.array_equal(cm,old):raise RuntimeError(f'{sid}: frozen {method} mismatch')
    segment_labels=_ordered_labels(f.segment_z,f.segment_normal_z,f.segment_boundary,
        f.segment_z_span,f.floor_fallback,f.ceiling_fallback,p,
        use_normal=True,use_boundary=True,use_span=False)
    pred=segment_labels[f.inverse].astype(np.uint8)
    cm=confusion_matrix(gt,pred);m=metrics_from_confusion(cm)
    valid=(gt>=0)&(gt<4)
    z=f.z;n=f.abs_normal_z
    record={'scene_id':sid,'status':'COMPLETE','method':'B0_both_off',
      'source_archive_scene_result':str(root/'experiments/route_a_evidence_v1/scene_results'/f'{sid}.json'),
      'point_count':len(gt),'valid_points':int(valid.sum()),'confusion_matrix':cm.tolist(),
      'metrics':m,'seconds':time.perf_counter()-t,
      'floor_candidate_count':int(np.sum((n>=p.floor_normal_min)&(z<=np.quantile(z,.25)))),
      'ceiling_candidate_count':int(np.sum((n>=p.ceiling_normal_min)&(z>=np.quantile(z,.90)))),
      'floor_modal_anchor_m':f.floor_level,'ceiling_modal_anchor_m':f.ceiling_level,
      'floor_fallback_m':f.floor_fallback,'ceiling_fallback_m':f.ceiling_fallback,
      'segment_vertical_span_median_m':float(np.median(f.segment_z_span)),
      'segment_vertical_span_p95_m':float(np.quantile(f.segment_z_span,.95)),
      'class_true_points':[int(np.sum(gt==i)) for i in range(4)]}
    dest=out/'06_component_ablation/scene_metrics'/f'{sid}.json'
    pred_dest=out/'06_component_ablation/predictions'/f'{sid}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True);pred_dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(pred_dest,labels=pred)
    dest.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return record

def summarize(root,out,ids):
    from route_a.common import metrics_from_confusion
    records=[];totals={k:np.zeros((4,4),np.int64) for k in NAMES}
    scenes=[]
    for sid in ids:
        f=out/'06_component_ablation/scene_metrics'/f'{sid}.json'
        if not f.exists():continue
        x=json.loads(f.read_text(encoding='utf-8'));records.append(x)
        old=json.loads((root/'experiments/route_a_evidence_v1/scene_results'/f'{sid}.json').read_text(encoding='utf-8'))
        row={'scene_id':sid,'valid_points':x['valid_points']}
        for b,key in NAMES.items():
            cm=np.asarray(x['confusion_matrix'] if key=='joint' else old['method_results'][key]['confusion_matrix'],np.int64)
            totals[b]+=cm
            mm=metrics_from_confusion(cm)
            row[b+'_miou']=mm['miou_percent'];row[b+'_oa']=mm['overall_accuracy_percent']
            row[b+'_macc']=mm['mean_class_accuracy_percent']
            for c,v in mm['per_class_iou_percent'].items():row[b+'_'+c+'_iou']=v
        row['modal_effect_without_span_pp']=row['B1_modal_only_miou']-row['B0_both_off_miou']
        row['modal_effect_with_span_pp']=row['B3_both_on_miou']-row['B2_span_only_miou']
        row['span_effect_without_modal_pp']=row['B2_span_only_miou']-row['B0_both_off_miou']
        row['span_effect_with_modal_pp']=row['B3_both_on_miou']-row['B1_modal_only_miou']
        row['interaction_pp']=row['B3_both_on_miou']-row['B2_span_only_miou']-row['B1_modal_only_miou']+row['B0_both_off_miou']
        row.update({k:x[k] for k in ('floor_candidate_count','ceiling_candidate_count','floor_modal_anchor_m','ceiling_modal_anchor_m','floor_fallback_m','ceiling_fallback_m','segment_vertical_span_median_m','segment_vertical_span_p95_m')})
        for c,n in zip(('floor','wall','ceiling','object'),x['class_true_points']):row[c+'_true_points']=n;row[c+'_share']=n/x['valid_points']
        scenes.append(row)
    if not scenes:return
    dump_csv(out/'06_component_ablation/component_2x2_per_scene.csv',scenes)
    agg=[]
    for b,cm in totals.items():
        m=metrics_from_confusion(cm)
        agg.append({'combination':b,'scenes':len(scenes),'valid_points':int(cm.sum()),
            'miou':m['miou_percent'],'oa':m['overall_accuracy_percent'],
            'macc':m['mean_class_accuracy_percent'],
            **{c+'_iou':m['per_class_iou_percent'][c] for c in ('floor','wall','ceiling','object')},
            'confusion_matrix_json':json.dumps(cm.tolist(),separators=(',',':'))})
    dump_csv(out/'06_component_ablation/component_2x2_pooled.csv',agg)
    rng=np.random.default_rng(91024);pair=[]
    for key in ('modal_effect_without_span_pp','modal_effect_with_span_pp','span_effect_without_modal_pp','span_effect_with_modal_pp','interaction_pp'):
        d=np.asarray([r[key] for r in scenes]);w=int(np.sum(d>0));loss=int(np.sum(d<0));n=w+loss
        boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,loss)+1))/2**n) if n else 1.
        pair.append({'contrast':key,'scenes':len(d),'mean_pp':float(d.mean()),'median_pp':float(np.median(d)),
            'sample_sd_pp':float(d.std(ddof=1)),'min_pp':float(d.min()),'max_pp':float(d.max()),
            'wins':w,'losses':loss,'ties':len(d)-n,'ci95_low_pp':float(np.quantile(boot,.025)),
            'ci95_high_pp':float(np.quantile(boot,.975)),'sign_test_p':p,'seed':91024,'bootstrap_iterations':10000})
    dump_csv(out/'06_component_ablation/component_2x2_paired.csv',pair)
    print('COMPONENT 2x2',len(scenes),'of',len(ids),'scenes',[(x['combination'],round(x['miou'],3)) for x in agg],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--max-scenes',type=int,default=0);a=ap.parse_args()
    root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from route_a.methods import load_frozen_geospl_parameters
    p=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    ids=[s.strip() for s in (root/'data/scannet/splits/scannetv2_train_internal_val122.txt').read_text().splitlines() if s.strip()]
    if len(ids)!=122:raise RuntimeError('Internal list differs from frozen 122')
    todo=ids[:a.max_scenes] if a.max_scenes else ids
    for i,sid in enumerate(todo,1):
        f=out/'06_component_ablation/scene_metrics'/f'{sid}.json'
        if f.exists():print(i,sid,'SKIP',flush=True);continue
        try:
            r=evaluate_one(root,out,sid,p)
            print(i,len(todo),sid,round(r['metrics']['miou_percent'],2),'sec',round(r['seconds'],2),flush=True)
        except Exception as exc:
            log=out/'logs/component_failures.jsonl';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf-8') as z:z.write(json.dumps({'scene_id':sid,'error':repr(exc)})+'\n')
            print(i,sid,'FAILED',repr(exc),flush=True)
    summarize(root,out,ids)

if __name__=='__main__':main()
