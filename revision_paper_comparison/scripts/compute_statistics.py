"""Rebuild paper comparison metrics from the frozen 30-scene caches/predictions.

No model parameters or test split are selected here. Only a missing RANSAC
prediction is recomputed with the historical frozen implementation.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, sys, time
from pathlib import Path
import numpy as np

METHODS=('FRG','RANSAC-context','GeoSPL')
CLASSES=('Floor','Wall','Ceiling','Object')
SHOW={'FRG':'FRG','RANSAC-context':'RANSAC-context','GeoSPL':'GeoSPL'}
REPS=('scene0300_00','scene0651_00','scene0678_00')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def write_csv(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(rows[0])
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def details(cm):
    cm=np.asarray(cm,np.int64)
    support=cm.sum(1);predicted=cm.sum(0);tp=np.diag(cm)
    fp=predicted-tp;fn=support-tp;union=tp+fp+fn
    iou=np.divide(tp,union,out=np.full(4,np.nan,dtype=float),where=union>0)*100
    acc=np.divide(tp,support,out=np.full(4,np.nan,dtype=float),where=support>0)*100
    return {'miou':float(np.nanmean(iou)),'oa':float(tp.sum()/cm.sum()*100),
            'macc':float(np.nanmean(acc)),'iou':iou,'accuracy':acc,
            'support':support,'predicted':predicted,'tp':tp,'fp':fp,'fn':fn}

def exact_sign(wins,losses):
    n=wins+losses
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)

def scene_type(path):
    if not path.exists():return ''
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('sceneType = '):return line.split('=',1)[1].strip()
    return ''

def spatial_errors(xyz,gt,pred,sid,method):
    rows=[]
    valid=(gt>=0)&(gt<4)
    off=[(int(np.sum(valid&(gt==g)&(pred==p))),g,p) for g in range(4) for p in range(4) if g!=p]
    for rank,(count,g,p) in enumerate(sorted(off,reverse=True)[:3],1):
        if count==0:continue
        points=xyz[valid&(gt==g)&(pred==p)]
        # Highest-count 0.5 m XYZ cell is a reproducible localized error zone.
        cells=np.floor(points/.5).astype(np.int32)
        cell_ids,cell_counts=np.unique(cells,axis=0,return_counts=True)
        best=int(np.argmax(cell_counts));cell=cell_ids[best]
        rows.append({'scene_id':sid,'method':method,'rank':rank,'true_class':CLASSES[g],
                     'predicted_class':CLASSES[p],'error_points':count,
                     'fraction_of_valid_points':count/int(valid.sum()),
                     'error_xyz_centroid_m':json.dumps(points.mean(0).tolist()),
                     'error_xyz_p10_m':json.dumps(np.quantile(points,.10,axis=0).tolist()),
                     'error_xyz_p90_m':json.dumps(np.quantile(points,.90,axis=0).tolist()),
                     'densest_half_meter_cell_xyz_index':json.dumps(cell.tolist()),
                     'points_in_densest_cell':int(cell_counts[best])})
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();(out/'data').mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root))
    from route_a.common import confusion_matrix,metrics_from_confusion,deterministic_scene_seed
    split=root/'data/scannet/splits/scannetv2_final_holdout30.txt'
    ids=[s.strip() for s in split.read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(ids)!=30 or len(set(ids))!=30:raise RuntimeError('Frozen holdout list not 30 unique scenes')
    source={'split':{'path':str(split),'sha256':sha(split)},'scene_inputs':{},'rerun_scenes':[]}
    cm_array=np.zeros((3,30,4,4),np.int64)
    scene_rows=[];class_rows=[];rep_rows=[];error_rows=[]
    pred_param=root/'configs/route_a_evidence_v1.json'
    source['ransac_config']={'path':str(pred_param),'sha256':sha(pred_param)}
    for si,sid in enumerate(ids):
        cache=root/'data/scannet/cache_holdout30'/f'{sid}.npz'
        pred_file=root/'revision_cpu/predictions'/f'{sid}.npz'
        with np.load(cache,allow_pickle=False) as z:
            required={'xyz','rgb','gt_labels','b0_labels','b2_labels'}
            if not required.issubset(z.files):raise RuntimeError(f'{sid}: missing cache fields {required-set(z.files)}')
            xyz=z['xyz'];rgb=z['rgb'];gt=z['gt_labels'];b0=z['b0_labels'];b2=z['b2_labels']
        if pred_file.exists():
            with np.load(pred_file,allow_pickle=False) as z:ransac=z['ransac']
            pred_source=pred_file
        else:
            from route_a.methods import generate_ransac_context_labels,ransac_parameters_from_mapping
            cfg=json.loads(pred_param.read_text(encoding='utf-8'))
            pars=ransac_parameters_from_mapping(cfg['ransac_context_parameters'])
            ransac,_=generate_ransac_context_labels(xyz,pars,seed=deterministic_scene_seed(pars.random_seed,sid))
            pred_source=out/'data/recomputed_ransac'/f'{sid}.npz'
            pred_source.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(pred_source,ransac=np.asarray(ransac,dtype=np.uint8))
            source['rerun_scenes'].append({'scene_id':sid,'reason':'archived RANSAC prediction missing','new_file':str(pred_source)})
        n=len(gt)
        if not all(len(x)==n for x in (xyz,rgb,b0,b2,ransac)):raise RuntimeError(f'{sid}: point lengths differ')
        valid=(gt>=0)&(gt<4)
        row={'scene_id':sid,'scene_type':scene_type(root/'data/scannet/scans'/sid/f'{sid}.txt'),
             'valid_points':int(valid.sum()),'all_points':n}
        source['scene_inputs'][sid]={'cache':str(cache),'cache_sha256':sha(cache),
            'ransac_prediction':str(pred_source),'ransac_sha256':sha(pred_source)}
        for mi,(method,pred) in enumerate(zip(METHODS,(b0,ransac,b2))):
            pred=np.asarray(pred)
            if not np.all((pred[valid]>=0)&(pred[valid]<4)):
                raise RuntimeError(f'{sid}: {method} has invalid prediction on valid GT')
            cm=confusion_matrix(gt,pred)
            if int(cm.sum())!=int(valid.sum()):raise RuntimeError(f'{sid}: effective mask changed')
            cm_array[mi,si]=cm
            m=details(cm);key={'FRG':'frg','RANSAC-context':'ransac','GeoSPL':'geospl'}[method]
            row.update({key+'_miou':m['miou'],key+'_oa':m['oa'],key+'_macc':m['macc'],
                        key+'_confusion_json':json.dumps(cm.tolist(),separators=(',',':'))})
            for ci,cls in enumerate(CLASSES):
                row[key+'_'+cls.lower()+'_iou']=float(m['iou'][ci])
            if sid in REPS:
                rep_rows.append({'scene_id':sid,'method':method,'valid_points':int(valid.sum()),
                    'miou':m['miou'],'oa':m['oa'],'macc':m['macc'],
                    **{cls.lower()+'_iou':m['iou'][i] for i,cls in enumerate(CLASSES)},
                    'confusion_json':json.dumps(cm.tolist(),separators=(',',':'))})
                if method=='RANSAC-context':error_rows.extend(spatial_errors(xyz,gt,pred,sid,method))
        row['gain_vs_frg']=row['geospl_miou']-row['frg_miou']
        row['gain_vs_ransac']=row['geospl_miou']-row['ransac_miou']
        scene_rows.append(row)
        if sid in REPS:
            seed=(91024+int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4],'little'))%(2**32)
            sample_index=np.sort(np.random.default_rng(seed).choice(n,min(60000,n),replace=False)).astype(np.int32)
            np.savez_compressed(out/'data'/f'{sid}_figure8.npz',xyz=xyz.astype(np.float32),
                rgb=rgb.astype(np.float32),gt_labels=gt.astype(np.int16),
                frg_labels=b0.astype(np.int16),ransac_labels=ransac.astype(np.int16),
                geospl_labels=b2.astype(np.int16),valid_mask=valid,
                sample_index=sample_index,sample_seed=np.asarray(seed,dtype=np.uint32))
        print(f'{si+1:02d}/30 {sid}: {row["frg_miou"]:.2f}/{row["ransac_miou"]:.2f}/{row["geospl_miou"]:.2f}',flush=True)
    write_csv(out/'data/holdout30_per_scene_metrics.csv',scene_rows)
    np.savez_compressed(out/'data/per_scene_confusion_matrices.npz',
        scene_ids=np.asarray(ids),method_names=np.asarray(METHODS),class_names=np.asarray(CLASSES),
        confusion_matrices=cm_array,valid_points=np.asarray([r['valid_points'] for r in scene_rows]))
    if sum(r['valid_points'] for r in scene_rows)!=3873798:raise RuntimeError('Holdout valid-point total differs from archive')
    full=[];display=[];pooled={'class_order':CLASSES,'rows':'ground_truth','columns':'prediction',
                              'valid_point_rule':'gt_labels in [0,3]; archived predictions are all in [0,3] on valid GT',
                              'matrices':{}}
    for mi,method in enumerate(METHODS):
        cm=cm_array[mi].sum(0);m=details(cm);historical=metrics_from_confusion(cm)
        if abs(m['miou']-historical['miou_percent'])>1e-9:raise RuntimeError('Metric implementation mismatch')
        pooled['matrices'][method]=cm.tolist()
        row={'method':method,'valid_points':int(cm.sum()),'miou':m['miou'],'oa':m['oa'],'macc':m['macc']}
        for ci,cls in enumerate(CLASSES):
            row[cls.lower()+'_iou']=float(m['iou'][ci])
            class_rows.append({'method':method,'class_name':cls,'class_index':ci,
                'true_points':int(m['support'][ci]),'predicted_points':int(m['predicted'][ci]),
                'tp':int(m['tp'][ci]),'fp':int(m['fp'][ci]),'fn':int(m['fn'][ci]),
                'iou':float(m['iou'][ci]),'class_accuracy':float(m['accuracy'][ci])})
        full.append(row)
        display.append({k:(f'{v:.2f}' if isinstance(v,(float,np.floating)) else v) for k,v in row.items()})
    write_csv(out/'data/table6_metrics_full_precision.csv',full)
    write_csv(out/'data/table6_metrics.csv',display)
    write_csv(out/'data/class_metrics.csv',class_rows)
    (out/'data/pooled_confusion_matrices.json').write_text(json.dumps(pooled,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(out/'data/representative_scene_metrics.csv',rep_rows)
    write_csv(out/'data/representative_error_regions.csv',error_rows)
    rng=np.random.default_rng(91024)
    paired=[]
    for name,col,pooled_other in [('GeoSPL_vs_FRG','gain_vs_frg','FRG'),
                                  ('GeoSPL_vs_RANSAC-context','gain_vs_ransac','RANSAC-context')]:
        d=np.asarray([r[col] for r in scene_rows],dtype=float)
        # Exactly the historical 10,000 x 30 percentile bootstrap, in the same
        # comparison order and with the same RNG object.
        boot=np.mean(d[rng.integers(0,len(d),(10000,len(d)))],axis=1)
        ci=np.quantile(boot,[.025,.975]);wins=int((d>0).sum());losses=int((d<0).sum())
        paired.append({'comparison':name,'pooled_miou_gain_pp':next(x['miou'] for x in full if x['method']=='GeoSPL')-next(x['miou'] for x in full if x['method']==pooled_other),
            'scene_mean_gain_pp':float(d.mean()),'scene_median_gain_pp':float(np.median(d)),
            'scene_sample_std_pp':float(d.std(ddof=1)),'min_gain_pp':float(d.min()),'max_gain_pp':float(d.max()),
            'improved_scenes':wins,'declined_scenes':losses,'tied_scenes':int((d==0).sum()),
            'bootstrap_ci_low_pp':float(ci[0]),'bootstrap_ci_high_pp':float(ci[1]),
            'sign_test_two_sided_p':exact_sign(wins,losses),
            'bootstrap_iterations':10000,'bootstrap_seed':91024,'tie_tolerance_pp':0.0,
            'scene_count':len(d)})
    write_csv(out/'data/paired_statistics.csv',paired)
    (out/'data/paired_statistics.json').write_text(json.dumps({
        'method':'paired scene resampling of unweighted scene mIoU differences; 10,000 bootstrap replicates; percentile 2.5/97.5',
        'rng':'numpy.random.default_rng(91024), shared sequentially in FRG then RANSAC comparison order',
        'scene_sd':'sample standard deviation ddof=1','ties':'exact full-precision zero difference; excluded from two-sided exact binomial sign test',
        'statistics':paired},ensure_ascii=False,indent=2),encoding='utf-8')
    source['source_code']={x:{'path':str(root/x),'sha256':sha(root/x)} for x in
        ('route_a/common.py','revision_cpu/scripts/exp01_ransac_holdout.py','configs/route_a_evidence_v1.json')}
    source['environment']={'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()}
    (out/'data/input_manifest.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8')
    print('POOLED',[(r['method'],r['miou'],r['oa'],r['macc']) for r in full]);print('PAIRED',paired)

if __name__=='__main__':main()
