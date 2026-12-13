"""Verify paper comparison files against the frozen inputs and archived summary."""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--figures', action='store_true', help='Also check separately prepared figure exports.')
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve()
    manifest=json.loads((out/'data/input_manifest.json').read_text(encoding='utf-8'))
    assert manifest['rerun_scenes']==[], 'Inference reruns unexpectedly present'
    assert sha256(manifest['split']['path'])==manifest['split']['sha256']
    for s in manifest['scene_inputs'].values():
        assert sha256(s['cache'])==s['cache_sha256']
        assert sha256(s['ransac_prediction'])==s['ransac_sha256']
    scene=records(out/'data/holdout30_per_scene_metrics.csv')
    full=records(out/'data/table6_metrics_full_precision.csv')
    pooled=json.loads((out/'data/pooled_confusion_matrices.json').read_text(encoding='utf-8'))
    with np.load(out/'data/per_scene_confusion_matrices.npz',allow_pickle=False) as z:
        ids=z['scene_ids'].tolist();methods=z['method_names'].tolist()
        cm=z['confusion_matrices'];valid=z['valid_points']
    assert len(ids)==len(scene)==30 and len(set(ids))==30
    assert int(valid.sum())==3873798
    assert methods==['FRG','RANSAC-context','GeoSPL']
    assert pooled['class_order']==['Floor','Wall','Ceiling','Object']
    assert pooled['rows']=='ground_truth' and pooled['columns']=='prediction'
    assert cm.shape==(3,30,4,4)
    assert np.array_equal(cm.sum((2,3)),np.broadcast_to(valid,(3,30)))
    hist=json.loads((root/'revision_cpu/metrics/exp01_summary.json').read_text(encoding='utf-8'))
    hist_keys={'FRG':'FRG','RANSAC-context':'RANSAC_Context','GeoSPL':'GeoSPL'}
    for mi,(method,row) in enumerate(zip(methods,full)):
        assert row['method']==method
        pooled_cm=cm[mi].sum(0)
        assert np.array_equal(pooled_cm,pooled['matrices'][method])
        tp=np.diag(pooled_cm);support=pooled_cm.sum(1);pred=pooled_cm.sum(0)
        iou=tp/(support+pred-tp)*100
        acc=tp/support*100
        expected={'miou':iou.mean(),'oa':tp.sum()/pooled_cm.sum()*100,
                  'macc':acc.mean(),'floor_iou':iou[0],'wall_iou':iou[1],
                  'ceiling_iou':iou[2],'object_iou':iou[3]}
        for key,value in expected.items():assert abs(float(row[key])-value)<1e-10,(method,key)
        archive=hist[hist_keys[method]]
        for key,old in [('miou','miou_percent'),('oa','overall_accuracy_percent'),
                        ('macc','mean_class_accuracy_percent')]:
            assert abs(float(row[key])-archive[old])<1e-10,(method,key,'historical')
    for si,row in enumerate(scene):
        assert row['scene_id']==ids[si]
        for mi,key in enumerate(('frg','ransac','geospl')):
            assert np.array_equal(cm[mi,si],json.loads(row[key+'_confusion_json']))
    # The numerical package does not bundle publication artwork. Verifying
    # generated metrics never depends on the presence of a PDF or slide deck.
    if a.figures:
        for figure in ('figure6.png','figure6.pdf','figure6.svg',
                       'figure7.png','figure7.pdf','figure7.svg','figure8.png','figure8.pdf'):
            assert (out/'figures'/figure).stat().st_size>10000,figure
    for sid in ('scene0300_00','scene0651_00','scene0678_00'):
        with np.load(out/'data'/f'{sid}_figure8.npz',allow_pickle=False) as z:
            n=len(z['xyz']);assert n==len(z['rgb'])==len(z['gt_labels'])
            assert all(len(z[x])==n for x in ('frg_labels','ransac_labels','geospl_labels','valid_mask'))
            ix=z['sample_index'];assert len(ix)==60000 and np.all(np.diff(ix)>0)
        if a.figures:
            for row in ('rgb','frg_labels','ransac_labels','geospl_labels','gt_labels'):
                assert (out/'figures/figure8_panels'/f'{sid}_{row}.png').exists()
    print('PASS: source records, 30 per-scene matrices, pooled metrics and RANSAC comparison summary')

if __name__=='__main__':main()
