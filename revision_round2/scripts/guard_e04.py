"""Executable guard proving autonomous inference does not touch official files or GT."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scene',default='scene0000_00');a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root));sys.path.insert(0,str(out/'scripts'))
    import utils.scannet_io as io
    import utils.pseudo_label_v2 as geo
    from p0_infer import predict
    selected=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate'];original=io.read_ply_vertices
    def guarded_read(path):
        if '.labels.ply' in str(path):raise AssertionError('GT label PLY accessed during inference')
        return original(path)
    def forbidden(*args,**kwargs):raise AssertionError('Official axis/segments accessed during autonomous inference')
    io.read_ply_vertices=guarded_read;io.read_axis_alignment=forbidden;geo.load_seg_indices=forbidden
    target=out/'logs/e04_guard_output';target.mkdir(parents=True,exist_ok=True)
    try:meta=predict(root,target,a.scene,next(c for c in json.loads((out/'configs/p0_candidate_lock.json').read_text())['candidates'] if c['id']==selected),'autonomous')
    finally:io.read_ply_vertices=original
    result={'status':'PASS','scene_id':a.scene,'candidate':selected,'forbidden_reads':'GT PLY, axisAlignment metadata, official segments','prediction_point_count':meta['point_count']}
    (out/'logs/e04_guard_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__':main()
