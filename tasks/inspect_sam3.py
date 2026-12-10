"""Read-only semantic recognition at real inspection poses. No motion commands.
Run from repository root with the SAM3 virtual environment and ROS sourced.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

CAM = 'arm_b_wrist_camera_left_camera_frame_optical'
RGB = '/arm_b_wrist_camera/zed_node/rgb/color/rect/image'


def pose_error(a, b):
    return float(np.linalg.norm(a[:3,3]-b[:3,3])), float(np.degrees(Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude()))


def projection(points, T, K, width, height, padding):
    p=(points-T[:3,3])@T[:3,:3]
    if np.any(p[:,2]<=0): raise ValueError('Cluster behind camera')
    uv=p@K.T; uv=uv[:,:2]/uv[:,2:3]
    lo=uv.min(0); hi=uv.max(0)
    if np.any(lo<0) or np.any(hi>=np.array([width,height])):
        raise ValueError('Projected cluster outside image; recenter before recognition')
    pad=np.maximum((hi-lo)*padding,16)
    x0,y0=np.maximum(np.floor(lo-pad),0).astype(int)
    x1,y1=np.minimum(np.ceil(hi+pad)+1,[width,height]).astype(int)
    pix=np.rint(uv-[x0,y0]).astype(int)
    pix=np.clip(pix,[0,0],[x1-x0-1,y1-y0-1])
    # Generous box for rejecting masks belonging mostly to other objects.
    near_lo=np.maximum(np.floor(lo-[x0,y0]-np.maximum((hi-lo)*.12,8)),0).astype(int)
    near_hi=np.minimum(np.ceil(hi-[x0,y0]+np.maximum((hi-lo)*.12,8))+1,[x1-x0,y1-y0]).astype(int)
    return (int(x0),int(y0),int(x1),int(y1)),pix,(int(near_lo[0]),int(near_lo[1]),int(near_hi[0]),int(near_hi[1]))


def association(mask,pix,near_box):
    import cv2
    # A small tolerance for projected point quantization / calibration error.
    dil=cv2.dilate(mask.astype(np.uint8),np.ones((11,11),np.uint8))
    coverage=float(dil[pix[:,1],pix[:,0]].mean())
    x0,y0,x1,y1=near_box
    inside=float(mask[y0:y1,x0:x1].sum()/max(1,mask.sum()))
    return coverage,inside


def decision(scores, threshold, margin):
    ranked=sorted(((name,s) for name,s in scores.items() if s is not None),key=lambda x:x[1],reverse=True)
    if not ranked or ranked[0][1]<threshold: return dict(label=None,status='unknown',best_score=ranked[0][1] if ranked else None,margin=None)
    gap=ranked[0][1]-ranked[1][1] if len(ranked)>1 else None
    if gap is not None and gap<margin: return dict(label=None,status='ambiguous',best_prompt=ranked[0][0],best_score=ranked[0][1],margin=gap)
    return dict(label=ranked[0][0],status='provisional',best_score=ranked[0][1],margin=gap)


def write_summary(out,ids,prompts,results):
    # Incremental, so partial runs survive a shutdown.
    labels={}
    for row in results.values():
        label=row['decision']['label']
        if label: labels.setdefault(label,[]).append(row['object_id'])
    conflicts={k:v for k,v in labels.items() if len(v)>1}
    report=dict(prompts=prompts,planned_order=ids,results=[results[i] for i in ids if i in results],duplicate_label_conflicts=conflicts,complete=len(results)==len(ids))
    tmp=out/'recognition.json.tmp'; tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); tmp.replace(out/'recognition.json')
    tmp=out/'scores.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['object_id',*prompts,'label','status'])
        for i in ids:
            if i not in results: w.writerow([i,*(['']*len(prompts)),'','pending']); continue
            r=results[i]; d=r['decision']; status='duplicate_label_review' if d['label'] in conflicts else d['status']
            w.writerow([i,*[r['scores'][p] for p in prompts],d['label'] or '',status])
    tmp.replace(out/'scores.csv')


class Recognizer:
    def __init__(self,threshold):
        import torch
        from huggingface_hub import hf_hub_download
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        self.torch=torch
        checkpoint=hf_hub_download(repo_id='facebook/sam3',filename='sam3.pt',local_files_only=True)
        self.model=build_sam3_image_model(checkpoint_path=checkpoint,load_from_HF=False,device='cuda',eval_mode=True)
        self.processor=Sam3Processor(self.model,confidence_threshold=threshold)

    def infer(self,rgb,roi,pix,near,prompts,a,folder):
        x0,y0,x1,y1=roi; crop=rgb[y0:y1,x0:x1].copy(); h,w=crop.shape[:2]
        Image.fromarray(rgb).save(folder/'rgb.png'); Image.fromarray(crop).save(folder/'crop.png')
        original=Image.fromarray(rgb); draw=ImageDraw.Draw(original); draw.rectangle((x0,y0,x1-1,y1-1),outline='lime',width=4); original.save(folder/'roi.png')
        scores={}; detail={}; torch=self.torch
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            state=self.processor.set_image(Image.fromarray(crop))
            for j,prompt in enumerate(prompts):
                start=time.perf_counter()
                # Same image embedding; set_text_prompt replaces the text query.
                output=self.processor.set_text_prompt(state=state,prompt=prompt)
                raw=output['scores'].detach().float().cpu().numpy().reshape(-1)
                boxes=output['boxes'].detach().float().cpu().numpy().reshape(-1,4)
                masks=output['masks']; detections=[]; best=None; bestmask=None
                if len(raw)!=len(boxes) or len(raw)!=len(masks): raise ValueError('SAM3 output length mismatch')
                overlay=crop.copy()
                for k,s in enumerate(raw):
                    mask=masks[k].detach().float().cpu().numpy().squeeze()>0.5
                    if mask.shape!=(h,w): raise ValueError(f'Unexpected SAM3 mask shape: {mask.shape}')
                    if not np.isfinite(s) or not np.isfinite(boxes[k]).all(): raise ValueError('Nonfinite SAM3 output')
                    cov,inside=association(mask,pix,near)
                    accept=bool(mask.any() and cov>=a.min_coverage and inside>=a.min_inside)
                    box=boxes[k].tolist(); full_box=[box[0]+x0,box[1]+y0,box[2]+x0,box[3]+y0]
                    detections.append(dict(index=k,score=float(s),box_full_image=full_box,cluster_coverage=cov,mask_inside_cluster_box=inside,associated=accept))
                    Image.fromarray(mask.astype(np.uint8)*255).save(folder/f'prompt_{j:02d}_mask_{k:02d}.png')
                    color=np.array([45,220,70] if accept else [245,80,80]); overlay[mask]=(overlay[mask]*.55+color*.45).astype(np.uint8)
                    if accept and (best is None or s>best): best=float(s); bestmask=mask.copy()
                scores[prompt]=best
                detail[prompt]=dict(index=j,detections=detections,selected_score=best,inference_seconds=time.perf_counter()-start)
                result=Image.fromarray(overlay); d=ImageDraw.Draw(result)
                for item in detections:
                    b=item['box_full_image']; box=[b[0]-x0,b[1]-y0,b[2]-x0,b[3]-y0]; color='lime' if item['associated'] else 'red'
                    d.rectangle(box,outline=color,width=2); d.text((box[0],max(0,box[1]-12)),f"{item['score']:.2f}",fill=color)
                result.save(folder/f'prompt_{j:02d}_overlay.png')
                if bestmask is not None:
                    full=np.zeros(rgb.shape[:2],np.uint8); full[y0:y1,x0:x1]=bestmask.astype(np.uint8)*255
                    Image.fromarray(full).save(folder/f'prompt_{j:02d}_best_full_mask.png')
                print(f'  {prompt}: {"no associated detection" if best is None else f"{best:.3f}"}',flush=True)
        return scores,detail


def load_session(session,clusters):
    report=json.loads((session/'sequence_plan.json').read_text()); f=session/'sequence_plan.npz'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=report['sha256']: raise ValueError('Sequence file hash differs from report')
    with np.load(f,allow_pickle=False) as d:
        ids=list(map(int,d['object_ids'])); poses=d['camera'][d['visit_indices']].copy(); K=d['K'].copy(); size=tuple(map(int,d['image_size']))
    if ids!=report['object_order'] or not ids or len(set(ids))!=len(ids) or poses.shape!=(len(ids),4,4) or not np.isfinite(poses).all(): raise ValueError('Invalid inspection stops')
    if K.shape!=(3,3) or not np.isfinite(K).all() or min(size)<=0: raise ValueError('Invalid planned intrinsics')
    clouds={}
    for i in ids:
        with np.load(clusters/f'object_{i:02d}.npz',allow_pickle=False) as d:
            p=np.asarray(d['xyz'],float)
            if str(d['map_frame'])!='world' or p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all(): raise ValueError(f'Invalid cluster {i}')
            clouds[i]=p
    return report,ids,poses,K,size,clouds


def run(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import Image as ROSImage, CameraInfo
    from cv_bridge import CvBridge
    from tf2_ros import Buffer, TransformListener, TransformException
    report,ids,poses,K,size,clouds=load_session(a.session,a.clusters)
    width,height=size
    if a.out.exists(): raise FileExistsError(f'{a.out} exists; use a fresh --out')
    print('Loading SAM3 once...',flush=True); recognizer=Recognizer(a.inference_threshold)
    a.out.mkdir(parents=True,exist_ok=False)
    results={}; write_summary(a.out,ids,a.names,results)
    (a.out/'source.json').write_text(json.dumps(dict(sequence=str(a.session.resolve()),sequence_sha256=report['sha256'],clusters=str(a.clusters.resolve()),rgb_topic=a.rgb_topic,parameters={k:v for k,v in vars(a).items() if isinstance(v,(str,int,float,list))}),indent=2))
    rclpy.init(); node=Node('inspection_sam3'); buf=Buffer(); listener=TransformListener(buf,node); bridge=CvBridge()
    latest={}; info={}
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(ROSImage,a.rgb_topic,lambda m:latest.update(msg=m),qos)
    node.create_subscription(CameraInfo,a.camera_info_topic or report['camera_info_topic'],lambda m:info.update(msg=m),qos)
    def tf_at(stamp):
        t=buf.lookup_transform('world',CAM,Time.from_msg(stamp)).transform
        T=np.eye(4); T[:3,3]=[t.translation.x,t.translation.y,t.translation.z]; T[:3,:3]=Rotation.from_quat([t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]).as_matrix(); return T
    print(f'READ ONLY. Waiting for real camera at inspection stops {ids}; RViz preview does not trigger inference.',flush=True)
    idx=0; stable_start=None; anchor=None; last_seen=None; last_good=None; last_log=0.; last_stamp=None
    try:
        while rclpy.ok() and idx<len(ids):
            rclpy.spin_once(node,timeout_sec=.05)
            if 'msg' not in latest or 'msg' not in info: continue
            m=latest['msg']; ci=info['msg']; stamp=Time.from_msg(m.header.stamp); sn=stamp.nanoseconds
            if sn==last_stamp: continue
            age=(node.get_clock().now().nanoseconds-sn)*1e-9
            if sn<=0 or not -.05<=age<=a.max_image_age:
                stable_start=anchor=last_good=None; last_stamp=sn; continue
            if m.header.frame_id!=CAM or ci.header.frame_id!=CAM or (m.width,m.height)!=size or (ci.width,ci.height)!=size or not np.allclose(np.asarray(ci.p).reshape(3,4)[:,:3],K,atol=.1,rtol=0):
                raise ValueError('Live image / CameraInfo differs from the planned optical camera or calibration')
            try: T=tf_at(m.header.stamp)
            except TransformException: continue  # wait for timestamped TF, never use latest TF with old RGB
            last_stamp=sn; oid=ids[idx]; pe,re=pose_error(T,poses[idx]); now=time.monotonic()
            if now-last_log>2:
                print(f'Waiting for object {oid}: camera error {pe*1000:.1f} mm / {re:.1f} deg',flush=True); last_log=now
            if pe>a.position_tol or re>a.angle_tol:
                stable_start=anchor=last_good=None; continue
            if stable_start is None or last_good is None or (sn-last_good)*1e-9>.35 or sn<=last_good or pose_error(T,anchor)[0]>.002 or pose_error(T,anchor)[1]>.5:
                stable_start=sn; anchor=T.copy()
            last_good=sn
            if (sn-stable_start)*1e-9<a.settle: continue
            rgb=bridge.imgmsg_to_cv2(m,desired_encoding='rgb8')
            try: roi,pix,near=projection(clouds[oid],T,K,width,height,a.crop_padding)
            except ValueError as e:
                print(f'Object {oid}: {e}',flush=True); stable_start=anchor=last_good=None; continue
            folder=a.out/f'object_{oid:02d}'; folder.mkdir(exist_ok=False)
            print(f'Object {oid}: close view acquired, querying {a.names}',flush=True)
            scores,detail=recognizer.infer(rgb,roi,pix,near,a.names,a,folder)
            row=dict(object_id=oid,image_stamp_ns=sn,camera_world=T.tolist(),pose_error_m=pe,pose_error_deg=re,crop_xyxy=list(roi),scores=scores,prompts=detail,decision=decision(scores,a.accept_score,a.min_margin))
            (folder/'result.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n'); results[oid]=row; write_summary(a.out,ids,a.names,results)
            print(f"Object {oid}: {row['decision']}. Scores saved in {a.out/'scores.csv'}",flush=True)
            idx+=1; stable_start=anchor=last_good=None
        print('Recognition complete' if idx==len(ids) else 'Recognition interrupted',flush=True)
    except KeyboardInterrupt: print('Stopped; completed results retained.',flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True); p.add_argument('--clusters',type=Path,required=True); p.add_argument('--names',nargs='+',required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rgb-topic',default=RGB); p.add_argument('--camera-info-topic'); p.add_argument('--inference-threshold',type=float,default=.1); p.add_argument('--accept-score',type=float,default=.3); p.add_argument('--min-margin',type=float,default=.1); p.add_argument('--min-coverage',type=float,default=.25); p.add_argument('--min-inside',type=float,default=.6); p.add_argument('--crop-padding',type=float,default=.3); p.add_argument('--position-tol',type=float,default=.008); p.add_argument('--angle-tol',type=float,default=2.); p.add_argument('--settle',type=float,default=.5); p.add_argument('--max-image-age',type=float,default=.7)
    a=p.parse_args(); a.names=[x.strip() for x in a.names]
    if not all(a.names) or len(set(a.names))!=len(a.names): p.error('Provide distinct nonempty names, quote multiword names')
    vals=[a.inference_threshold,a.accept_score,a.min_margin,a.min_coverage,a.min_inside,a.crop_padding,a.position_tol,a.angle_tol,a.settle,a.max_image_age]
    if not np.isfinite(vals).all() or not 0<a.inference_threshold<=a.accept_score<=1 or not all(0<=x<=1 for x in vals[2:6]) or not all(x>0 for x in vals[6:]): p.error('Invalid recognition parameters')
    run(a)

if __name__=='__main__': main()
