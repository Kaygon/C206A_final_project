#!/usr/bin/env python3
"""Segment the existing ZED cloud using SAM3 and exact capture timestamps."""
import time
from pathlib import Path
from collections import OrderedDict

import numpy as np
import torch
import cv2
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as ROSImage, CameraInfo, PointCloud2
from cv_bridge import CvBridge
from huggingface_hub import hf_hub_download
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def stamp_key(msg):
    return (msg.header.stamp.sec, msg.header.stamp.nanosec)


def filter_cloud(msg, mask, P):
    """Return original 16-byte point records and their RGB-image pixel indices."""
    expected = {'x': 0, 'y': 4, 'z': 8, 'rgb': 12}
    actual = {f.name: (f.offset, f.datatype, f.count) for f in msg.fields}
    if msg.is_bigendian or msg.point_step != 16 or any(
        actual.get(k) != (v, 7, 1) for k, v in expected.items()
    ):
        raise ValueError('Unexpected PointCloud2 layout')
    if msg.header.frame_id != 'arm_b_wrist_camera_left_camera_frame':
        raise ValueError(f'Unexpected cloud frame: {msg.header.frame_id}')
    # Preserve packed color bits, including float bit patterns that look like NaN.
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.row_step)
    records = np.ascontiguousarray(rows[:, :msg.width * 16]).reshape(-1, 16)
    xyz = records.view('<f4').reshape(-1, 4)[:, :3]
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 0] > 0)
    idx = np.flatnonzero(valid)
    x, y, z = xyz[idx].T.astype(np.float64)
    # Verified TF: optical XYZ = (-camera_y, -camera_z, camera_x).
    optical = np.column_stack((-y, -z, x))
    projected = optical @ P[:, :3].T + P[:, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = projected[:, :2] / projected[:, 2:3]
    h, w = mask.shape
    good = (np.isfinite(uv).all(axis=1) & (projected[:, 2] > 0)
            & (uv[:, 0] >= 0) & (uv[:, 0] <= w-1)
            & (uv[:, 1] >= 0) & (uv[:, 1] <= h-1))
    idx = idx[good]
    uv = np.rint(uv[good]).astype(np.int32)
    keep = mask[uv[:, 1], uv[:, 0]] > 0
    return records, records[idx[keep]].copy(), uv[keep]


class Sam3LiveCloud(Node):
    def __init__(self):
        super().__init__('sam3_live_cloud')
        base = '/arm_b_wrist_camera/zed_node'
        self.declare_parameter('rgb_topic', base + '/rgb/color/rect/image')
        self.declare_parameter('cloud_topic', base + '/point_cloud/cloud_registered')
        self.declare_parameter('info_topic', base + '/rgb/color/rect/camera_info')
        self.declare_parameter('prompt', 'metal cover with mounting holes')
        self.declare_parameter('threshold', 0.3)
        self.declare_parameter('inference_hz', 1.0)
        self.declare_parameter('output_dir', str(Path(__file__).resolve().parent / 'cloud_results'))
        self.declare_parameter('save_every_frame', False)
        self.bridge = CvBridge()
        self.buffers = {name: OrderedDict() for name in ('rgb', 'cloud', 'info')}
        self.last_stamp = None
        self.output_dir = Path(self.get_parameter('output_dir').value).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info('Loading SAM3...')
        checkpoint = hf_hub_download(repo_id='facebook/sam3', filename='sam3.pt', local_files_only=True)
        self.model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device='cuda', eval_mode=True)
        self.processor = Sam3Processor(self.model, confidence_threshold=self.get_parameter('threshold').value)
        for name, msg_type in [('rgb', ROSImage), ('cloud', PointCloud2), ('info', CameraInfo)]:
            self.create_subscription(msg_type, self.get_parameter(name + '_topic').value,
                lambda msg, name=name: self.store(name, msg), qos_profile_sensor_data)
        self.overlay_pub = self.create_publisher(ROSImage, '/sam3/arm_b/overlay', 1)
        self.mask_pub = self.create_publisher(ROSImage, '/sam3/arm_b/mask', 1)
        self.cloud_pub = self.create_publisher(PointCloud2, '/sam3/arm_b/cloud_segmented', 1)
        hz = float(self.get_parameter('inference_hz').value)
        if hz <= 0:
            raise ValueError('inference_hz must be positive')
        self.timer = self.create_timer(1.0 / hz, self.process_image)
        self.get_logger().info(f'Waiting for exact RGB/cloud/info matches; outputs: {self.output_dir}')

    def store(self, name, msg):
        buf = self.buffers[name]
        buf[stamp_key(msg)] = msg
        while len(buf) > 15:
            buf.popitem(last=False)

    def process_image(self):
        common = set(self.buffers['rgb']) & set(self.buffers['cloud']) & set(self.buffers['info'])
        if self.last_stamp is not None:
            common = {s for s in common if s > self.last_stamp}
        if not common:
            self.get_logger().info('Waiting for a new exact timestamp match', throttle_duration_sec=5.0)
            return
        stamp = max(common)
        rgb_msg, cloud_msg, info = (self.buffers[n][stamp] for n in ('rgb', 'cloud', 'info'))
        self.last_stamp = stamp
        for buf in self.buffers.values():
            for key in list(buf):
                if key <= stamp:
                    del buf[key]
        try:
            self.infer(rgb_msg, cloud_msg, info, stamp)
        except (ValueError, RuntimeError) as exc:
            self.get_logger().error(f'Frame processing failed: {exc}')

    def infer(self, rgb_msg, cloud_msg, info, stamp):
        start = time.perf_counter()
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='rgb8')
        if (info.height, info.width) != rgb.shape[:2] or info.header.frame_id != rgb_msg.header.frame_id:
            raise ValueError('CameraInfo does not match RGB image')
        if rgb_msg.header.frame_id != 'arm_b_wrist_camera_left_camera_frame_optical':
            raise ValueError('Unexpected RGB optical frame')
        P = np.asarray(info.p, dtype=np.float64).reshape(3, 4)
        if not np.isfinite(P).all() or P[0, 0] <= 0 or P[1, 1] <= 0:
            raise ValueError('Invalid camera projection matrix')
        prompt = self.get_parameter('prompt').value
        image = Image.fromarray(rgb)
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
        scores = output['scores'].detach().float().cpu().numpy().reshape(-1)
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        overlay = rgb.copy()
        # Select the highest scoring instance, not the union of multiple covers.
        if scores.size:
            i = int(np.argmax(scores))
            selected = output['masks'][i].detach().float().cpu().numpy().squeeze() > 0.5
            if selected.shape != mask.shape:
                raise ValueError(f'Unexpected SAM3 mask shape: {selected.shape}')
            mask[selected] = 255
            overlay[selected] = (0.5 * overlay[selected] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
            x1, y1, x2, y2 = map(int, output['boxes'][i].detach().float().cpu().numpy())
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(overlay, f'{prompt}: {scores[i]:.2f}', (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 2)
        records, selected_records, uv = filter_cloud(cloud_msg, mask, P)
        # Keep original point frame, timestamp, field layout and exact color bits.
        segmented = PointCloud2()
        segmented.header = cloud_msg.header
        segmented.height = 1
        segmented.width = len(selected_records)
        segmented.fields = cloud_msg.fields
        segmented.is_bigendian = False
        segmented.point_step = 16
        segmented.row_step = 16 * segmented.width
        segmented.is_dense = True
        segmented.data = selected_records.tobytes()
        self.cloud_pub.publish(segmented)
        for arr, enc, pub in [(overlay, 'rgb8', self.overlay_pub), (mask, 'mono8', self.mask_pub)]:
            msg = self.bridge.cv2_to_imgmsg(arr, encoding=enc)
            msg.header = rgb_msg.header
            pub.publish(msg)
        # Visual check: projected points should lie on the selected object.
        projection = rgb.copy()
        projection[uv[:, 1], uv[:, 0]] = [255, 0, 0]
        prefix = f'{stamp[0]}_{stamp[1]:09d}' if self.get_parameter('save_every_frame').value else 'latest'
        for name, arr in [('raw', rgb), ('overlay', overlay), ('mask', mask), ('projection', projection)]:
            Image.fromarray(arr).save(self.output_dir / f'{prefix}_{name}.png')
        def arrays(rec):
            xyz = rec.view('<f4').reshape(-1, 4)[:, :3].copy()
            packed = rec.view('<u4').reshape(-1, 4)[:, 3]
            colors = np.column_stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)).astype(np.uint8)
            return xyz, colors
        xyz, colors = arrays(records)
        object_xyz, object_rgb = arrays(selected_records)
        np.savez(self.output_dir / f'{prefix}_cloud.npz', xyz=xyz, rgb=colors,
                 object_xyz=object_xyz, object_rgb=object_rgb, object_uv=uv,
                 P=P, stamp=np.array(stamp, dtype=np.int64), frame_id=cloud_msg.header.frame_id,
                 prompt=prompt, scores=scores, selected_score=float(scores.max()) if scores.size else np.nan,
                 cloud_shape=np.array([cloud_msg.height, cloud_msg.width]))
        self.get_logger().info(f'Prompt: {prompt} | Scores: {scores.round(3)} | Points: {len(selected_records)}/{len(records)} | Time: {time.perf_counter()-start:.3f} s')


def main():
    rclpy.init()
    node = Sam3LiveCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
