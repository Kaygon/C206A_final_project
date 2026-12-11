#!/usr/bin/env python3
"""Live SAM3 segmentation and geometric grasp visualization; no motion commands.

Derived from the tested sam3_live_cloud.py. Inputs are exact-time ZED RGB,
cloud and CameraInfo messages. Outputs are segmentation and grasp hypotheses.
"""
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
        super().__init__('sam3_live_grasp')
        base = '/arm_b_wrist_camera/zed_node'
        self.declare_parameter('rgb_topic', base + '/rgb/color/rect/image')
        self.declare_parameter('cloud_topic', base + '/point_cloud/cloud_registered')
        self.declare_parameter('info_topic', base + '/rgb/color/rect/camera_info')
        self.declare_parameter('prompt', 'metal cover with mounting holes')
        self.declare_parameter('threshold', 0.3)
        self.declare_parameter('inference_hz', 1.0)
        self.declare_parameter('output_dir', str(Path(__file__).resolve().parent.parent / 'live_grasp_results'))
        self.declare_parameter('save_every_frame', False)
        self.declare_parameter('save_snapshots', False)
        self.bridge = CvBridge()
        self.buffers = {name: OrderedDict() for name in ('rgb', 'cloud', 'info')}
        self.last_stamp = None
        self.output_dir = Path(self.get_parameter('output_dir').value).expanduser()
        if self.get_parameter('save_snapshots').value:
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
        except Exception as exc:
            self.get_logger().error(f'Frame processing failed: {exc}')
            self.clear_grasps(cloud_msg.header)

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
            if self.get_parameter('save_snapshots').value:
                Image.fromarray(arr).save(self.output_dir / f'{prefix}_{name}.png')
        def arrays(rec):
            xyz = rec.view('<f4').reshape(-1, 4)[:, :3].copy()
            packed = rec.view('<u4').reshape(-1, 4)[:, 3]
            colors = np.column_stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255)).astype(np.uint8)
            return xyz, colors
        xyz, colors = arrays(records)
        object_xyz, object_rgb = arrays(selected_records)
        if self.get_parameter('save_snapshots').value:
            np.savez(self.output_dir / f'{prefix}_cloud.npz', xyz=xyz, rgb=colors,
                     object_xyz=object_xyz, object_rgb=object_rgb, object_uv=uv,
                     P=P, stamp=np.array(stamp, dtype=np.int64), frame_id=cloud_msg.header.frame_id,
                     prompt=prompt, scores=scores, selected_score=float(scores.max()) if scores.size else np.nan,
                     cloud_shape=np.array([cloud_msg.height, cloud_msg.width]))
        self.get_logger().info(f'Prompt: {prompt} | Scores: {scores.round(3)} | Points: {len(selected_records)}/{len(records)} | Time: {time.perf_counter()-start:.3f} s')

        self.plan_observation(cloud_msg.header, xyz, colors, object_xyz, object_rgb, P, mask, stamp, image=rgb)


# The existing offline modules are siblings within this directory.
import sys
from geometry_msgs.msg import PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Duration
from std_msgs.msg import Header
from grasp_boundary import BoundaryExtractor
from grasp_pipeline import GraspPipeline
from grasp_visualizer import GraspVisualizer
from grasp_mesh_visualizer import RobotiqMeshModel
from mask_outline import mask_surface_points


class LiveGrasp(Sam3LiveCloud):
    """Reuse SAM3 acquisition and the existing geometric planner in memory.

    Inputs: exact synchronized RGB/cloud/intrinsics and an Arm B URDF.
    Outputs: camera-frame RViz markers and pose arrays (hypotheses only).
    No TF broadcasting, joint commands, motion services or controller clients.
    """
    point = staticmethod(GraspVisualizer.point)
    quaternion = staticmethod(GraspVisualizer.quaternion)
    marker = GraspVisualizer.marker
    cloud_message = GraspVisualizer.cloud_message

    @classmethod
    def pose(cls, T):
        """Convert a camera-frame rigid transform to ROS Pose (metres)."""
        return GraspVisualizer.pose(T)

    def __init__(self):
        """Initialize model and planner once; configure live visualization topics."""
        super().__init__()
        self.declare_parameter('urdf', str(Path(__file__).resolve().parents[2] / 'urdf/cell_robotiq.urdf'))
        self.declare_parameter('insertion_mm', 7.0)
        self.declare_parameter('min_points', 100)
        self.declare_parameter('min_table_clearance_mm', 3.0)
        self.declare_parameter('max_observation_age_s', 12.0)
        # Optional sanity check of the segmented object's footprint (length, width in mm, PCA extents).
        # [0.0, 0.0] = off. For the ignition cover use [98.0, 74.0]: a mask that also covers a
        # neighbouring object, or a cover cut off at the image edge, is rejected instead of grasped.
        self.declare_parameter('expected_size_mm', [0.0, 0.0])
        self.declare_parameter('size_tolerance_mm', 15.0)
        # Outline used for the grasp: points within this distance of the top surface (along the cover normal).
        # The old 3 mm band dropped the cover's curved/lower rim on one side, so the outline was lopsided and
        # the jaw centre was off the real cover centre: one finger touched first and pushed the cover sideways.
        # 10 mm should keep the whole rim, BUT on 2026-12-09 it produced no grasps at all (blurred depth at
        # the edges widened the outline past the 85 mm jaw), so the default stays 3 mm. Try 5-6 if needed.
        self.declare_parameter('outline_band_mm', 3.0)
        # Grasp outline from SAM3's mask (every mask pixel's ray hits the cover's top plane, fitted to the depth
        # points that exist), not from the depth points alone: reflections on the silver cover leave holes in
        # the depth, which pulled the centre off and cut corners off the outline. Falls back to the depth
        # points (and says why) when the plane or the mask cannot be trusted. -p use_mask_outline:=false = old way.
        self.declare_parameter('use_mask_outline', True)
        self.declare_parameter('mask_outline_step', 2)  # every 2nd pixel row/column
        self.outline_pub = self.create_publisher(PointCloud2, '/grasp/outline_cloud', 1)
        # See the centre: camera image with SAM3's outline (green), the centre from the outline (magenta +),
        # the old centre from the depth points alone (grey x) and the planned grasp line (cyan).
        self.centre_pub = self.create_publisher(ROSImage, '/sam3/arm_b/centroid', 1)
        # ... also written to a file each frame, to open in VS Code (no display needed); '' = off
        self.declare_parameter('centroid_image', str(self.output_dir / 'centroid_latest.png'))
        self.pipeline = GraspPipeline(boundary=BoundaryExtractor(float(self.get_parameter('outline_band_mm').value)))
        self.mesh_model = RobotiqMeshModel(self.get_parameter('urdf').value)
        self.frame_id = 'arm_b_wrist_camera_left_camera_frame'
        self.capture_header = Header(frame_id=self.frame_id)
        self.marker_pub = self.create_publisher(MarkerArray, '/grasp/markers', 1)
        self.candidates_pub = self.create_publisher(PoseArray, '/grasp/candidates', 1)
        self.tcp_pub = self.create_publisher(PoseArray, '/grasp/tcp_hypotheses', 1)
        self.object_pub = self.create_publisher(PointCloud2, '/grasp/object_cloud', 1)
        self.scene_pub = self.create_publisher(PointCloud2, '/grasp/scene_cloud', 1)
        self.last_success = None
        self.watchdog = self.create_timer(1.0, self.expire)
        self.get_logger().info('Live grasp visualization ready; no robot commands')

    def header(self):
        """Return the original synchronized camera capture header, not current time."""
        return self.capture_header

    def clear_grasps(self, header):
        """Invalidate old markers and pose arrays after failure or expiry."""
        self.marker_pub.publish(MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)]))
        self.candidates_pub.publish(PoseArray(header=header))
        self.tcp_pub.publish(PoseArray(header=header))
        self.last_success = None

    def expire(self):
        """Clear old hypotheses when acquisition stops (wall-clock watchdog)."""
        if self.last_success is not None and time.monotonic()-self.last_success > self.get_parameter('max_observation_age_s').value:
            self.clear_grasps(self.capture_header)

    @staticmethod
    def at(p):
        T = np.eye(4); T[:3, 3] = p
        return T

    def publish_centre_image(self, image, mask, P, centre, old, contacts, text, header):
        """Camera image with the outline, both centres and the grasp line (cloud-frame points, metres)."""
        def uv(p):
            p = np.atleast_2d(p)
            o = np.column_stack([-p[:, 1], -p[:, 2], p[:, 0]]) @ P[:, :3].T + P[:, 3]  # optical = (-y, -z, x)
            return [tuple(int(round(v)) for v in q[:2] / q[2]) for q in o]
        img = np.ascontiguousarray(image.copy())
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, (0, 255, 0), 1)
        a, b = uv(contacts)
        cv2.line(img, a, b, (0, 220, 255), 2)
        cv2.drawMarker(img, uv(old)[0], (160, 160, 160), cv2.MARKER_TILTED_CROSS, 14, 2)
        cv2.drawMarker(img, uv(centre)[0], (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 0, 255), 2)
        msg = self.bridge.cv2_to_imgmsg(img, encoding='rgb8')
        msg.header = Header(stamp=header.stamp, frame_id='arm_b_wrist_camera_left_camera_frame_optical')
        self.centre_pub.publish(msg)
        path = self.get_parameter('centroid_image').value
        if path:
            try:
                path = Path(path).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name('.' + path.name)
                cv2.imwrite(str(tmp), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                tmp.replace(path)  # whole file at once: a viewer never reads half an image
            except Exception as exc:
                self.get_logger().warn(f'centroid image not written: {exc}', throttle_duration_sec=30.0)

    def plan_observation(self, header, xyz, rgb, object_xyz, object_rgb, P, mask, stamp, image=None):
        """Plan from one capture; publish only camera-frame diagnostic hypotheses.

        XYZ is in metres, RGB uint8, P is 3x4, mask is HxW, stamp is (sec,nsec).
        Reject missing grasps and nominal table-clearance violations. Does not
        certify actual contact, full collision clearance or robot reachability.
        """
        start = time.perf_counter()
        self.capture_header = header
        self.object_pub.publish(self.cloud_message(object_xyz, object_rgb))
        self.scene_pub.publish(self.cloud_message(xyz, rgb))
        try:
            if len(object_xyz) < self.get_parameter('min_points').value:
                raise ValueError('Too few segmented points')
            grasp_xyz, grasp_rgb, outline = object_xyz, object_rgb, 'depth points'
            if self.get_parameter('use_mask_outline').value and image is not None:
                try:
                    pts, px, info = mask_surface_points(mask, P, object_xyz,
                                                        step=max(1, int(self.get_parameter('mask_outline_step').value)))
                    grasp_xyz, grasp_rgb = pts, image[px[:, 1], px[:, 0]]
                    outline = (f"SAM3 mask, depth on {info['depth_coverage']:.0%} of it, "
                               f"centre moved {info['centre_shift_mm']:.1f} mm")
                    self.outline_pub.publish(self.cloud_message(grasp_xyz, grasp_rgb))
                except ValueError as exc:
                    outline = f'depth points (mask not used: {exc})'
            result = self.pipeline.run(grasp_xyz, grasp_rgb, header.frame_id,
                                       xyz=xyz, P=P, mask=mask, stamp=np.asarray(stamp))
            if not result.candidates or result.table is None:
                raise ValueError('No grasp or table plane')
            size = np.sort(np.asarray(result.boundary.pca.dimensions_mm[:2], float))[::-1]
            expected = np.sort(np.asarray(self.get_parameter('expected_size_mm').value, float))[::-1]
            if expected[0] > 0 and np.any(np.abs(size - expected) > self.get_parameter('size_tolerance_mm').value):
                raise ValueError(f'Object footprint {size[0]:.0f} x {size[1]:.0f} mm, expected '
                                 f'{expected[0]:.0f} x {expected[1]:.0f} mm: clutter in the mask or object cut off')
            G = result.best.T_camera_grasp
            geometry = list(self.mesh_model.geometry(result.best.opening_mm))
            tip_z = max((v @ T[:3,:3].T + T[:3,3])[:,2].max() for _,_,_,T,v in geometry)
            insertion = float(self.get_parameter('insertion_mm').value)/1000
            if not np.isfinite(insertion) or insertion < 0:
                raise ValueError('Invalid insertion depth')
            base = G.copy()
            base[:3,3] += (insertion-tip_z)*G[:3,2]
            tcp = base @ self.mesh_model.base_tcp
            table = result.table
            markers = [m for m in GraspVisualizer.build_markers(self,result).markers
                       if m.ns != 'illustrative_open_jaws']
            heights = []
            for i,(link,uri,scale,T,v) in enumerate(geometry):
                pose = base @ T
                h = (v @ pose[:3,:3].T + pose[:3,3]) @ table.normal + table.d
                heights.append(float(h.min()*1000))
                m = self.marker('robotiq_visual_meshes',i,Marker.MESH_RESOURCE,(.85,.65,.22,.8),scale,T=pose)
                m.mesh_resource = uri
                m.mesh_use_embedded_materials = False
                markers.append(m)
            if min(heights) < self.get_parameter('min_table_clearance_mm').value:
                raise ValueError(f'Nominal mesh-table clearance too small: {min(heights):.2f} mm')
            age = (self.get_clock().now().nanoseconds - (int(stamp[0])*10**9+int(stamp[1])))/1e9
            if age < -0.5 or age > self.get_parameter('max_observation_age_s').value:
                raise ValueError(f'Observation timestamp age {age:.2f} s outside limit')
            markers.append(self.marker('candidate_tcp',0,Marker.SPHERE,(.2,.6,1,1),(.005,)*3,T=tcp))
            centre = result.boundary.pca.centroid                       # what the grasp is centred on
            old = np.asarray(object_xyz, float)
            old = old[np.isfinite(old).all(axis=1)].mean(axis=0)       # depth points alone (the old centre)
            markers.append(self.marker('cover_centroid',0,Marker.SPHERE,(1,0,1,1),(.008,)*3,T=self.at(centre)))
            markers.append(self.marker('depth_centroid',0,Marker.SPHERE,(.6,.6,.6,.9),(.006,)*3,T=self.at(old)))
            if image is not None:
                self.publish_centre_image(image, mask, P, centre, old, contacts=result.boundary.pca.to_camera(
                    np.column_stack([result.best.contacts_mm, np.full(2, result.boundary.plane_center_mm)])),
                    text=f'{size[0]:.0f}x{size[1]:.0f} mm, shift {np.linalg.norm(centre-old)*1000:.1f} mm',
                    header=header)
            for m in markers:
                m.lifetime = Duration(sec=12)
            self.marker_pub.publish(MarkerArray(markers=[Marker(header=header,action=Marker.DELETEALL)]+markers))
            self.candidates_pub.publish(PoseArray(header=header,poses=[self.pose(c.T_camera_grasp) for c in result.candidates]))
            self.tcp_pub.publish(PoseArray(header=header,poses=[self.pose(tcp)]))
            self.last_success = time.monotonic()
            self.get_logger().info(f'Grasp score={result.best.score:.3f} | opening={result.best.opening_mm:.2f} mm | object {size[0]:.0f} x {size[1]:.0f} mm | min table clearance={min(heights):.2f} mm | planning={time.perf_counter()-start:.2f} s | age={age:.2f} s | outline: {outline}')
        except Exception as exc:
            self.clear_grasps(header)
            self.get_logger().warn(f'Grasp unavailable: {type(exc).__name__}: {exc}')


def main():
    """Start ROS perception only and stop cleanly on Ctrl+C."""
    rclpy.init()
    node = None
    try:
        node = LiveGrasp()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.clear_grasps(node.capture_header)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
