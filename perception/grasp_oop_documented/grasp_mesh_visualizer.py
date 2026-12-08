"""Visualize the URDF Robotiq gripper at an offline grasp hypothesis.

Inputs: frozen SAM3 NPZ/mask, cell URDF, nominal fingertip insertion (mm).
Outputs: existing grasp visualization topics and actual visual mesh markers.
No robot commands, joint-state publication or TF broadcasts. Not a collision validator.
"""
import argparse
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, unquote
import numpy as np
import rclpy
from visualization_msgs.msg import Marker
from grasp_visualizer import GraspVisualizer
from grasp_pipeline import GraspPipeline


class RobotiqMeshModel:
    """Read Arm B visual meshes and simplified prismatic kinematics from URDF."""
    def __init__(self, path):
        """Input: URDF path. Load mesh origins, vertices and joint definitions."""
        self.path = Path(path).resolve()
        root = ET.parse(self.path).getroot()
        self.links = {x.attrib['name']: x for x in root.findall('link')}
        self.joints = {x.attrib['name']: x for x in root.findall('joint')}
        self.parts = []
        for link in ('rrq_gripper_base_link', 'rrq_fingers_left_link', 'rrq_fingers_right_link'):
            joint = None if link == 'rrq_gripper_base_link' else self.joints[link.replace('_link', '_joint')]
            for visual in self.links[link].findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Expected visual mesh: '+link)
                uri = mesh.attrib['filename']
                parsed = urlparse(uri)
                if parsed.scheme != 'file':
                    raise ValueError('Expected file URI: '+uri)
                file = Path(unquote(parsed.path))
                scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                vertices = self.vertices(file) * scale
                self.parts.append((link, joint, uri, scale, self.origin(visual), vertices))
        self.base_tcp = self.origin(self.joints['arm_b_rq_tcp_joint'])
        self.base_tcp = self.base_tcp @ self.origin(self.joints['arm_b_tcp_joint'])
        if not np.allclose(self.base_tcp[:3,:3], np.eye(3)):
            raise ValueError('TCP orientation differs from expected grasp convention')

    @staticmethod
    def origin(element):
        """Return 4x4 parent-to-child pose from URDF origin (metres, radians)."""
        o = element.find('origin')
        T = np.eye(4)
        if o is None: return T
        T[:3,3] = np.fromstring(o.get('xyz','0 0 0'), sep=' ')
        r,p,y = np.fromstring(o.get('rpy','0 0 0'), sep=' ')
        cr,cp,cy = np.cos([r,p,y]); sr,sp,sy = np.sin([r,p,y])
        T[:3,:3] = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]) @ np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]]) @ np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
        return T

    @staticmethod
    def vertices(path):
        """Read binary or ASCII STL vertex samples as an (N,3) array in STL units."""
        raw = path.read_bytes()
        if len(raw)>=84 and len(raw)==84+50*struct.unpack_from('<I',raw,80)[0]:
            dt = np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
            v = np.frombuffer(raw, dtype=dt, offset=84)['vertices'].reshape(-1,3)
        else:
            v = np.array([[float(x) for x in line.split()[1:]] for line in raw.decode().splitlines() if line.strip().startswith('vertex ')])
        if not len(v) or not np.isfinite(v).all(): raise ValueError('Invalid STL: '+str(path))
        return v.astype(float)

    def geometry(self, opening_mm):
        """Return tuples (link, URI, scale, base-to-mesh pose, scaled vertices).

        Opening is nominal URDF width in mm, not a verified physical pad gap.
        """
        if not 0 <= opening_mm <= 85: raise ValueError('Opening outside 0–85 mm')
        q = opening_mm/85
        for link,joint,uri,scale,origin,vertices in self.parts:
            T = np.eye(4)
            if joint is not None:
                if joint.get('type') != 'prismatic': raise ValueError('Expected prismatic finger')
                mimic = joint.find('mimic'); axis = np.fromstring(joint.find('axis').get('xyz'),sep=' ')
                displacement = q*float(mimic.get('multiplier','1'))+float(mimic.get('offset','0'))
                lim = joint.find('limit')
                if not float(lim.get('lower'))-1e-9 <= displacement <= float(lim.get('upper'))+1e-9: raise ValueError('Finger limit violated')
                T[:3,3] = axis/np.linalg.norm(axis)*displacement
                T = self.origin(joint) @ T
            yield link,uri,scale,T@origin,vertices


class GraspMeshVisualizer(GraspVisualizer):
    """Extend existing visualizer with URDF mesh markers and table clearance diagnostic."""
    def __init__(self, result, *inputs, model, insertion_mm):
        """Initialize model before parent builds markers. Insertion is illustrative only."""
        self.model = model
        self.insertion_mm = insertion_mm
        super().__init__(result, *inputs)

    def build_markers(self, result):
        """Return existing markers, replacing proxy jaws with transformed visual meshes."""
        array = super().build_markers(result)
        array.markers = [m for m in array.markers if m.ns != 'illustrative_open_jaws']
        if result.table is None: raise ValueError('Table estimate required')
        best = result.best
        G = best.T_camera_grasp
        geometry = list(self.model.geometry(best.opening_mm))
        # Maximum axial reach of transformed visual mesh vertices in base frame.
        tip_z = max((v @ T[:3,:3].T + T[:3,3])[:,2].max() for _,_,_,T,v in geometry)
        base = G.copy()
        base[:3,3] += (self.insertion_mm/1000-tip_z)*G[:3,2]
        tcp = base @ self.model.base_tcp
        table = result.table
        print('Nominal opening (mm):', best.opening_mm, flush=True)
        print('Maximum mesh Z from base (mm):', tip_z*1000, flush=True)
        print('Candidate TCP in camera frame (m):', tcp[:3,3], flush=True)
        for i,(link,uri,scale,T,v) in enumerate(geometry):
            pose = base @ T
            camera_vertices = v @ pose[:3,:3].T + pose[:3,3]
            h = camera_vertices @ table.normal + table.d
            print(f'{link}: minimum visual-mesh table height = {h.min()*1000:.2f} mm', flush=True)
            marker = self.marker('robotiq_visual_meshes', i, Marker.MESH_RESOURCE, (.85,.65,.22,.8), scale, T=pose)
            marker.mesh_resource = uri
            marker.mesh_use_embedded_materials = False
            array.markers.append(marker)
        array.markers.append(self.marker('candidate_tcp',0,Marker.SPHERE,(.2,.6,1,1),(.005,)*3,T=tcp))
        print('Visualization only; table heights are nominal, not collision certification.', flush=True)
        return array


def main():
    """Load one frozen snapshot and publish static grasp visualization at 1 Hz."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default='cloud_results/latest_cloud.npz')
    parser.add_argument('--mask',default='cloud_results/latest_mask.png')
    parser.add_argument('--urdf',default='../urdf/cell_robotiq.urdf')
    parser.add_argument('--insertion-mm',type=float,default=7.)
    args = parser.parse_args()
    if not np.isfinite(args.insertion_mm) or args.insertion_mm < 0: parser.error('Insertion must be finite and nonnegative')
    model = RobotiqMeshModel(args.urdf)
    result = GraspPipeline().from_npz(args.input,args.mask)
    with np.load(args.input) as data:
        inputs = (data['xyz'],data['rgb'],data['object_xyz'],data['object_rgb'],str(data['frame_id'].item()))
    rclpy.init(); node = None
    try:
        node = GraspMeshVisualizer(result,*inputs,model=model,insertion_mm=args.insertion_mm)
        rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__=='__main__': main()
