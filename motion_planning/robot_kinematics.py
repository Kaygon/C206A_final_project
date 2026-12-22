"""Read-only URDF-to-PyKDL kinematics; positions in metres, angles in radians."""
import copy
import xml.etree.ElementTree as ET
import numpy as np
import PyKDL as kdl
from scipy.spatial.transform import Rotation


def frame_from_matrix(T):
    """Convert a homogeneous parent-from-child transform to KDL Frame."""
    return kdl.Frame(kdl.Rotation(*np.asarray(T[:3,:3]).ravel().tolist()),
                     kdl.Vector(*T[:3,3].tolist()))


def matrix_from_frame(f):
    """Convert a KDL Frame to a 4x4 NumPy matrix."""
    T = np.eye(4)
    T[:3,:3] = [[f.M[i,j] for j in range(3)] for i in range(3)]
    T[:3,3] = [f.p[i] for i in range(3)]
    return T


def pose_matrix(p, r):
    """Build transform from ROS-like position and xyzw quaternion objects."""
    T = np.eye(4)
    T[:3,:3] = Rotation.from_quat([r.x,r.y,r.z,r.w]).as_matrix()
    T[:3,3] = [p.x,p.y,p.z]
    if not np.isfinite(T).all():
        raise ValueError('Nonfinite pose')
    return T


def errors(actual, target):
    """Return Euclidean translation error (m) and geodesic rotation error (rad)."""
    return (np.linalg.norm(actual[:3,3]-target[:3,3]),
            Rotation.from_matrix(target[:3,:3] @ actual[:3,:3].T).magnitude())


def jarray(q):
    a = kdl.JntArray(len(q))
    for i,x in enumerate(q): a[i] = float(x)
    return a


class RobotKinematics:
    """Build a serial chain from URDF and solve bounded numerical IK.

    Args:
        urdf: Path to active cell URDF.
        base: Reference link name.
        tip: TCP link name.
    The chain includes fixed tool offsets. Each movable joint is represented
    by a fixed origin segment followed by a local-axis motion segment, so
    URDF origin rotations and joint axes are applied in the correct order.
    """
    def __init__(self, urdf, base='arm_b_base', tip='arm_b_tcp'):
        root = ET.parse(urdf).getroot()
        joints = root.findall('joint')
        # Controller base is a fixed sibling of the actuated chain's root.
        # Walk back only through fixed ancestors until a common ancestor.
        by_child = {j.find('child').get('link'):j for j in joints}
        def ancestors(link):
            path = [link]
            while link in by_child:
                link = by_child[link].find('parent').get('link')
                path.append(link)
            return path
        bpath = ancestors(base); tpath = ancestors(tip)
        common = next((x for x in bpath if x in tpath), None)
        if common is None: raise ValueError('Disconnected base and TCP')
        self.chain = kdl.Chain(); self.names=[]; lo=[]; hi=[]
        fixed = getattr(kdl.Joint, 'Fixed', getattr(kdl.Joint, 'None', None))
        def origin(j):
            o = j.find('origin'); T = np.eye(4)
            if o is not None:
                T[:3,3] = np.fromstring(o.get('xyz','0 0 0'),sep=' ')
                T[:3,:3] = Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
            return T
        def add_fixed(name,T):
            self.chain.addSegment(kdl.Segment(name,kdl.Joint(fixed),frame_from_matrix(T)))
        for link in bpath[:bpath.index(common)]:
            j=by_child[link]
            if j.get('type')!='fixed': raise ValueError('Base path requires inverse movable joint')
            add_fixed('inverse_'+j.get('name'),np.linalg.inv(origin(j)))
        for link in reversed(tpath[:tpath.index(common)]):
            j=by_child[link]; name=j.get('name'); typ=j.get('type')
            add_fixed(name+'_origin',origin(j))
            if typ=='fixed': continue
            if typ!='revolute' or j.find('mimic') is not None:
                raise ValueError('Unsupported movable joint: '+name)
            axis=j.find('axis'); a=np.fromstring(axis.get('xyz','1 0 0') if axis is not None else '1 0 0',sep=' ')
            a=a/np.linalg.norm(a)
            self.chain.addSegment(kdl.Segment(link,kdl.Joint(name,kdl.Vector(0,0,0),kdl.Vector(*a.tolist()),kdl.Joint.RotAxis),kdl.Frame.Identity()))
            self.names.append(name); lim=j.find('limit'); lo.append(float(lim.get('lower'))); hi.append(float(lim.get('upper')))
        if len(self.names)!=6 or self.chain.getNrOfJoints()!=6: raise ValueError('Expected six arm joints')
        self.lower=np.array(lo); self.upper=np.array(hi)
        self.fk_solver=kdl.ChainFkSolverPos_recursive(self.chain)
        self.jac_solver=kdl.ChainJntToJacSolver(self.chain)
        self.vel_solver=kdl.ChainIkSolverVel_pinv(self.chain)
        self.ik_solver=kdl.ChainIkSolverPos_NR_JL(self.chain,jarray(self.lower),jarray(self.upper),self.fk_solver,self.vel_solver,200,1e-6)

    def quick(self,iterations=30):
        """The same arm with an IK solver that gives up after a few iterations: for near targets inside a 5 ms
        streaming loop, where a pose that cannot be reached must not cost 200 iterations."""
        q=copy.copy(self)
        q.ik_solver=kdl.ChainIkSolverPos_NR_JL(self.chain,jarray(self.lower),jarray(self.upper),self.fk_solver,self.vel_solver,iterations,1e-6)
        return q

    def fk(self,q):
        """Return base-from-TCP homogeneous pose for six joint angles."""
        f=kdl.Frame(); rc=self.fk_solver.JntToCart(jarray(q),f)
        if rc<0: raise RuntimeError(f'FK code {rc}')
        return matrix_from_frame(f)

    def jacobian(self,q):
        """Return 6x6 geometric Jacobian, linear then angular, in base frame."""
        J=kdl.Jacobian(6); rc=self.jac_solver.JntToJac(jarray(q),J)
        if rc<0: raise RuntimeError(f'Jacobian code {rc}')
        return np.array([[J[i,j] for j in range(6)] for i in range(6)])

    def solve(self,target,seed):
        """Return solver code, q (rad), independent FK errors (m, rad)."""
        # The rotation must be exactly orthonormal: with a pose rounded to 5 decimals (as the plate tracker sends it) the
        # solver may never get to its 1e-6 and runs off to the joint limits ('no IK' for 45 of 600 reachable plate grasps).
        target=np.array(target,float); U,_,Vt=np.linalg.svd(target[:3,:3]); target[:3,:3]=U@Vt
        out=kdl.JntArray(6)
        rc=self.ik_solver.CartToJnt(jarray(seed),frame_from_matrix(target),out)
        q=np.array([out[i] for i in range(6)])
        if not np.isfinite(q).all(): raise ValueError('Nonfinite IK result')
        return rc,q,errors(self.fk(q),target)
