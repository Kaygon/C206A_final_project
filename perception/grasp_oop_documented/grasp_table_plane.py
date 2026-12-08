"""Estimate a dominant background plane using RANSAC and SVD.

Input: original scene cloud and segmented cloud in ZED camera-frame metres,
rectified optical projection matrix and matching image mask. Output:
TablePlaneResult with plane coefficients, signed heights and diagnostics.
Assumes the dominant background plane is the table; verify visually."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2

@dataclass
class TablePlaneResult:
    """Store table geometry and height measurements.
    
    Attributes:
        normal: (3,) unit normal toward camera origin.
        d: Plane offset in metres, n·p + d = 0.
        table_axes: (3, 3) table basis columns, third column is normal.
        table_origin: (3,) object centroid projected onto table, metres.
        table_rms_m: RMS residual of final background inliers, metres.
        object_heights_m: Signed heights for finite object points, metres.
        scene_heights_m: Signed heights for valid forward scene points, metres.
        inlier_fraction: Fraction of background fitting points accepted.
        inlier_count: Number of final background inliers.
        scene_xyz: Filtered (N, 3) scene coordinates in metres.
        object_xyz: Filtered (M, 3) object coordinates in metres.
        object_rgb: Optional normalized (M, 3) colors.
        frame_id: Camera frame name.
        stamp: Optional source timestamp, typically (sec, nanosec)."""
    normal: np.ndarray
    d: float
    table_axes: np.ndarray
    table_origin: np.ndarray
    table_rms_m: float
    object_heights_m: np.ndarray
    scene_heights_m: np.ndarray
    inlier_fraction: float
    inlier_count: int
    scene_xyz: np.ndarray
    object_xyz: np.ndarray
    object_rgb: np.ndarray | None
    frame_id: str
    stamp: np.ndarray | None

    def heights(self, points):
        """Calculate signed perpendicular distance to the table.
        
        Args:
            points: (..., 3) XYZ in the same camera frame, metres.
        Returns:
            Signed heights in metres, positive on the camera side."""
        return np.asarray(points) @ self.normal + self.d

    def save(self,path):
        """Save plane parameters and height diagnostics to NPZ.
        
        Args:
            path: Destination filename or Path.
        Returns:
            None. Does not serialize full scene or object XYZ/RGB arrays."""
        fields={k:getattr(self,k) for k in ['normal','d','table_axes','table_origin','table_rms_m','object_heights_m','scene_heights_m','frame_id','inlier_fraction','inlier_count']}
        if self.stamp is not None: fields['stamp']=self.stamp
        np.savez(path,**fields)

class TablePlaneEstimator:
    """Fit the dominant background plane after excluding the segmented object."""
    def __init__(self,threshold_m=.002,iterations=500,max_fit_points=15000,mask_dilation=15,seed=0):
        """Configure RANSAC and segmentation exclusion.
        
        Args:
            threshold_m: Inlier distance tolerance, metres.
            iterations: Number of random plane hypotheses.
            max_fit_points: Maximum random subset size for RANSAC.
            mask_dilation: Elliptical dilation kernel size in pixels.
            seed: Random generator seed for reproducibility.
        Raises:
            ValueError: Nonpositive fitting parameters."""
        if min(threshold_m,iterations,max_fit_points,mask_dilation)<=0: raise ValueError('Invalid fitting parameters')
        self.threshold_m=threshold_m; self.iterations=iterations; self.max_fit_points=max_fit_points; self.mask_dilation=mask_dilation; self.seed=seed

    def background_mask(self,xyz,P,mask):
        """Identify points projecting outside the dilated object mask.
        
        Args:
            xyz: (N, 3) ZED camera-frame points, metres.
            P: (3, 4) rectified optical-frame camera projection matrix.
            mask: (H, W) image mask, nonzero for the object.
        Returns:
            (N,) boolean array; True for valid in-image background projections.
        Notes:
            Uses the camera-to-optical mapping (x,y,z) → (-y,-z,x).
            Out-of-image points are excluded rather than assumed background."""
        expanded=cv2.dilate((mask>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(self.mask_dilation,self.mask_dilation)))
        optical=np.column_stack([-xyz[:,1],-xyz[:,2],xyz[:,0]])
        projected=optical@P[:,:3].T+P[:,3]
        valid=np.isfinite(projected).all(axis=1)&(projected[:,2]>0)
        ids=np.flatnonzero(valid); uv=np.rint(projected[ids,:2]/projected[ids,2,None]).astype(int)
        good=(uv[:,0]>=0)&(uv[:,0]<mask.shape[1])&(uv[:,1]>=0)&(uv[:,1]<mask.shape[0])
        bg=np.zeros(len(xyz),bool); bg[ids[good]]=expanded[uv[good,1],uv[good,0]]==0
        return bg

    def fit_plane(self,points):
        """Fit a plane to finite background points via RANSAC and SVD refinement.
        
        Args:
            points: (N, 3) background XYZ in metres; at least 100 samples.
        Returns:
            Tuple (normal, d, inliers, residual), with unit normal, offset in metres,
            (N,) boolean inlier mask and (N,) signed residuals in metres.
        Raises:
            ValueError: Insufficient data or failed plane fitting/refinement."""
        points=np.asarray(points,dtype=float)
        if len(points)<100: raise ValueError('Insufficient background points')
        rng=np.random.default_rng(self.seed)
        subset=points[rng.choice(len(points),self.max_fit_points,replace=False)] if len(points)>self.max_fit_points else points
        best=None; count=0
        for _ in range(self.iterations):
            a,b,c=subset[rng.choice(len(subset),3,replace=False)]; n=np.cross(b-a,c-a); length=np.linalg.norm(n)
            if length<1e-9: continue
            n/=length; inliers=np.abs(subset@n-n@a)<self.threshold_m
            if inliers.sum()>count: best=inliers; count=int(inliers.sum())
        if best is None or count<50: raise ValueError('RANSAC failed')
        selected=subset[best]
        for _ in range(4):
            if len(selected)<50: raise ValueError('Plane refinement failed')
            center=selected.mean(axis=0); n=np.linalg.svd(selected-center,full_matrices=False)[2][-1]; d=-n@center
            selected=points[np.abs(points@n+d)<self.threshold_m]
        if n@(-center)<0: n=-n; d=-d
        residual=points@n+d; inliers=np.abs(residual)<self.threshold_m
        if inliers.sum()<50: raise ValueError('Too few final inliers')
        return n,float(d),inliers,residual

    def fit(self,xyz,object_xyz,P,mask,object_rgb=None,frame_id='',stamp=None):
        """Estimate the table and compute scene/object signed heights.
        
        Args:
            xyz: (N, 3) original scene in camera-frame metres.
            object_xyz: (M, 3) segmented object in the same frame and units.
            P: (3, 4) optical-frame projection matrix.
            mask: (H, W) synchronized object segmentation mask.
            object_rgb: Optional (M, 3) RGB values in 0–255.
            frame_id: Source frame name.
            stamp: Optional source timestamp.
        Returns:
            TablePlaneResult for the filtered valid arrays.
        Raises:
            ValueError: Insufficient object points or failed plane fit.
        Notes:
            Inputs must describe the same observation; synchronization is not checked here."""
        xyz=np.asarray(xyz,dtype=float); obj=np.asarray(object_xyz,dtype=float)
        xyz=xyz[np.isfinite(xyz).all(axis=1)&(xyz[:,0]>0)]
        valid=np.isfinite(obj).all(axis=1); obj=obj[valid]
        if len(obj)<3: raise ValueError('Insufficient object points')
        colors=np.asarray(object_rgb)[valid]/255. if object_rgb is not None else None
        bg=xyz[self.background_mask(xyz,np.asarray(P),np.asarray(mask))]
        n,d,inliers,residual=self.fit_plane(bg)
        center=obj.mean(axis=0); origin=center-(center@n+d)*n
        ref=np.array([0.,1.,0.]) if abs(n[1])<=.9 else np.array([0.,0.,1.])
        t1=ref-(ref@n)*n; t1/=np.linalg.norm(t1); axes=np.column_stack([t1,np.cross(n,t1),n])
        return TablePlaneResult(n,d,axes,origin,float(np.sqrt(np.mean(residual[inliers]**2))),obj@n+d,xyz@n+d,float(inliers.mean()),int(inliers.sum()),xyz,obj,colors,frame_id,stamp)

    def from_npz(self,path,mask_path):
        """Read a SAM3 NPZ and its matching mask PNG and return TablePlaneResult.
        
        Args:
            path: Input NPZ filename.
            mask_path: Matching mask image filename.
        Raises:
            ValueError: Mask cannot be read."""
        mask=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError('Cannot read mask')
        with np.load(path) as d:
            return self.fit(d['xyz'],d['object_xyz'],d['P'],mask,d['object_rgb'],str(d['frame_id'].item()),d['stamp'])

    @staticmethod
    def plot(r,path):
        """Save scene/object height maps, side view and height histogram.
        
        Args:
            r: TablePlaneResult.
            path: Output PNG filename.
        Returns:
            None. Plot distances are in mm."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        scene=(r.scene_xyz-r.table_origin)@r.table_axes*1000; obj=(r.object_xyz-r.table_origin)@r.table_axes*1000
        fig,axs=plt.subplots(2,2,figsize=(14,11))
        for ax,pts,title,kwargs in [(axs[0,0],scene,'Scene height map',dict(vmin=-5,vmax=30)),(axs[0,1],obj,'Segmented object height map',{})]:
            sc=ax.scatter(*pts[:,:2].T,c=pts[:,2],cmap='viridis',s=3,**kwargs); fig.colorbar(sc,ax=ax,label='Height above table (mm)'); ax.set(title=title,xlabel='Table axis 1 (mm)',ylabel='Table axis 2 (mm)',aspect='equal')
        near=np.linalg.norm(scene[:,:2],axis=1)<100; ax=axs[1,0]; ax.scatter(scene[near,0],scene[near,2],c='lightgray',s=2); ax.scatter(obj[:,0],obj[:,2],c=r.object_rgb if r.object_rgb is not None else 'gray',s=4); ax.axhline(0,c='red'); ax.set(title='Side view relative to table',xlabel='Table axis 1 (mm)',ylabel='Height (mm)',ylim=(min(-5,np.percentile(obj[:,2],1)-3),max(20,np.percentile(obj[:,2],99)+5)))
        ax=axs[1,1]; ax.hist(obj[:,2],bins=70,color='steelblue'); ax.axvline(0,c='red'); ax.axvline(np.median(obj[:,2]),c='green',ls='--'); ax.set(title='Object height distribution',xlabel='Height above table (mm)',ylabel='Point count')
        fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__':
    out=Path('cloud_results'); estimator=TablePlaneEstimator(); r=estimator.from_npz(out/'latest_cloud.npz',out/'latest_mask.png'); r.save(out/'grasp_table_plane.npz'); estimator.plot(r,out/'grasp_table_plane.png')
    print('Normal:',r.normal,'d (m):',r.d,'Inlier fraction:',r.inlier_fraction,'RMS (mm):',r.table_rms_m*1000)
    print('Object height percentiles (mm):',np.percentile(r.object_heights_m,[0,1,5,25,50,75,95,99,100])*1000)
    print('Saved table plane NPZ and PNG')
