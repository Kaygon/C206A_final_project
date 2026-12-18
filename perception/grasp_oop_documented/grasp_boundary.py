"""Extract a convex planar outline from PCA coordinates.

Input: PCAResult. Output: BoundaryResult with hull and outward edge normals
in the v1–v2 plane (mm), optionally serialized to NPZ or plotted.
Assumes a nearly planar, approximately convex object; holes and concavities
are not represented by the hull."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
from generate_pca import PCAAnalyzer, PCAResult

@dataclass
class BoundaryResult:
    """Store the planar boundary and its source PCA result.
    
    Attributes:
        pca: Source PCAResult.
        surface_mask: (N,) boolean mask of samples close to median surface.
        hull_mm: (H, 2) counterclockwise convex hull vertices in local mm.
        edge_midpoints_mm: (E, 2) midpoints of nondegenerate hull edges.
        edge_normals: (E, 2) outward unit normals in the PCA plane.
        edge_lengths_mm: (E,) edge lengths in mm.
        plane_center_mm: Median v3 coordinate in mm.
        plane_threshold_mm: Half-width of the accepted surface band in mm."""
    pca: PCAResult
    surface_mask: np.ndarray
    hull_mm: np.ndarray
    edge_midpoints_mm: np.ndarray
    edge_normals: np.ndarray
    edge_lengths_mm: np.ndarray
    plane_center_mm: float
    plane_threshold_mm: float

    @property
    def area_centroid_mm(self):
        """Centroid of the filled convex polygon in the original PCA plane (mm).

        Independent of sample density inside an unchanged hull; neither an
        average of hull vertices nor a 3D center of mass. Holes are filled.
        Keep the PCA origin unchanged for all coordinate transformations.
        """
        hull = np.asarray(self.hull_mm, dtype=np.float64)
        if (hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3
                or not np.isfinite(hull).all()):
            raise ValueError('Invalid hull for area centroid')
        # Polygon area moments (shoelace formula); use a nearby reference
        # to improve numerical precision for translated polygons.
        origin = hull[0]
        p = hull - origin
        q = np.roll(p, -1, axis=0)
        cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
        area2 = float(cross.sum())
        if not np.isfinite(area2) or abs(area2) <= 1e-9:
            raise ValueError('Degenerate hull for area centroid')
        center = origin + ((p + q) * cross[:, None]).sum(axis=0) / (3 * area2)
        if not np.isfinite(center).all():
            raise ValueError('Invalid hull area centroid')
        return center

    def save(self, path):
        """Write boundary arrays and PCA geometry to an NPZ file.
        
        Args:
            path: Destination filename or Path.
        Returns:
            None. RGB colors are not serialized by this method."""
        p = self.pca
        np.savez(path, centroid=p.centroid, axes=p.axes, eigenvalues=p.eigenvalues,
                 local_points_mm=p.local_points_mm, surface_points_mm=p.local_points_mm[self.surface_mask],
                 hull_mm=self.hull_mm, area_centroid_mm=self.area_centroid_mm,
                 edge_midpoints_mm=self.edge_midpoints_mm,
                 edge_normals=self.edge_normals, edge_lengths_mm=self.edge_lengths_mm,
                 plane_center_mm=self.plane_center_mm, plane_threshold_mm=self.plane_threshold_mm,
                 frame_id=p.frame_id, surface_mask=self.surface_mask)

    @classmethod
    def load(cls, path):
        """Reconstruct BoundaryResult from a saved boundary NPZ.
        
        Args:
            path: Source filename or Path.
        Returns:
            BoundaryResult with a recomputed surface mask and no stored RGB colors."""
        with np.load(path) as d:
            p = PCAResult(d['centroid'],d['axes'],d['eigenvalues'],d['local_points_mm'],frame_id=str(d['frame_id'].item()))
            center, threshold = float(d['plane_center_mm']),float(d['plane_threshold_mm'])
            mask = np.abs(p.local_points_mm[:,2]-center)<=threshold
            return cls(p,mask,d['hull_mm'],d['edge_midpoints_mm'],d['edge_normals'],d['edge_lengths_mm'],center,threshold)

class BoundaryExtractor:
    """Estimate a 2D convex boundary and outward normals from near-surface points."""
    def __init__(self, plane_threshold_mm=3.0):
        """Configure the surface selection band.
        
        Args:
            plane_threshold_mm: Positive distance from median v3, in mm.
        Raises:
            ValueError: Nonpositive threshold."""
        if plane_threshold_mm <= 0: raise ValueError('threshold must be positive')
        self.plane_threshold_mm = plane_threshold_mm

    def extract(self, pca):
        """Project near-surface samples, compute a CCW hull and edge normals.
        
        Args:
            pca: PCAResult with local_points_mm.
        Returns:
            BoundaryResult. Normals describe the projected outline, not measured
            three-dimensional contact surfaces.
        Raises:
            ValueError: Too few surface points or degenerate hull."""
        local = pca.local_points_mm
        center = float(np.median(local[:,2]))
        mask = np.abs(local[:,2]-center)<=self.plane_threshold_mm
        if mask.sum()<3: raise ValueError('Too few surface points')
        hull = cv2.convexHull(local[mask,:2].astype(np.float32),clockwise=False).reshape(-1,2).astype(float)
        if len(hull)<3 or cv2.contourArea(hull.astype(np.float32))<=0: raise ValueError('Degenerate hull')
        area2 = np.sum(hull[:,0]*np.roll(hull[:,1],-1)-hull[:,1]*np.roll(hull[:,0],-1))
        if area2<0: hull=hull[::-1]
        nxt=np.roll(hull,-1,axis=0); edges=nxt-hull
        lengths=np.linalg.norm(edges,axis=1); good=lengths>1e-6
        tangents=edges[good]/lengths[good,None]
        normals=np.column_stack([tangents[:,1],-tangents[:,0]])
        return BoundaryResult(pca,mask,hull,((hull+nxt)/2)[good],normals,lengths[good],center,self.plane_threshold_mm)

    @staticmethod
    def plot(result,path):
        """Save projected points, convex hull and outward normals as a PNG.
        
        Args:
            result: BoundaryResult.
            path: Destination filename; parent directory must exist.
        Returns:
            None."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        p=result.pca; local=p.local_points_mm; mask=result.surface_mask
        hull=result.hull_mm; closed=np.vstack([hull,hull[0]])
        fig,axs=plt.subplots(1,2,figsize=(12,6))
        for ax,sel,title in zip(axs,[np.ones(len(local),bool),mask],['Projected cloud and convex hull','Boundary outward normals']):
            ax.scatter(local[sel,0],local[sel,1],c=p.colors[sel] if p.colors is not None else 'lightgray',s=3,alpha=.6)
            ax.plot(*closed.T,c='red'); ax.scatter(0,0,c='red',marker='+',s=100,label='Point-cloud mean (PCA origin)')
            ax.scatter(*result.area_centroid_mm,c='green',marker='x',s=100,label='Hull area centroid')
            ax.legend()
            ax.set(xlabel='v1 (mm)',ylabel='v2 (mm)',title=title,aspect='equal'); ax.grid(alpha=.2)
        axs[0].scatter(*hull.T,c='red',s=12)
        axs[1].quiver(*result.edge_midpoints_mm.T,*(result.edge_normals*5).T,angles='xy',scale_units='xy',scale=1,color='blue',width=.003)
        fig.tight_layout(); fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__':
    out=Path('cloud_results'); extractor=BoundaryExtractor()
    result=extractor.extract(PCAAnalyzer().from_npz(out/'latest_cloud.npz'))
    result.save(out/'grasp_boundary.npz'); extractor.plot(result,out/'grasp_boundary.png')
    print('Surface points:',result.surface_mask.sum(),'Hull vertices:',len(result.hull_mm))
    print('Saved boundary NPZ and PNG')
