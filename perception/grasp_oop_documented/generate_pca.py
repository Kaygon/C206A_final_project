"""Principal-component analysis of a segmented object cloud.

Input: finite XYZ samples (N, 3) in camera-frame metres, optional RGB
(N, 3) in 0–255, and frame name. Output: PCAResult and optional PNG.
PCA estimates observed geometry, not physical thickness or mass center."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class PCAResult:
    """Container for PCA geometry.
    
    Attributes:
        centroid: (3,) mean position in camera-frame metres.
        axes: (3, 3) orthonormal principal axes as columns, descending variance.
        eigenvalues: (3,) variances in m².
        local_points_mm: (N, 3) centered coordinates in the PCA frame, mm.
        colors: Optional (N, 3) RGB normalized to [0, 1].
        frame_id: Name of the original camera coordinate frame."""
    centroid: np.ndarray
    axes: np.ndarray
    eigenvalues: np.ndarray
    local_points_mm: np.ndarray
    colors: np.ndarray | None = None
    frame_id: str = ''

    def to_camera(self, local_mm):
        """Convert local PCA coordinates back to the original camera frame.
        
        Args:
            local_mm: Shape (3,) or (..., 3), PCA coordinates in mm.
        Returns:
            ndarray of matching shape, camera-frame XYZ in metres."""
        return np.asarray(local_mm) / 1000 @ self.axes.T + self.centroid

    @property
    def normal(self):
        """Return the (3,) unit minor principal axis, oriented toward the camera."""
        return self.axes[:, 2]

    @property
    def dimensions_mm(self):
        """Return (3,) full axis-aligned extents in PCA coordinates, in mm.
        
        These are extrema of observed points, not robust dimensions or true thickness."""
        return np.ptp(self.local_points_mm, axis=0)

class PCAAnalyzer:
    """Compute PCA from an object point cloud, independently of ROS or files."""
    def fit(self, points, colors=None, frame_id=''):
        """Filter invalid samples and construct a right-handed PCA basis.
        
        Args:
            points: (N, 3) camera-frame XYZ in metres.
            colors: Optional matching (N, 3) RGB values in 0–255.
            frame_id: Original coordinate frame name.
        Returns:
            PCAResult containing finite points in local mm coordinates, axes and colors.
        Raises:
            ValueError: Invalid shapes, fewer than three finite points or degenerate geometry.
        Notes:
            The minor axis is oriented toward the camera origin; the sign of
            in-plane axes is not a persistent object heading."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('points must be N x 3')
        valid = np.isfinite(points).all(axis=1)
        if colors is not None:
            colors = np.asarray(colors)
            if colors.shape != points.shape:
                raise ValueError('colors must match points shape')
            colors = colors[valid].astype(float) / 255.0
        points = points[valid]
        if len(points) < 3:
            raise ValueError('At least three finite points required')
        centroid = points.mean(axis=0)
        centered = points - centroid
        values, axes = np.linalg.eigh(centered.T @ centered / len(points))
        values, axes = values[::-1], axes[:, ::-1].copy()
        if values[1] <= 1e-15:
            raise ValueError('Point set is degenerate')
        if axes[:, 2] @ (-centroid) < 0:
            axes[:, 2] *= -1
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        return PCAResult(centroid, axes, values, centered @ axes * 1000, colors, frame_id)

    def from_npz(self, path):
        """Load object_xyz, object_rgb and frame_id from a SAM3 NPZ and return PCAResult.
        
        Args:
            path: Input NPZ filename or Path."""
        with np.load(path) as d:
            return self.fit(d['object_xyz'], d['object_rgb'], str(d['frame_id'].item()))

    @staticmethod
    def plot(result, path):
        """Save three orthogonal PCA scatter plots to a PNG file.
        
        Args:
            result: PCAResult from fit().
            path: Output filename; parent directory must exist.
        Returns:
            None. Writes a figure using a noninteractive backend."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(16, 5))
        local = result.local_points_mm
        for ax, (i, j, title) in zip(axs, [(0,1,'Top view'),(0,2,'Longitudinal side view'),(1,2,'Transverse side view')]):
            ax.scatter(local[:,i], local[:,j], c=result.colors if result.colors is not None else 'gray', s=2)
            ax.axhline(0, ls='--', lw=.8); ax.axvline(0, ls='--', lw=.8)
            ax.scatter(0,0,marker='+',s=100,c='red')
            ax.set(xlabel=f'v{i+1} (mm)',ylabel=f'v{j+1} (mm)',title=title,aspect='equal'); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    out = Path('cloud_results')
    analyzer = PCAAnalyzer()
    result = analyzer.from_npz(out/'latest_cloud.npz')
    analyzer.plot(result,out/'pca_views.png')
    print('Centroid (mm):',result.centroid*1000)
    print('OBB dimensions (mm):',result.dimensions_mm)
    print('Normal RMS (mm):',np.sqrt(max(0,result.eigenvalues[2]))*1000)
    print('Saved:',out/'pca_views.png')
