"""Offline grasp planning with optional synchronized scene/table estimation.

XYZ and transforms use camera-frame metres; local grasp geometry uses mm.
No motion, collision certification, or insertion-depth optimization is performed.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
from generate_pca import PCAAnalyzer
from grasp_boundary import BoundaryExtractor
from grasp_candidates import GraspPlanner, GraspResult
from grasp_table_plane import TablePlaneEstimator, TablePlaneResult


@dataclass
class PipelineResult(GraspResult):
    """GraspResult extended with optional table and source observation metadata.

    Attributes:
        table: Fitted dominant background plane, or None for object-only runs.
        stamp: Source timestamp (sec, nanosec), if supplied.
    """
    table: TablePlaneResult | None = None
    stamp: np.ndarray | None = None

    @property
    def grasp_heights_mm(self):
        """Return (K,) signed table distances of candidate origins in mm.

        Returns None if table estimation was not requested. These are surface
        reference heights, NOT fingertip clearances or safe insertion depths.
        """
        if self.table is None:
            return None
        centers = np.array([c.T_camera_grasp[:3, 3] for c in self.candidates]).reshape(-1, 3)
        return self.table.heights(centers) * 1000

    @property
    def object_table_tilt_deg(self):
        """Return unsigned angle between PCA and table normals, or None."""
        if self.table is None:
            return None
        cosine = abs(self.boundary.pca.normal @ self.table.normal)
        return float(np.degrees(np.arccos(np.clip(cosine, 0, 1))))


class GraspPipeline:
    """Compose PCA, boundary, grasp and optional table estimation stages."""

    def __init__(self, pca=None, boundary=None, planner=None, table_estimator=None):
        """Initialize stages; each optional argument injects a configured instance.

        Args:
            pca: PCAAnalyzer, default configuration if None.
            boundary: BoundaryExtractor, default configuration if None.
            planner: GraspPlanner, defaults to 85 mm maximum opening.
            table_estimator: TablePlaneEstimator, default configuration if None.
        """
        self.pca = pca if pca is not None else PCAAnalyzer()
        self.boundary = boundary if boundary is not None else BoundaryExtractor()
        self.planner = planner if planner is not None else GraspPlanner()
        self.table_estimator = table_estimator if table_estimator is not None else TablePlaneEstimator()

    def run(self, points, colors=None, frame_id='', *, xyz=None, P=None, mask=None, stamp=None):
        """Compute ranked grasps and optionally table geometry in memory.

        Args:
            points: (M,3) segmented XYZ, camera-frame metres.
            colors: Optional (M,3) RGB, 0–255.
            frame_id: Common source coordinate frame.
            xyz: Optional (N,3) full scene XYZ in the same frame and units.
            P: Optional (3,4) rectified optical projection matrix.
            mask: Optional (H,W) matching binary segmentation mask.
            stamp: Optional source timestamp (sec,nanosec).
        Returns:
            PipelineResult, compatible with GraspResult, with table if requested.
        Raises:
            ValueError: Partial table inputs or failed geometry estimation.
        Notes:
            Supply xyz, P and mask together, from the same observation.
            Table fitting does not alter the original grasp ranking.
            A fit is a dominant-plane hypothesis, not a verified collision model.
        """
        supplied = [v is not None for v in (xyz, P, mask)]
        if any(supplied) and not all(supplied):
            raise ValueError('Provide xyz, P and mask together for table estimation')
        table = None
        if all(supplied):
            P = np.asarray(P, dtype=float)
            mask = np.asarray(mask)
            if P.shape != (3,4) or not np.isfinite(P).all() or mask.ndim != 2 or not mask.size or not np.any(mask):
                raise ValueError('Invalid projection matrix or empty object mask')
            table = self.table_estimator.fit(xyz, points, P, mask, colors, frame_id, stamp)
        p = self.pca.fit(points, colors, frame_id)
        g = self.planner.plan(self.boundary.extract(p))
        return PipelineResult(g.boundary, g.candidates, g.counts, table, stamp)

    def from_npz(self, path, mask_path=None):
        """Read saved observation and optionally its matching mask.

        Args:
            path: SAM3 NPZ filename.
            mask_path: Matching mask PNG; None retains object-only behavior.
        Returns:
            PipelineResult.
        Notes:
            Freeze acquisition before reading. PNG and NPZ synchronization is
            the caller's responsibility; the PNG has no timestamp metadata.
        """
        with np.load(path) as d:
            kw = {}
            if mask_path is not None:
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f'Cannot read mask: {mask_path}')
                kw = dict(xyz=d['xyz'], P=d['P'], mask=mask)
            return self.run(d['object_xyz'], d['object_rgb'], str(d['frame_id'].item()),
                            stamp=d['stamp'] if 'stamp' in d else None, **kw)

    def save_diagnostics(self, result, output_dir):
        """Save plots and NPZ results in the requested directory.

        Args:
            result: PipelineResult (or legacy GraspResult).
            output_dir: Destination directory, created as needed.
        Returns:
            None. Existing generated files can be overwritten. Use a new output
            directory per run to avoid stale diagnostics.
        """
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        self.pca.plot(result.boundary.pca, out/'pca_views.png')
        self.boundary.plot(result.boundary, out/'grasp_boundary.png')
        result.boundary.save(out/'grasp_boundary.npz')
        self.planner.plot(result, out/'grasp_candidates.png')
        if result.candidates:
            result.save(out/'grasp_candidates.npz')
        else:
            print('No grasp candidates; no new candidate NPZ written.')
        if getattr(result, 'table', None) is not None:
            result.table.save(out/'grasp_table_plane.npz')
            self.table_estimator.plot(result.table, out/'grasp_table_plane.png')
            fields = dict(grasp_heights_mm=result.grasp_heights_mm,
                          object_table_tilt_deg=result.object_table_tilt_deg,
                          scores=np.array([c.score for c in result.candidates]),
                          frame_id=result.table.frame_id)
            if result.stamp is not None:
                fields['stamp'] = result.stamp
            np.savez(out/'grasp_table_metrics.npz', **fields)


def main():
    """Run offline CLI; automatically use the sibling latest_mask.png unless opted out."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='cloud_results/latest_cloud.npz')
    parser.add_argument('--output', default='cloud_results/oop_integrated')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--mask', help='Matching segmentation PNG (default: latest_mask.png beside input)')
    group.add_argument('--no-table', action='store_true', help='Run only object grasp planning')
    args = parser.parse_args()
    mask = None if args.no_table else (args.mask or Path(args.input).with_name('latest_mask.png'))
    pipeline = GraspPipeline()
    result = pipeline.from_npz(args.input, mask)
    pipeline.save_diagnostics(result, args.output)
    print(result.counts)
    if result.candidates:
        b = result.best
        print(f'Best: score={b.score:.4f}, width={b.width_mm:.2f} mm, opening={b.opening_mm:.2f} mm')
        print(b.T_camera_grasp)
    if result.table is not None:
        t = result.table
        print('\n--- Table plane (verify visually) ---')
        print('Normal:', t.normal, 'd (m):', t.d)
        print('Inliers:', t.inlier_count, 'fraction:', t.inlier_fraction)
        print('RMS (mm):', t.table_rms_m * 1000)
        print('Object heights (mm), percentiles 1/50/99:', np.percentile(t.object_heights_m, [1,50,99])*1000)
        print('Object/table tilt (deg):', result.object_table_tilt_deg)
        for i, h in enumerate(result.grasp_heights_mm, 1):
            print(f'Grasp #{i:02d}: origin height={h:.3f} mm (not fingertip clearance)')
    if not result.candidates:
        raise SystemExit('No feasible grasp candidates')


if __name__ == '__main__':
    main()
