"""Generate and rank geometry-only planar parallel-jaw grasp candidates.

Input: BoundaryResult. Output: GraspResult with candidate contacts, opening
widths, heuristic scores and camera-frame transformations.
Local lengths are mm; homogeneous transform translations are metres.
No robot commands, collision checking or verified force closure."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from grasp_boundary import BoundaryResult

@dataclass
class GraspCandidate:
    """One preliminary geometric grasp hypothesis.
    
    Attributes:
        contacts_mm: (2, 2) planar contact coordinates, mm.
        normals: (2, 2) inferred outward unit boundary normals.
        center_mm: (2,) midpoint in PCA coordinates, mm.
        direction: (2,) unit closing axis from first to second contact.
        width_mm: Contact separation.
        opening_mm: Conservative symmetric opening including clearance.
        score: Dimensionless heuristic ranking score, not a probability.
        T_camera_grasp: (4, 4) grasp-to-camera transform, translation in metres.
            Grasp axes are x=closing, y=lateral, z=approach; not a TCP pose."""
    contacts_mm: np.ndarray
    normals: np.ndarray
    center_mm: np.ndarray
    direction: np.ndarray
    width_mm: float
    opening_mm: float
    score: float
    T_camera_grasp: np.ndarray

@dataclass
class GraspResult:
    """Store the source boundary, ranked diverse candidates and search statistics.
    
    Attributes:
        boundary: Input BoundaryResult.
        candidates: List of GraspCandidate, highest score first; may be empty.
        counts: Numbers of samples, pairs and successive feasibility passes."""
    boundary: BoundaryResult
    candidates: list[GraspCandidate]
    counts: dict

    @property
    def best(self):
        """Return the highest-ranked GraspCandidate; raise ValueError if empty."""
        if not self.candidates: raise ValueError('No feasible grasp candidates')
        return self.candidates[0]

    def save(self,path):
        """Serialize selected contacts, widths, scores and transforms to NPZ.
        
        Args:
            path: Destination filename or Path.
        Returns:
            None.
        Raises:
            ValueError: No candidates available."""
        c=self.candidates; best=self.best; T=best.T_camera_grasp
        np.savez(path,contact_pairs_mm=np.array([x.contacts_mm for x in c]),
                 centers_mm=np.array([x.center_mm for x in c]),directions=np.array([x.direction for x in c]),
                 widths_mm=np.array([x.width_mm for x in c]),openings_mm=np.array([x.opening_mm for x in c]),
                 scores=np.array([x.score for x in c]),best_center_camera=T[:3,3],best_closing_camera=T[:3,0],
                 best_approach_camera=T[:3,2],T_camera_grasp=T,transforms=np.array([x.T_camera_grasp for x in c]),
                 frame_id=self.boundary.pca.frame_id,area_centroid_mm=self.boundary.area_centroid_mm)

class GraspPlanner:
    """Search sampled boundary pairs under opening and friction-cone constraints.
    
    Uses a weighted alignment, centrality and opening-capacity score. The
    85 mm limit is a hardware input; remaining model parameters are provisional."""
    def __init__(self,max_width_mm=85.,clearance_mm=2.5,min_width_mm=5.,sample_interval_mm=1.,mu=.3,center_sigma_mm=20.,top_k=10,center_separation_mm=5.,angle_separation_deg=10.):
        """Configure the geometric search.
        
        Args:
            max_width_mm: Maximum jaw opening, default 85 mm.
            clearance_mm: Extra opening on each side, mm.
            min_width_mm: Minimum contact separation, mm.
            sample_interval_mm: Approximate boundary sampling interval, mm.
            mu: Assumed friction coefficient, dimensionless.
            center_sigma_mm: Gaussian centrality score length scale, mm.
            top_k: Maximum number of diverse selected candidates.
            center_separation_mm: Center-distance threshold for duplicate pruning.
            angle_separation_deg: Closing-axis angular threshold for duplicate pruning.
        Raises:
            ValueError: Invalid configuration."""
        if min(max_width_mm,min_width_mm,sample_interval_mm,center_sigma_mm,top_k)<=0 or min(clearance_mm,mu,center_separation_mm,angle_separation_deg)<0 or min_width_mm+2*clearance_mm>max_width_mm:
            raise ValueError('Invalid grasp configuration')
        self.max_width_mm=max_width_mm; self.clearance_mm=clearance_mm; self.min_width_mm=min_width_mm
        self.sample_interval_mm=sample_interval_mm; self.mu=mu; self.center_sigma_mm=center_sigma_mm
        self.top_k=top_k; self.center_separation_mm=center_separation_mm; self.angle_separation_deg=angle_separation_deg

    def sample_boundary(self,hull):
        """Sample each hull edge at approximately uniform spacing.
        
        Args:
            hull: (H, 2) counterclockwise vertices in mm.
        Returns:
            Tuple (samples, normals), both (S, 2); samples in mm and normals unitless."""
        samples=[]; normals=[]
        for a,b in zip(hull,np.roll(hull,-1,axis=0)):
            e=b-a; length=np.linalg.norm(e)
            if length<1e-8: continue
            count=max(1,int(np.ceil(length/self.sample_interval_mm)))
            normal=np.array([e[1],-e[0]])/length
            for k in range(count):
                samples.append(a+(k+.5)/count*e); normals.append(normal)
        return np.asarray(samples),np.asarray(normals)

    @staticmethod
    def grasp_transform(boundary,center,direction):
        """Construct a preliminary grasp frame at the estimated top surface.
        
        Args:
            boundary: BoundaryResult containing PCA-to-camera mapping.
            center: (2,) local grasp center in mm.
            direction: (2,) unit closing direction in PCA plane.
        Returns:
            (4, 4) transform mapping grasp coordinates in metres to camera metres.
        Notes:
            Approach is negative PCA normal. No insertion depth or TCP offset is applied."""
        p=boundary.pca
        T=np.eye(4); T[:3,3]=p.to_camera([*center,boundary.plane_center_mm])
        closing=p.axes @ np.r_[direction,0.]; approach=-p.normal
        T[:3,:3]=np.column_stack([closing,np.cross(approach,closing),approach])
        return T

    def plan(self,boundary):
        """Enumerate, filter, score and diversify opposing contact pairs.
        
        Args:
            boundary: BoundaryResult with counterclockwise convex hull.
        Returns:
            GraspResult, possibly with no candidates.
        Notes:
            Checks contact separation, assumed antipodal friction cones and full-hull
            symmetric opening. Scores weight alignment (0.55), centrality (0.30)
            and opening reserve (0.15). Centrality is measured from the area
            centroid of the filled convex hull, not from the PCA origin.
            No actual finger or scene collision checks."""
        hull=boundary.hull_mm; area_center=boundary.area_centroid_mm
        samples,normals=self.sample_boundary(hull)
        limit=1/np.sqrt(1+self.mu**2); candidates=[]
        counts=dict(samples=len(samples),pairs=0,width=0,antipodal=0,opening=0)
        for i in range(len(samples)):
            for j in range(i+1,len(samples)):
                counts['pairs']+=1
                p1,p2=samples[i],samples[j]; n1,n2=normals[i],normals[j]
                delta=p2-p1; w=np.linalg.norm(delta)
                if w<self.min_width_mm or w+2*self.clearance_mm>self.max_width_mm: continue
                counts['width']+=1; g=delta/w; a1=-n1@g; a2=n2@g
                if min(a1,a2)<limit: continue
                counts['antipodal']+=1; center=(p1+p2)/2
                opening=2*(np.max(np.abs((hull-center)@g))+self.clearance_mm)
                if opening>self.max_width_mm: continue
                counts['opening']+=1
                center_error=center-area_center
                score=.55*(a1+a2)/2+.30*np.exp(-(center_error@center_error)/(2*self.center_sigma_mm**2))+.15*(1-opening/self.max_width_mm)
                candidates.append((float(score),i,j,center,g,w,opening))
        candidates.sort(key=lambda x:x[0],reverse=True); selected=[]
        for score,i,j,center,g,w,opening in candidates:
            if any(np.linalg.norm(center-x.center_mm)<self.center_separation_mm and np.degrees(np.arccos(np.clip(abs(g@x.direction),0,1)))<self.angle_separation_deg for x in selected): continue
            selected.append(GraspCandidate(samples[[i,j]],normals[[i,j]],center,g,float(w),float(opening),score,self.grasp_transform(boundary,center,g)))
            if len(selected)>=self.top_k: break
        return GraspResult(boundary,selected,counts)

    @staticmethod
    def plot(result,path):
        """Save ranked candidate and best-grasp plots.
        
        Args:
            result: GraspResult, including empty results.
            path: Output PNG filename.
        Returns:
            None. Drawn fingers are illustrative 18 by 5 mm rectangles, not URDF geometry."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        local=result.boundary.pca.local_points_mm; hull=result.boundary.hull_mm; closed=np.vstack([hull,hull[0]])
        fig,axs=plt.subplots(1,2,figsize=(14,7))
        for ax in axs:
            ax.scatter(*local[:,:2].T,c='lightgray',s=2,alpha=.6); ax.plot(*closed.T,c='black')
            ax.scatter(0,0,marker='+',c='red',s=100,label='Point-cloud mean (PCA origin)')
            ax.scatter(*result.boundary.area_centroid_mm,marker='x',c='green',s=100,label='Hull area centroid')
            ax.legend()
            ax.set(xlabel='v1 (mm)',ylabel='v2 (mm)',aspect='equal'); ax.grid(alpha=.2)
        for rank,c in enumerate(result.candidates,1):
            color=plt.cm.viridis((rank-1)/max(len(result.candidates)-1,1)); axs[0].plot(*c.contacts_mm.T,c=color); axs[0].scatter(*c.contacts_mm.T,c=[color],s=18); axs[0].text(*c.center_mm,str(rank),color=color)
        axs[0].set_title('Ranked grasp candidates')
        if result.candidates:
            c=result.best; ax=axs[1]; ax.plot(*c.contacts_mm.T,c='green',lw=2.5); ax.scatter(*c.contacts_mm.T,c='green',s=60); ax.scatter(*c.center_mm,c='blue',s=50)
            ax.quiver(*c.contacts_mm.T,*(c.normals*8).T,angles='xy',scale_units='xy',scale=1,color='blue')
            g=c.direction; t=np.array([-g[1],g[0]])
            for sign in [-1,1]:
                inner=c.center_mm+sign*g*c.opening_mm/2; outer=inner+sign*g*5
                corners=np.array([inner-t*9,inner+t*9,outer+t*9,outer-t*9]); ax.fill(*corners.T,color='orange',alpha=.55)
            ax.set_title(f'Best grasp | Score: {c.score:.3f}\nContact width: {c.width_mm:.2f} mm | Opening: {c.opening_mm:.2f} mm')
        else: axs[1].set_title('No feasible candidate')
        fig.tight_layout(); fig.savefig(path,dpi=200,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__':
    out=Path('cloud_results'); planner=GraspPlanner(); result=planner.plan(BoundaryResult.load(out/'grasp_boundary.npz'))
    print(result.counts); planner.plot(result,out/'grasp_candidates.png')
    if not result.candidates: raise SystemExit('No feasible grasp candidates')
    result.save(out/'grasp_candidates.npz')
    for i,c in enumerate(result.candidates,1): print(f'#{i:02d} Score {c.score:.4f} Width {c.width_mm:.2f} mm Opening {c.opening_mm:.2f} mm')
    print('Candidate transform (not TCP):\n',result.best.T_camera_grasp)
