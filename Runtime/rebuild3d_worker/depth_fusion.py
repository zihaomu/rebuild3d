"""Bounded corrections to existing per-view TSDF observations. No extra votes."""
import json

import numpy as np
from scipy.ndimage import map_coordinates

from .common import sha
from .depth_alignment import POLICY


class DepthConstraints:
    def __init__(self, directory, transforms, size, dims):
        self.maps = {}
        self.report = None
        self.dims = tuple(dims)
        if directory is None:
            return
        report = self.report = json.loads((directory/"report.json").read_text())
        if report["policy"] != POLICY or report.get("modelSize", size) != size:
            raise ValueError("Stale alignment configuration")
        for i, (row, t) in enumerate(zip(report["photos"], transforms, strict=True)):
            if t["photoID"] != row["photoID"]:
                raise ValueError("Mismatched photo")
            if report["mode"] != "fuse" or row["status"] != "eligible":
                continue
            path = directory/f"{i}.npz"
            if sha(path) != row["sha256"]:
                raise ValueError("Alignment checkpoint changed")
            with np.load(path) as p:
                weights, z = p["weight"], p["alignedZ"]
                if (weights.shape != (size, size) or z.shape != weights.shape or
                        not np.isfinite(weights).all() or not np.isfinite(z).all() or
                        not np.all((weights >= 0) & (weights <= POLICY["maxFraction"])) or
                        np.any((weights > 0) & (z <= 0))):
                    raise ValueError("Invalid auxiliary constraint")
                self.maps[i] = weights, z
        if self.maps:
            self.delta = np.zeros(np.prod(dims), dtype="f")
            self.views = np.zeros(len(self.delta), dtype=np.uint16)

    def apply(self, i, sl, xy, observed, difference, certainty, spacing):
        if i not in self.maps:
            return
        limit = POLICY["maxVoxels"] * spacing
        weight, z = self.maps[i]
        indices = np.flatnonzero((certainty > 0) & (abs(difference) < POLICY["bandVoxels"]*spacing))
        # Nearest neighbour never interpolates through invalid or rejected pixels.
        x, y = np.rint(xy[indices]).astype(int).T
        change = weight[y, x]*np.clip(z[y, x]-observed[indices], -limit, limit)
        self.delta[sl][indices] += change * certainty[indices]
        self.views[sl][indices[change != 0]] |= np.uint16(1 << i)

    def correct(self, field, weight, near, hull):
        if not self.maps:
            return field
        denom = weight if near is None else np.where(near[1] >= 2, near[0], weight)
        # Never displace a surface created by the silhouette or the unobserved interior.
        candidate = np.where((field > hull) & (denom > 0),
                             np.maximum(field+self.delta/np.maximum(denom, 1e-6), hull), field)
        self.views[candidate == field] = 0
        self.views = self.views.reshape(self.dims)
        self.views[[0,-1],:,:] = self.views[:,[0,-1],:] = self.views[:,:,[0,-1]] = 0
        del self.delta
        return candidate

    def surface(self, mesh, origin, spacing, support, completion):
        if self.report is None:
            return None, {}
        rows = self.report["photos"]
        mixed = np.zeros_like(support)
        area = mesh.area_faces
        total = max(float(area.sum()), 1e-12)
        if self.maps:
            # Conservative footprint: a modified grid corner adjacent to the
            # final triangle centroid AND consistent support at all vertices.
            coords = ((mesh.triangles_center-origin)/spacing).T
            for i in self.maps:
                active = ((self.views >> i) & 1).astype("f")
                local = map_coordinates(active, coords, order=1, prefilter=False)
                mixed[:, i] = (local > 0) & support[:, i] & ~completion
                row = rows[i]
                row.update(affectedVoxels=int(active.sum()), mixedFaces=int(mixed[:, i].sum()),
                           areaFraction=float(area[mixed[:, i]].sum()/total))
                if row["mixedFaces"]:
                    row.update(status="accepted", reason="boundedMixedSurface")
                else:
                    row.update(status="rejected", reason="noRetainedSurface")
        any_view = mixed.any(axis=1)
        summary = dict(mode=self.report["mode"], version=POLICY["version"],
                       detected=sum(r["detected"] for r in rows),
                       used=sum(r["status"] == "accepted" for r in rows),
                       areaFraction=float(area[any_view].sum()/total), mixedFaces=int(any_view.sum()),
                       relativeScale=True, photos=rows)
        return summary, ({"auxiliaryPhotoIndices": mixed} if self.maps else {})
