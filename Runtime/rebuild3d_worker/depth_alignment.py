"""Register embedded maps to the *same distorted RGB* used by VGGT.

Apple's radial forward lookup samples distorted pixels for a rectified target.
The inverse lookup maps measured pixels into the rectilinear reference camera.
Only a bounded near-identity round trip is admissible. We never backproject
distorted coordinates through Apple's pinhole or replace the learned cameras.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .common import sha, write_json
from .geometry import backproject, project

POLICY = dict(version="inverse-z-v1", seed=0, block=32, folds=5,
              minPoints=512, minBlocks=4, minRange=.02, innerRadius=5,
              maxJump=.04, maxRoundTrip=.25, maxP90=.12, maxMedian=.045,
              minRank=.35, maxFoldDrift=.04, maxMatch=.045,
              maxConflict=.04, maxFraction=.25, maxVoxels=1., bandVoxels=3.,
              minCoverage=.01, minSurfaceFraction=.001, minEdgeSupport=.55,
              edgeRadius=4, edgeJump=.05, affineGain=.20, filteredFactor=.8, maxOffset=2.,
              maxRatio=4., minRatio=.2, confPercentile=25, taper=12, minCalibrationPixels=16)


class Rejected(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def resize(source, target):
    x, y = np.asarray(target, float) / source
    return np.array([[x, 0, (x-1)/2], [0, y, (y-1)/2], [0, 0, 1.]])


def transform(matrix, xy):
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def radial(xy, center, size, table):
    # The Apple calibration frame has its origin on the corner of pixel zero.
    offset = xy + .5 - center
    radius = np.linalg.norm(np.maximum(center, size - center))
    scale = np.interp(np.linalg.norm(offset, axis=-1) / radius, np.linspace(0, 1, len(table)), table)
    return xy + offset * scale[..., None]


def registration(record, t, side, detail):
    aux = record["auxiliary"]
    require(aux["photoID"] == record["id"] == t["photoID"] and
            aux["sourceSHA256"] == record["sourceSHA256"], "identityMismatch")
    require(aux["version"] == "avdepth-1" and aux["kind"] in ("disparity", "depth"), "unknownFormat")
    require(aux["quality"] == "high" and aux["accuracy"] in ("absolute", "relative")
            and type(aux["filtered"]) is bool, "unknownOrPoorQuality")
    width, height = aux["width"], aux["height"]
    require((width, height, aux["orientation"]) ==
            (record["encodedWidth"], record["encodedHeight"], record["encodedOrientation"])
            and 1 <= aux["orientation"] <= 8, "encodedFrameMismatch")
    c = aux["calibration"]
    require(c and aux.get("calibrationSHA256"), "missingCalibration")
    reference, center, k = (np.array(c[key], float) for key in ("referenceSize", "center", "K"))
    size = np.asarray(aux["size"])
    require(size.shape == (2,) and (size >= POLICY["minCalibrationPixels"]).all() and (size <= 8192).all()
            and size.prod() <= 16777216 and size.dtype.kind in "iu", "invalidDimensions")
    require(reference.shape == center.shape == (2,) and (reference > 0).all()
            and all(abs(s[0] / s[1] * height / width - 1) < .001 for s in (reference, size)),
            "unverifiedCrop")
    require(k.shape == (3, 3) and np.isfinite(k).all() and np.allclose(k[2], [0, 0, 1])
            and np.allclose(k[0, 0], k[1, 1], rtol=.02) and .2 < k[0, 0]/max(reference) < 4
            and np.max(abs(k[:2, 2]/reference-.5)) < .08 and np.max(abs(center/reference-.5)) < .08
            and np.allclose(c["extrinsic"], np.eye(3, 4), atol=1e-4) and c["pixelSizeMM"] > 0,
            "unverifiedCalibration")
    for key in ("lens", "inverseLens"):
        require(c[key] and len(c[key]) >= 2 and np.max(np.abs(c[key])) < .25, "missingOrUnsafeLens")
    model = np.array(t["encodedToModelPixels"])
    upright = np.asarray(record["encodedToUprightPixels"]).reshape(3, 3)
    work = np.array([record["workingWidth"], record["workingHeight"]])
    oriented = np.array([width, height] if aux["orientation"] < 5 else [height, width])
    resized = np.round(work * (side/max(work))).astype(int)
    pad = (side-resized)//2
    canonical = resize(work, resized)
    canonical[:2, 2] += pad
    require(np.allclose(model, canonical @ resize(oriented, work) @ upright) and
            np.array_equal(resized, t["resizedSize"]) and np.array_equal(pad, t["paddingLeftTop"]),
            "unexpectedModelCrop")
    r2m = model @ resize(reference, (width, height))
    y, x = np.indices((side, side))
    pixels = np.stack((x, y), axis=-1)
    observed = transform(np.linalg.inv(r2m), pixels)
    rectified = radial(observed, center, reference, c["inverseLens"])
    reconstructed = radial(rectified, center, reference, c["lens"])
    err = np.linalg.norm(transform(r2m, reconstructed) - pixels, axis=-1)
    physical = np.all((observed >= 0) & (observed <= reference-1), axis=-1)
    # Both maps are optical observations on this distorted plane; do not undistort just one.
    coords = transform(resize(reference, size), observed)
    detail.update(referenceToModel=r2m.tolist(), auxiliaryToModel=(model @ resize(size, (width, height))).tolist(),
                  encodedToModel=model.tolist(), referenceK=k.tolist(), maxRoundTrip=float(err[physical].max()),
                  lensPolicy="shared distorted RGB; inverseLens to rectified reference, lens back to RGB",
                  coordinateOrder="xy; integer pixel centers; no crop; padding excluded")
    return coords.astype("f"), rectified.astype("f"), physical & (err <= POLICY["maxRoundTrip"])


def read_plane(folder, aux, key, dtype):
    entry = aux[key]
    suffix = ".f32le" if key == "map" else ".u8"
    path = folder / entry["path"]
    require(entry["path"] == "auxiliary/" + aux["photoID"] + suffix and
            path.resolve().is_relative_to(folder.resolve()), "unsafePlane")
    w, h = aux["size"]
    require(path.stat().st_size == w*h*np.dtype(dtype).itemsize and sha(path) == entry["sha256"], "badPlane")
    return np.fromfile(path, dtype=dtype).reshape(h, w)


def sample_plane(plane, valid, coords):
    """Reject if any bilinear neighbour is invalid or belongs to a depth discontinuity."""
    xy = np.floor(coords).astype(int)
    inside = np.all((xy >= 0) & (xy < np.array(plane.shape[::-1])-1), axis=-1)
    x, y = np.clip(xy, 0, np.array(plane.shape[::-1])-2).transpose(2, 0, 1)
    clean = np.where(valid & np.isfinite(plane) & (plane > 0), plane, 0)
    values = np.stack([clean[y+j, x+i] for j in range(2) for i in range(2)])
    low = values.min(axis=0)
    valid = inside & (low > 0) & (values.max(axis=0) <= (1 + POLICY["maxJump"])*low)
    return np.where(valid, cv2.remap(clean, coords, None, cv2.INTER_LINEAR), 0), valid


def consensus(index, data, keep):
    """Count independent near surfaces; a closer observation occludes, a farther one conflicts."""
    z, intr, ext = data["depth"], data["intrinsics"], data["extrinsics"]
    points = backproject(z[index], intr[index], ext[index])[keep]
    agree = np.zeros(len(points), int)
    conflict = np.zeros_like(agree)
    for j in range(len(z)):
        if index == j:
            continue
        xy, d = project(points, ext[j], intr[j])
        x, y = np.rint(xy).astype(int).T
        visible = (d > 0) & (x > 0) & (x < z.shape[2]-1) & (y > 0) & (y < z.shape[1]-1)
        x, y = np.clip(x, 0, z.shape[2]-1), np.clip(y, 0, z.shape[1]-1)
        observed = z[j, y, x]
        active = visible & data["masks"][j, y, x] & (data["confidence"][j, y, x] > 1)
        agree += active & (np.abs(observed-d) <= POLICY["maxConflict"]*d)
        conflict += active & (observed > d*(1+POLICY["maxConflict"]))
    score = np.zeros_like(z[index], dtype="f")
    score[keep] = np.where(conflict == 0, np.minimum(1., agree/2), 0.)
    return score


def fit(x, y, affine):
    slope = np.median(y/x)
    offset = 0.
    if affine:
        for _ in range(5):
            u, v = x.mean(), y.mean()
            var = np.mean((x-u)**2)
            if var < 1e-14:
                return 0., 0.
            slope = np.mean((x-u)*(y-v))/var
            offset = v-slope*u
            error = np.abs(slope*x+offset-y)
            good = error <= max(3*np.median(error), .005*np.median(y))
            x, y = x[good], y[good]
    return float(slope), float(offset)


def align(q, depth, keep, detail):
    from scipy.stats import spearmanr
    cfg = POLICY
    row, col = np.nonzero(keep)
    tiles = np.stack((row//cfg["block"], col//cfg["block"]), axis=1)
    fold = (tiles[:, 0]+2*tiles[:, 1]) % cfg["folds"]
    train, select, test = fold >= 2, fold == 1, fold == 0
    x, y = q[keep].astype(float), 1./depth[keep].astype(float)
    detail["partitions"] = counts = {}
    for name, group in [("train", train), ("select", select), ("holdout", test)]:
        n = len(np.unique(tiles[group], axis=0))
        counts[name] = [int(group.sum()), n]
        require(n >= cfg["minBlocks"] and group.sum() >= cfg["minPoints"], "insufficientSpatialSupport")
    require(all(np.ptp(np.percentile(v, [5, 95])) / np.median(v) >= cfg["minRange"]
                for v in (x[train], y[train])), "degenerateRange")
    rank = float(spearmanr(x[train], y[train]).statistic)
    detail["rank"] = rank
    require(rank >= cfg["minRank"], "inconsistentShape")
    scale = fit(x[train], y[train], False)
    affine = fit(x[train], y[train], True)

    def residual(pair, group):
        return np.percentile(np.abs((pair[0]*x[group]+pair[1])/y[group]-1), [50, 90, 99]).tolist()

    a, b = affine
    alternative = (cfg["minRatio"]*scale[0] <= a <= cfg["maxRatio"]*scale[0]
                   and abs(b) < cfg["maxOffset"]*np.median(y[train])
                   and np.min(a*x[train]+b) > 0)
    choose = alternative and residual(affine, select)[0] < (1-cfg["affineGain"])*residual(scale, select)[0]
    pair = affine if choose else scale
    a, b = pair
    drift = []
    for k in (2, 3, 4):
        group = train & (fold != k)
        u, v = fit(x[group], y[group], choose)
        drift.append(float(np.percentile(np.abs(((a-u)*x[test]+b-v)/y[test]), 90)))
    result = residual(pair, test)
    detail.update(scale=scale, affine=affine, scaleSelection=residual(scale, select),
                  affineSelection=residual(affine, select), fit="affine" if choose else "scale",
                  coefficients=pair, holdoutP50P90P99=result, foldDrift=drift)
    require(max(drift) <= cfg["maxFoldDrift"], "unstableScale")
    require(result[0] <= cfg["maxMedian"] and result[1] <= cfg["maxP90"], "inconsistentHoldout")
    return a*q+b


def analyze(folder, record, t, i, data, detail, planes):
    aux = record["auxiliary"]
    z = data["depth"][i]
    coords, rectified, physical = registration(record, t, len(z), detail)
    raw = read_plane(folder, aux, "map", "<f4")
    mask = read_plane(folder, aux, "valid", "u1") == 1
    q, valid = sample_plane(raw, mask, coords)
    valid &= physical
    if aux["kind"] == "depth":
        q = np.divide(1., q, where=valid, out=np.zeros_like(q))
    q[~valid] = 0
    planes.update(inverse=q, valid=valid, rectifiedReference=rectified, modelToAuxiliary=coords)
    foreground = data["masks"][i]
    dist = cv2.distanceTransform(foreground.astype("u1"), cv2.DIST_L2, 5)
    conf = data["confidence"][i]
    kernel = np.ones((3, 3), np.uint8)
    # A matching aspect ratio alone cannot rule out a crop. Require optical evidence too.
    boundary = foreground & (cv2.erode(foreground.astype("u1"), kernel) == 0)
    jump = (cv2.dilate(q, kernel)-cv2.erode(q, kernel) > POLICY["edgeJump"]*q) & valid
    require(boundary.any() and jump.any(), "noRegistrationFeatures")
    distances = cv2.distanceTransform((~jump).astype("u1"), cv2.DIST_L2, 5)[boundary]
    detail.update(edgeSupport=float(np.mean(distances <= POLICY["edgeRadius"])),
                  boundaryDistanceP50P90=np.percentile(distances, [50, 90]).tolist())
    require(detail["edgeSupport"] >= POLICY["minEdgeSupport"], "misregisteredBoundary")
    smooth = (cv2.dilate(q, kernel)-cv2.erode(q, kernel) < POLICY["maxJump"]*q)
    smooth &= (cv2.dilate(z, kernel)-cv2.erode(z, kernel) < POLICY["maxJump"]*z)
    inside = (dist > POLICY["innerRadius"]) & valid & smooth & np.isfinite(z) & (z > 0) & (conf > 1)
    detail.update(validPixels=int(valid.sum()), foregroundPixels=int(foreground.sum()), interiorPixels=int(inside.sum()))
    require(inside.any(), "noValidInterior")
    support = consensus(i, data, inside)
    reliable = inside & (support > 0) & (conf >= np.percentile(conf[inside], POLICY["confPercentile"]))
    planes.update(fitSupport=reliable)
    aligned = align(q, z, reliable, detail)
    residual = np.abs(z*aligned-1)
    use = inside & (support > 0) & (aligned > 0) & (residual < POLICY["maxMatch"])
    use = cv2.erode(use.astype("u1"), kernel).astype(bool)
    require(use.sum() >= max(POLICY["minPoints"], POLICY["minCoverage"]*foreground.sum()), "smallOverlap")
    factor = POLICY["filteredFactor"] if aux["filtered"] else 1.
    stability = 1 - .5*max(detail["foldDrift"])/POLICY["maxFoldDrift"]
    weight = (factor*stability*POLICY["maxFraction"]*support*np.clip(dist/POLICY["taper"], 0, 1) *
              np.clip(1-residual/POLICY["maxMatch"], 0, 1))
    planes["weight"] = np.where(use, weight, 0).astype("f")
    planes["alignedZ"] = np.divide(1., aligned, out=np.zeros_like(z), where=use)
    planes["accepted"] = use
    detail.update(acceptedPixels=int(use.sum()), meanWeight=float(weight[use].mean()),
                  coverage=float(use.sum()/foreground.sum()), status="eligible", reason="passed")


def run(inputs, inference, output, mode):
    output.mkdir(parents=True, exist_ok=False)
    records = json.loads((inputs/"dataset.json").read_text())["records"]
    transforms = json.loads((inference/"pixel-transforms.json").read_text())
    data = None
    report = dict(mode=mode, policy=POLICY, photos=[], relativeScale=True)
    for i, (record, t) in enumerate(zip(records, transforms, strict=True)):
        aux = record.get("auxiliary", {})
        row = dict(photoID=record["id"], sourceSHA256=record["sourceSHA256"],
                   detected=bool(aux.get("found")), status=aux.get("status", "unknown"),
                   reason=aux.get("reason", "legacyInput"), acceptedPixels=0)
        report["photos"].append(row)
        if mode == "off" or row["status"] != "readable":
            if mode == "off" and row["detected"]:
                row.update(status="disabled", reason="control")
            continue
        if data is None:
            with np.load(inference/"predictions.npz") as p:
                data = {k: p[k] for k in ("depth", "confidence", "masks", "extrinsics", "intrinsics")}
            report["modelSize"] = int(data["depth"].shape[-1])
        planes = {}
        try:
            analyze(inputs, record, t, i, data, row, planes)
        except (Rejected, FileNotFoundError, KeyError, TypeError, ValueError, IndexError) as exc:
            row.update(status="rejected", reason=str(exc) if isinstance(exc, Rejected) else "invalidPayload")
        if planes:
            target = output/f"{i}.npz"
            np.savez_compressed(target, **planes)
            row.update(evidence=target.name, sha256=sha(target))
    write_json(output/"report.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("inputs", "inference", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--mode", choices=("off", "analyze", "fuse"), default="analyze")
    a = p.parse_args()
    run(a.inputs, a.inference, a.output, a.mode)
