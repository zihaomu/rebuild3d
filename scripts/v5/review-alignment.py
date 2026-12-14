"""Diagnostic overlays: oriented image, disparity, jumps + silhouette, eligible support."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from rebuild3d_worker.depth_alignment import run

for key in sys.argv[1:]:
    root = Path('build/v5-depth') / key
    for size in [518, 392]:
        inference = root / f'infer-{size}'
        if not (inference/'cameras.json').is_file():
            continue
        out = root / f'review-{size}'
        report = (json.loads((out/'report.json').read_text()) if out.exists()
                  else run(root/'inputs', inference, out, 'analyze'))
        with np.load(inference/'predictions.npz') as data:
            images, masks = data['rgb'], data['masks']
        rows = []
        for i, r in enumerate(report['photos']):
            if not r['detected']:
                continue
            print(key, size, i, r['reason'], r.get('partitions'), r.get('fit'),
                  np.round(r.get('holdoutP50P90P99', []), 4), round(r.get('coverage', 0), 3), flush=True)
            if 'evidence' not in r:
                continue
            p = np.load(out/r['evidence'])
            q = p['inverse']
            low, high = np.percentile(q[q > 0], [3, 98])
            color = cv2.applyColorMap(np.clip((q-low)*255/(high-low), 0, 255).astype('u1'), cv2.COLORMAP_TURBO)
            color[q == 0] = 0
            rgb = cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR)
            edges = rgb.copy()
            edges[cv2.Canny(masks[i].astype('u1')*255, 50, 100)>0] = [0,255,0]
            edges[cv2.Canny(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), 60, 120)>0] = [0,0,255]
            accepted = rgb.copy()
            if 'accepted' in p:
                accepted[p['accepted']] = .4*accepted[p['accepted']]+[120,130,0]
            rows.append(np.hstack([rgb,color,edges,accepted]))
        if rows:
            cv2.imwrite(str(out/'review.jpg'), cv2.resize(np.vstack(rows), (1280,320*len(rows))))
