"""Compare paired runs. Keep UI latency distinct from fresh backend timings."""
import argparse
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from freeze import OUT, ROOT, BASE
from review import compare


def load(path):
    return json.loads(path.read_text())


def draw_contour(loops):
    ref = np.zeros((518,518),'u1')
    for i, loop in enumerate(loops):
        points = np.array([list(map(int,pt.split(','))) for pt in loop.split()],np.int32)
        cv2.fillPoly(ref,[points],int(i==0))
    return ref.astype(bool)


def assess(folder, key, contours):
    views = load(folder/'review/review.json')['views']
    scores = []
    for index, loops in contours[key].items():
        projection = cv2.imread(str(folder/f'review/{index}-mask.png'),0)>0
        scores.append(compare(projection, draw_contour(loops)))
    return dict(iou=[v['iou'] for v in views], manual=scores,
                meanManualDistance=float(np.mean([v['meanSymmetricPixels'] for v in scores])),
                meanVisionDistance=float(np.mean([v['meanSymmetricPixels'] for v in views])))


def sheet(root, key):
    n = len(load(root/f'{key}-off-1/review/review.json')['views'])
    for kind, count, columns in [('photos',n,2),('table',12,3)]:
        rows = []
        for i in range(count):
            index = i if kind=='photos' else i+n
            tiles=[]
            for appearance in ['color','clay']:
                for mode in ['off','fuse']:
                    image = cv2.imread(str(root/f'{key}-{mode}-1/review/{index}-{appearance}.png'))
                    tile = cv2.resize(image,(166,166),interpolation=cv2.INTER_AREA)
                    cv2.putText(tile,str(i)+' '+mode,(4,14),0,.38,(232,232,232),1,cv2.LINE_AA)
                    tiles.append(tile)
            rows.append(np.hstack(tiles))
        while len(rows)%columns:
            rows.append(np.zeros_like(rows[0]))
        cv2.imwrite(str(root/f'{key}-{kind}.jpg'),np.vstack(
            [np.hstack(rows[i:i+columns]) for i in range(0,len(rows),columns)]),[cv2.IMWRITE_JPEG_QUALITY,96])


def read_sample(path):
    b = load(path/'benchmark.json')
    q = load(path/'quality.json')
    swap = [json.loads(line)['swapUsedBytes'] for line in (path/'process-resources.jsonl').read_text().splitlines()]
    return dict(label=path.name, runtime=q['runtime'], seconds=b['elapsedSeconds'],
                stages={e['stage']: e['stageElapsedSeconds'] for e in b['stageEvents'] if e['event']=='stage-completed'},
                peak=b['sampledPeakTreePhysicalFootprintBytes'], missing=b['incompleteFootprintSamples'],
                swap=[swap[0],max(swap),swap[-1]], reused=b['reusedStageCount'], texels=q['texels'],
                mixed=q['depth'].get('areaFraction',0.), used=q['depth'].get('used',0))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('keys',nargs='+')
    p.add_argument('--gallery',action='store_true')
    args=p.parse_args()
    root=OUT/'measurements'
    contours=load(ROOT/'scripts/v5/contours.json')
    for key in args.keys:
        result={}
        for mode in ['off','fuse']:
            folders=sorted(path.parent for path in root.glob(f'{key}-{mode}-*/retained.json')
                           if int(path.parent.name.split('-')[-1]) <= (3 if key in ('A','B') else 1))
            if not folders:
                continue
            observations=[read_sample(path) for path in folders]
            result[mode]=dict(samples=observations, medianSeconds=median(o['seconds'] for o in observations),
                              medianPhysical=median(o['peak'] for o in observations if o['peak']),
                              identicalMesh=all(load(folders[0]/'quality.json')['hashes']['bundle/geometry.npz'] ==
                                                load(f/'quality.json')['hashes']['bundle/geometry.npz'] for f in folders))
            if key in contours and (folders[0]/'review').exists():
                result[mode].update(assess(folders[0],key,contours))
        if len(result)<2:
            continue
        off, on=result['off'],result['fuse']
        diff=dict(time=on['medianSeconds']/off['medianSeconds']-1, physical=on['medianPhysical']/off['medianPhysical']-1,
                  peak=max(s['peak'] for s in on['samples'])/max(s['peak'] for s in off['samples'])-1,
                  texels=on['samples'][0]['texels']-off['samples'][0]['texels'])
        if 'iou' in off:
            diff.update(minIouDelta=float(np.min(np.subtract(on['iou'],off['iou']))),
                        shapeImprovement=1-on['meanManualDistance']/off['meanManualDistance'])
            if args.gallery:
                sheet(root,key)
        result.update(delta=diff)
        print(key, diff)
        (root/f'{key}-summary.json').write_text(json.dumps(result,indent=2)+'\n')
