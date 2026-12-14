"""Fresh, interleaved v5 worker measurements. No inference or texture cache reuse."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from freeze import ROOT, OUT
sys.path.insert(0, str(ROOT/'scripts/v4'))
import benchmark as bench
import storage_budget

storage_budget.guard_entry(768)
p = argparse.ArgumentParser()
p.add_argument('runtime', type=Path)
p.add_argument('--reject-calibration',action='store_true',help='quality-only intentional metadata fault')
p.add_argument('--withhold-first', action='store_true', help='quality-only run, never use for performance')
p.add_argument('label', nargs='+', help='e.g. A-off-1 B-fuse-1')
args = p.parse_args()
runtime = args.runtime.resolve()
base = OUT/'measurements'
base.mkdir(exist_ok=True)
for label in args.label:
    key, mode, n = label.split('-')
    assert key.isalnum() and mode in ('fuse','off','analyze') and n.isdigit()
    folder = base/label
    job = folder/'job'
    assert not folder.exists()
    storage_budget.check(768)
    manifest = base/(label+'.json')
    photos = json.loads((OUT/key/'photos.json').read_text())
    native = runtime/'rebuild3d-native-worker'
    if args.withhold_first or args.reject_calibration:
        wrapper = base/(label+'-ablation')
        wrapper.mkdir()
        bench.save(wrapper/'withhold.json', dict(native=str(native), excluded=[0] if args.withhold_first else [], rejectCalibration=args.reject_calibration))
        native = wrapper/'prepare'
        src = (ROOT/'scripts/v5/withhold.py').read_text().partition('\n')[2]
        native.write_text('#!/usr/bin/python3\n'+src)
        native.chmod(0o755)
    bench.save(manifest, dict(formatVersion=1, photos=photos, runtime=dict(
        nativeWorker=str(native), rasterLibrary=str(runtime/'worker/rebuild3d_worker/raster.dylib'),
        vggtRepository=str(runtime/'vggt'), weights=str(runtime/'models/vggt-1b.safetensors')),
        parameters=dict(memoryGiB=10.5, volumeResolution=256, textureSize=4096, modelSize=518, embeddedDepthMode=mode)))
    print('Starting', label, flush=True)
    code = bench.run(SimpleNamespace(output=folder, manifest=manifest, label=label,
                                    python=runtime/'python/bin/python3.12', worker_root=runtime/'worker'))
    if code:
        raise SystemExit(code)
    import hashlib
    import numpy as np
    stats = json.loads((folder/'benchmark.json').read_text())
    assert stats['reusedStageCount'] == 0
    metrics = {'rejectCalibration':args.reject_calibration,'withholdFirst':args.withhold_first, 'runtime': bench.sha(runtime/'runtime.json'), 'hashes': {}}
    for name in ['inference/predictions.npz','bundle/geometry.npz','bundle/geometry-provenance.npz',
                 'bundle/uv.npz','bundle/atlas-surface.npz','bundle/face-selection.npz']:
        with np.load(job/name) as arrays:
            metrics['hashes'][name] = {k:hashlib.sha256(arrays[k].tobytes()).hexdigest() for k in arrays.files}
    for name in ('basecolor.png','texture-source-view.png','geometry-source.png','model.usdz'):
        metrics['hashes'][name] = bench.sha(job/'bundle'/name)
    metrics.update(texels=json.loads((job/'bundle/report.json').read_text())['photoCoverageTexelFraction'],
                   depth=json.loads((job/'bundle/bundle.json').read_text()).get('embeddedDepth',{}))
    bench.save(folder/'quality.json', metrics)
    if n == '1' and mode != 'analyze' and key not in ('H','J'):
        from review import review
        review(job, folder, runtime)
    keep = storage_budget.retain_sample(folder, bench.sha)
    for sub in ['inputs/auxiliary', 'bundle/auxiliary','alignment','bundle/alignment']:
        for path in (job/sub).glob('*'):
            if path.suffix in ('.npz','.f32le','.u8'):
                path.unlink()
    for older in sorted(base.glob('*/model.usdz')):
        if older.parent != folder and bench.sha(older) == keep['modelSHA256']:
            import os
            temp = folder/'shared.usdz'
            os.link(older, temp)
            temp.replace(folder/'model.usdz')
            break
    bench.save(folder/'retained.json', keep)
