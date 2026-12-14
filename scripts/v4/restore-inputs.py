#!/usr/bin/env python3
"""Recreate only the photo inputs of a retired local test in a new project."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import storage_budget as budget


def child(root, name):
    target = (root / name).resolve()
    if Path(name).is_absolute() or '..' in Path(name).parts or root not in target.parents:
        raise ValueError(f'Unexpected archive path: {name}')
    return target


def restore(archive, original, output):
    if output.suffix != '.rebuild3d' or output.exists() or output.is_symlink():
        raise ValueError('Choose a new .rebuild3d directory')
    records = json.loads((archive / 'inputs.json').read_bytes())[original]
    photos = {r['imagePath']: r for r in records}
    with zipfile.ZipFile(archive / 'project-records.zip') as source:
        manifest = json.loads(source.read(original + '/project.json'))
        manifest.pop('model', None)
        if set(photos) != {p['imagePath'] for p in manifest['photos']}:
            raise ValueError('Photo index and archived manifest disagree')
        inputs = {name: child(budget.ROOT, r['workspaceFile']) for name, r in photos.items()}
        budget.check_bytes(sum(p.stat().st_size for p in inputs.values()) + 4 * budget.MIB)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            staging = Path(temp).resolve() / 'input.rebuild3d'
            for name in ('images', 'thumbnails', 'models', 'runs', 'logs', 'cache'):
                (staging / name).mkdir(parents=True)
            for photo in manifest['photos']:
                name = photo['imagePath']
                target = child(staging / 'images', Path(name).relative_to('images'))
                shutil.copyfile(inputs[name], target)
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
                expected = photos[name]['sha256']
                if actual != expected or (photo.get('metadata') or {}).get('contentSHA256', expected) != expected:
                    raise ValueError('Photo verification failed: ' + name)
                thumb = photo['thumbnailPath']
                dest = child(staging / 'thumbnails', Path(thumb).relative_to('thumbnails'))
                member = original + '/' + thumb
                if member in source.namelist():
                    dest.write_bytes(source.read(member))
                else:
                    # The original read-only observer fixture contained no thumbnails.
                    raise ValueError('Archived test fixture lacks a thumbnail: ' + member)
            (staging / 'project.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            staging.rename(output)


if __name__ == '__main__':
    budget.guard_entry(8)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Directory with projects.csv, inputs.json and project-records.zip')
    parser.add_argument('original', help='Exact project column in projects.csv')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    restore(args.archive, args.original, args.output)
    print(args.output)
