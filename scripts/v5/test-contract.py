import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rebuild3d_worker.depth_alignment import POLICY, Rejected, consensus, read_plane
from rebuild3d_worker.depth_fusion import DepthConstraints
from rebuild3d_worker.common import sha
from rebuild3d_worker.worker import checkpoint_valid


class ConstraintTests(unittest.TestCase):
    def test_invalid_payload_and_identity(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            name = 'auxiliary/p.f32le'
            path = folder/name
            path.parent.mkdir()
            path.write_bytes(bytes(16))
            aux = dict(size=[2,2], photoID='p', map=dict(sha256=sha(path),path=name))
            self.assertEqual(read_plane(folder,aux,'map','<f4').shape,(2,2))
            artifact = dict(path=name, sha256=sha(path), bytes=16)
            checkpoint = dict(signature='518-analyze',artifacts=[artifact])
            self.assertTrue(checkpoint_valid(checkpoint,'518-analyze',folder))
            self.assertFalse(checkpoint_valid(checkpoint,'392-fuse',folder))
            path.write_bytes(b'Z'*16)
            with self.assertRaises(Rejected):
                read_plane(folder,aux,'map','<f4')
            self.assertFalse(checkpoint_valid(checkpoint,'518-analyze',folder))
            aux['map']['path']='../a'
            with self.assertRaises(Rejected):
                read_plane(folder,aux,'map','<f4')

    def test_visibility(self):
        z = np.ones((3, 12, 12))
        args = dict(depth=z, intrinsics=np.stack([np.eye(3)]*3), extrinsics=np.stack([np.eye(3,4)]*3),
                    masks=z.astype(bool), confidence=z+1)
        keep = np.zeros((12,12), bool)
        keep[5,5] = True
        for other, expected in [(1.,1.), (1.3,0.), (.7,.5)]:
            z[1,:,:] = other
            self.assertAlmostEqual(consensus(0,args,keep)[5,5], expected)

    def test_bounded_near_surface_only(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for count, number in [(3,0), (3,1), (7,2), (12,12)]:
                rows = []
                transforms = []
                for i in range(count):
                    path = root/f"{i}.npz"
                    np.savez(path, weight=np.full((4,4), .2), alignedZ=np.full((4,4), 4.))
                    rows.append(dict(photoID=str(i),status="eligible" if i<number else "rejected",sha256=sha(path)))
                    transforms.append(dict(photoID=str(i)))
                for mode in ['off', 'analyze', 'fuse']:
                    report = dict(policy=POLICY, photos=rows, mode=mode,modelSize=4)
                    (root/'report.json').write_text(json.dumps(report))
                    constraint = DepthConstraints(root, transforms, 4, (4,4,4))
                    certainty = np.ones(64)
                    difference = np.zeros(64)
                    difference[1] = 4
                    hull = np.full(64, -1.)
                    hull[2]=0
                    for i in range(count):
                        constraint.apply(i, slice(0,64), np.ones((64,2)), np.ones(64), difference, certainty, 1)
                    original = np.zeros(64)
                    updated = constraint.correct(original, certainty*count, None, hull)
                    self.assertEqual(updated[1],0.)
                    self.assertEqual(updated[2],0.)
                    self.assertAlmostEqual(updated[3],.2*number/count if mode=='fuse' else 0., places=6)
                    self.assertTrue(np.all(updated <= .25))
                    if not number or mode!='fuse':
                        self.assertIs(updated,original)
                    with self.assertRaises(ValueError):
                        DepthConstraints(root,transforms,8,(4,4,4))


if __name__ == '__main__':
    unittest.main()
