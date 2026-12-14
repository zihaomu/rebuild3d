import unittest

import cv2
import numpy as np

from rebuild3d_worker.depth_alignment import (Rejected, align, radial, registration, resize, sample_plane, transform)


class DepthTests(unittest.TestCase):
    def test_orientation(self):
        for side in (518, 392):
            for o in range(1, 9):
                # Compute expected coordinates by transforming an actual index array.
                w, h = 80, 60
                row, col = np.indices((h, w))
                index = np.stack((col, row), -1)
                frame = [index, index[:, ::-1], index[::-1, ::-1], index[::-1],
                         index.transpose(1, 0, 2), np.rot90(index, -1),
                         index.transpose(1, 0, 2)[::-1, ::-1], np.rot90(index, 1)][o-1]
                dims = np.array(frame.shape[1::-1])
                oriented = np.linalg.inv(np.array([[*(frame[0, 1]-frame[0, 0]), 0],
                                                    [*(frame[1, 0]-frame[0, 0]), 0],
                                                    [*frame[0, 0], 1]]).T)
                size = np.round(dims*side/80).astype(int)
                pad = (side-size)//2
                model = resize(dims, size) @ oriented
                model[:2, 2] += pad
                t = dict(encodedToModelPixels=model, resizedSize=size, paddingLeftTop=pad, photoID='p')
                c = dict(referenceSize=[160,120], center=[80,60], K=[[120,0,80],[0,120,60],[0,0,1]],
                         lens=[0,0], inverseLens=[0,0], extrinsic=np.eye(3,4), pixelSizeMM=.001)
                aux = dict(width=w, height=h, orientation=o, size=[40,30], version='avdepth-1', photoID='p',
                           kind='disparity', quality='high', accuracy='absolute', filtered=False,
                           calibration=c, calibrationSHA256='test', sourceSHA256='s')
                record = dict(encodedWidth=w, encodedHeight=h, encodedOrientation=o, encodedToUprightPixels=oriented,
                              workingWidth=dims[0], workingHeight=dims[1], auxiliary=aux, id='p', sourceSHA256='s')
                actual, _, valid = registration(record, t, side, {})
                self.assertFalse(valid[0,0])
                expected = cv2.resize(frame.astype('f'), tuple(size), interpolation=cv2.INTER_LINEAR)
                observed = actual[pad[1]:pad[1]+size[1],pad[0]:pad[0]+size[0]]
                error = np.abs((observed+.5)*2-.5-expected)[5:-5,5:-5]*side/80
                self.assertLess(np.max(error), .25)
                t["encodedToModelPixels"] = model.copy()
                t["encodedToModelPixels"][0, 2] += 3
                with self.assertRaises(Rejected):
                    registration(record, t, side, {})
                t["encodedToModelPixels"] = model
                for key, value in [('calibration', None), ('quality', 'low'), ('size', [60,40]), ('filtered', None)]:
                    with self.assertRaises(Rejected):
                        registration(dict(record, auxiliary=dict(aux, **{key:value})), t, side, {})

    def test_lens(self):
        # Radius ratio .5; linearly interpolated magnification .1 about center.
        observed = radial(np.array([79.5, 39.5]), np.array([60.,40.]), np.array([120.,80.]), [0.,.2])
        np.testing.assert_allclose(observed, [79.5+4*20/np.hypot(60,40),39.5])

    def test_no_bleeding(self):
        for bad in [0, -1, np.nan, np.inf, 5]:
            a = np.ones((5,5), 'f')
            a[1,1] = bad
            coords = np.array([[[.25,.25],[2.25,2.25],[-1.,1.]]], 'f')
            _, valid = sample_plane(a, np.ones_like(a, bool), coords)
            self.assertEqual(valid.tolist(), [[False,True,False]])

    def test_holdout(self):
        x = np.linspace(.5, 2., 256**2).reshape(256,256)
        keep = np.ones_like(x, bool)
        y = 2*x+.5
        y[::13, ::3] *= 2
        info = {}
        align(x, 1/y, keep, info)
        self.assertEqual(info["fit"], "affine")
        for other in [np.ones_like(x), 3-x, np.roll(x,128,axis=0)]:
            with self.assertRaises(Rejected):
                align(other, 1/y, keep, {})


if __name__ == '__main__':
    unittest.main()
