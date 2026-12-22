"""CPU regression checks for the Walker SOMA marker and upper-body solver interfaces."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from soma_retargeter.pipelines.walker_upper_ik import MARKERS, marker_poses, refine_newton, refine_rows


def source(n):
    # SOMA forward/left/up mapped to Walker XYZ. The arms swing in opposite directions.
    a = np.zeros((n, 78), dtype=np.float32)
    xyz = a[:, :51].reshape(n, 17, 3)
    axes = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    a[:, 51:] = np.tile(axes.T.ravel(), 3)
    for side, sign in enumerate((1, -1)):
        k = 5 + 6 * side
        xyz[:, k] = [0, .21 * sign, 1.4]
        xyz[:, k+1] = xyz[:, k] + [0, .04 * sign, -.30]
        xyz[:, k+2] = xyz[:, k+1] + [.17, 0, -.20]
        for j in range(3):
            xyz[:, k+3+j] = xyz[:, k+2] + [.055, sign * .03 * (1-j), -.07]
        r = Rotation.from_euler('y', np.linspace(-1.5, 1.5, n)[:, None] * sign).as_matrix()
        arm = xyz[:, k+1:k+6]
        origin = xyz[:, k:k+1]
        arm[:] = origin + (arm - origin) @ r.transpose(0, 2, 1)
    return a


class WalkerTests(unittest.TestCase):
    def test_marker_frames_and_required_fingers(self):
        skel = SimpleNamespace(joint_index=MARKERS.index, parent_indices=[-1]+[0]*16)
        local = np.zeros((2, 17, 7), dtype='f4')
        local[:, :, 6] = 1
        local[:, 0, 0] = [1, 2]
        local[:, 2, 1] = 3
        buf = SimpleNamespace(skeleton=skel, local_transforms=local, num_frames=2)
        rot = Rotation.from_euler('z', 90, degrees=True)
        offset = np.r_[[10, 20, 30], rot.as_quat()]
        out = marker_poses(buf, offset)
        np.testing.assert_allclose(out[:, 6:9], [[7, 21, 30], [7, 22, 30]])
        np.testing.assert_allclose(out[1, 69:].reshape(3, 3), rot.as_matrix(), atol=1e-7)
        skel.joint_index = lambda name: -1 if name=='RightHandIndex2' else MARKERS.index(name)
        with self.assertRaisesRegex(ValueError, 'RightHandIndex2'):
            marker_poses(buf, offset)

    def test_per_clip_rates_and_base_preservation(self):
        markers = np.concatenate([source(18), source(1), source(32)])
        rng = np.random.default_rng(12)
        x = rng.normal(size=(len(markers), 37)).astype('f4')
        bounds = [0, 18, 19, len(x)]
        vmax = [528,432,432,432] + [528,228,300,300,600,432,432]*2
        for hz in (30, 120):
            batched = x.copy()
            refine_rows(batched, markers, bounds, hz, threads=2)
            np.testing.assert_array_equal(batched[:, :19], x[:, :19])
            for i, j in zip(bounds, bounds[1:]):
                separate = x[i:j].copy()
                refine_rows(separate, markers[i:j], [0, j-i], hz)
                np.testing.assert_array_equal(batched[i:j], separate)
                rate = np.abs(np.diff(separate[:, 19:], axis=0)) * hz
                self.assertTrue(np.all(rate <= .981*np.asarray(vmax)))
            self.assertGreater(np.ptp(batched[:18, 23]), 1)

    def test_newton_quaternion_and_joint_units(self):
        markers = source(12)
        data = np.zeros((12, 37), dtype='f4')
        data[:, :3] = [3, -1, 1]
        data[:, 3:7] = Rotation.from_euler('xyz', [10, -5, 40], degrees=True).as_quat()
        data[:, 7:19] = np.arange(12) * .05
        out = refine_newton(data, markers, 120, {})
        np.testing.assert_array_equal(out[:, :19], data[:, :19])
        expected = np.zeros_like(data)
        expected[:, 4:7] = [10, -5, 40]
        refine_rows(expected, markers, [0, 12], 120)
        np.testing.assert_allclose(out[:, 19:], np.deg2rad(expected[:, 19:]), atol=1e-5)
        self.assertFalse(data[:, 19:].any())

    def test_invalid_inputs_rejected_before_native_code(self):
        rows = np.zeros((2, 37), dtype='f4')
        for boundaries in ([1, 2], [0, 0, 2], [0, 3], [0], [0, 2, 1, 2]):
            with self.assertRaises(ValueError):
                refine_rows(rows, source(2), boundaries, 120)
        with self.assertRaises(ValueError):
            refine_rows(rows, source(2), [0, 2], 0)
        rows[0, 0] = np.nan
        with self.assertRaises(ValueError):
            refine_rows(rows, source(2), [0, 2], 120)


if __name__ == '__main__':
    unittest.main()
