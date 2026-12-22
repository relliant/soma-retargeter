"""Walker-only upper-body solve from unscaled SOMA markers and an existing base trajectory.

The installed Walker model has 30 joints in CSV order. The first 12 joints and root
are inputs only. No state is shared between motions. Supply full clips, not chunks
cut from the middle of a motion. This stage does not modify the animation buffer.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation


MARKERS = ['Hips', 'Chest', 'Head', 'LeftShoulder', 'RightShoulder'] + [
    side + joint for side in ('Left', 'Right')
    for joint in ('Arm', 'ForeArm', 'Hand', 'HandIndex2', 'HandMiddle2', 'HandPinky2')]
# Columns are the wrist-to-middle, index-side and normal axes in wrist_roll coordinates.
# Calibrated once using the finger attachments of the full Walker model.
PALMS = np.array([
    [[-0.000291034654188034, 0.9999999421887658, 0.00017584451992724533],
     [-0.004159368107868905, 0.00017463248599086705, -0.9999913345426739],
     [-0.9999913074401063, -0.00029176353432779133, 0.004159317043305531]],
    [[0.01134803011538768, 0.999935555857456, 0.00032610510707715035],
     [-0.007479884753365414, 0.0004110044010977398, -0.9999719408060702],
     [-0.999907632502411, 0.011345272470191528, 0.00748406680892737]],
], dtype=np.float64)


@lru_cache(maxsize=1)
def _solver():
    source = Path(__file__).with_suffix('.cpp')
    root = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache')) / 'soma_retargeter'
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = root / f'walker_upper_{digest}.so'
    if not output.is_file():
        with TemporaryDirectory(dir=root) as tmp:
            built = Path(tmp)/'upper.so'
            subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-fopenmp', '-fPIC',
                            '-shared', '-march=native', '-I' + os.environ.get('EIGEN3_INCLUDE_DIR', '/usr/include/eigen3'),
                            str(source), '-o', str(built)], check=True)
            built.replace(output)
    solve = ct.CDLL(str(output)).walker_upper_ik
    array = np.ctypeslib.ndpointer
    float32 = array(dtype='f4', flags='C_CONTIGUOUS')
    solve.argtypes = [float32, float32, array(dtype='i8', flags='C_CONTIGUOUS'), ct.c_int,
                      array(dtype='f8', flags='C_CONTIGUOUS'), ct.c_double, ct.c_double,
                      ct.c_double, ct.c_int, ct.c_int]
    solve.restype = None
    return solve


def marker_poses(buffer, offset):
    """Return world marker positions and three rotation matrices in the requested frame."""
    skel = buffer.skeleton
    ids = [skel.joint_index(name) for name in MARKERS]
    if min(ids) < 0:
        missing = [name for name, i in zip(MARKERS, ids) if i < 0]
        raise ValueError(f'Walker upper IK requires SOMA hand landmarks. Missing {missing}')
    transform = np.asarray(offset, dtype=np.float64).reshape(7)
    world = {-1: (transform[:3], Rotation.from_quat(transform[3:]).as_matrix())}

    def pose(i):
        if i not in world:
            p, r = pose(int(skel.parent_indices[i]))
            local = buffer.local_transforms[:, i, :]
            pos = p + (r @ local[:, :3, None])[..., 0]
            world[i] = (pos, r @ Rotation.from_quat(local[:, 3:]).as_matrix())
        return world[i]

    out = np.empty((buffer.num_frames, 78), dtype=np.float32)
    for k, i in enumerate(ids):
        pos, rot = pose(i)
        out[:, 3*k:3*k+3] = pos
        if k < 3:
            out[:, 51+9*k:60+9*k] = rot.reshape(-1, 9)
    return out


def refine_rows(rows, markers, offsets, hz, *, collision_weight=5.0, orientation_weight=0.16,
                iterations=2, threads=1):
    """Refine 37-column Walker CSV rows in place. Inputs in degrees. Offsets include the exclusive end."""
    markers = np.ascontiguousarray(markers, dtype=np.float32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    if not (rows.ndim == 2 and rows.shape[1] == 37 and rows.dtype == np.float32 and
            rows.flags.c_contiguous and rows.flags.writeable and markers.shape == (len(rows), 78)):
        raise ValueError('Expected writable contiguous float32 Walker rows and matching SOMA markers')
    if not (offsets.ndim == 1 and len(offsets) >= 2 and offsets[0] == 0 and offsets[-1] == len(rows)
            and np.all(offsets[1:] > offsets[:-1]) and max(np.diff(offsets)) < 2**25):
        raise ValueError('Invalid motion boundaries')
    if not (0 < hz < 10000 and 0 <= collision_weight < 1e4 and 0 < orientation_weight < 1e4
            and 1 <= iterations <= 100 and 1 <= threads <= 256 and np.isfinite(rows).all()
            and np.isfinite(markers).all()):
        raise ValueError('Invalid IK settings or non-finite motion data')
    _solver()(rows, markers, offsets, len(offsets)-1, PALMS, hz, collision_weight,
              orientation_weight, iterations, threads)
    if not np.isfinite(rows[:, 19:]).all():
        raise ArithmeticError('Non-finite Walker IK solution')


def refine_newton(raw, markers, hz, options):
    """Keep Newton's xyzw root and leg joints byte-for-byte; update waist, neck and arms."""
    data = np.asarray(list(raw), dtype=np.float32)
    if data.shape != (len(markers), 37):
        raise ValueError('Walker upper IK needs 7 base coordinates and 30 joint angles per frame')
    rows = np.zeros_like(data)
    rows[:, 4:7] = Rotation.from_quat(data[:, 3:7]).as_euler('xyz', degrees=True)
    refine_rows(rows, markers, [0, len(data)], hz, **options)
    data[:, 19:] = np.deg2rad(rows[:, 19:])
    return data
