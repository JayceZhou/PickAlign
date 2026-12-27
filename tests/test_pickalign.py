"""Small deterministic checks with no dataset, detector, or GPU requirement."""

from types import SimpleNamespace
import json
import unittest
import numpy as np
from scipy.stats import gaussian_kde
from pickalign.spatial import estimated_groups, select_with_rho, corrections, select, mean_se3
from pickalign.geometry import CLASSES, match_c2, world_boxes
from pickalign.temporal import (
    CONFIG,
    apply_missing_rule,
    load_calibration,
    run_filter,
    contract,
    density_coefficients,
    density_function,
)
from pickalign.loaders import corrected_dataset
from experiments.diagnostics import reference, stats
from experiments.oracle import replace
from experiments.controls import make_pert_mat, make_b_mat, kabsch
from experiments.evaluate import resistance, default_attribute
from pickalign.run import FAMILIES

I = np.eye(4)


def shift(m):
    t = I.copy()
    t[0, 3] = m
    return t


def frame(t, x=0.0):
    return dict(
        token=t,
        scene_token="one",
        lidar2ego_translation=[0.0, 0.0, 0.0],
        ego2global_translation=[x, 0.0, 0.0],
        lidar2ego_rotation=[1.0, 0.0, 0.0, 0.0],
        ego2global_rotation=[1.0, 0.0, 0.0, 0.0],
        sweeps=[dict(sensor2lidar_rotation=I[:3, :3], sensor2lidar_translation=[0.1, 0, 0])],
    )


class PickAlignTests(unittest.TestCase):
    def test_splits(self):
        split = json.loads((CONFIG / "scenes.json").read_text())
        train, dev, val = [set(split[k]) for k in ("train30", "dev30", "val150")]
        self.assertEqual((len(train), len(dev), len(val)), (30, 30, 150))
        self.assertFalse(train & val)
        self.assertTrue(dev < val)

    def test_connected_components(self):
        self.assertEqual(
            estimated_groups([shift(0.49), shift(0.5), shift(0.8), shift(1.1)]), [[0, 1], [2, 3, 4]]
        )
        self.assertAlmostEqual(np.linalg.det(mean_se3([I, make_pert_mat(2, 1)])[:3, :3]), 1.0)

    def test_singleton(self):
        g = [[0], [1, 2], [3]]
        f = lambda v: select_with_rho(g, v, 1 / 3)
        self.assertEqual(f({0: 10, 1: 30}), 1)
        self.assertEqual(f({0: 9, 1: 30}), 0)
        self.assertEqual(f({0: 9, 1: np.nan, 2: 8}), 2)
        self.assertIsNone(f({2: np.nan}))

    def test_spatial_correction(self):
        reg = dict(groups_est=[[0], [1, 2]], H_est=[shift(2), shift(2)], S=[I, I, I])
        C = corrections(reg, 1)
        np.testing.assert_allclose(C, [shift(-2), I, I])
        np.testing.assert_allclose(corrections(reg, 0), [I, shift(2), shift(2)])
        mats, k, _ = select(reg, lambda _: np.nan)
        self.assertIsNone(k)
        np.testing.assert_allclose(mats, [I] * 3)
        reg = dict(groups_est=[[0]], H_est=[], S=[I])
        self.assertIsNone(select(reg, lambda _: self.fail("Unexpected probe"))[1])

    def test_class_matching(self):
        pts = np.array([[[0.0, 0.0, 1.0], [2.0, 2.0, 1.0]]])
        boxes = np.array([[0.0, 0.0, 2.0, 2.0]])
        args = (pts, np.array([1]), np.eye(3), boxes, np.array([0]))
        self.assertFalse(len(match_c2(*args)))
        np.testing.assert_allclose(match_c2(*args, class_aware=False), [0])

    def test_missing(self):
        self.assertIsNone(apply_missing_rule([np.nan] * 3))
        np.testing.assert_equal(apply_missing_rule([0, np.nan, 300]), [0, 250, 250])

    def test_kde(self):
        kde = gaussian_kde(np.linspace(0, 1, 100))
        fun = density_function(density_coefficients(kde, 1), 1)
        xs = np.linspace(0, 1, 301)
        np.testing.assert_allclose([fun(x) for x in xs], kde(xs), atol=1e-10)

    def test_exact_filter(self):
        rng = np.random.default_rng(14)
        p = rng.random((2,) * 7)
        matrices = [rng.random((2, 2)) for _ in range(7)]
        kernel = np.ones((1, 1))
        for x in matrices:
            kernel = np.kron(kernel, x)
        flat = p.ravel() @ kernel
        np.testing.assert_allclose(contract(p, matrices).ravel(), flat / flat.sum())

    def test_duplicate_and_stop(self):
        for arch in ("bf", "mv2d"):
            cal = load_calibration(arch)
            for speed in (0.0, 5.0):
                row = dict(ego_speed=speed, scores={(0, 1): 0.0}, frame_idx=1)
                fc = {
                    t: dict(ego_speed=speed, f_C=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]) for t in ("a", "b")
                }
                dec = run_filter(["a", "b"], {"b": row}, fc, {}, cal)
                self.assertEqual(dec["a"]["lidar_k_hat"], 0)
                self.assertEqual(dec["b"]["lidar_k_hat"], int(speed > 0))
                self.assertEqual(dec["b"]["cam_k_hat"], [int(speed > 0)] + [0] * 5)

    def test_compensation(self):
        loader = type("LoadPointsFromFile", (), {})()
        sweeps = type("LoadPointsFromMultiSweeps", (), {"sweeps_num": 9})()
        ds = SimpleNamespace(pipeline=SimpleNamespace(transforms=[loader, sweeps]))
        seq = [frame("a"), frame("b", 2)]
        dec = {t: dict(lidar_k_hat=int(t == "b")) for t in ["a", "b"]}
        aligned = corrected_dataset(ds, seq, {"b": [shift(0.5), I]}, dec)
        steps = aligned.pipeline.transforms
        self.assertEqual(steps[1].key_mats["b"][0, 3], 0.5)
        self.assertEqual(steps[2].key_mats["b"][0, 3], -2.0)
        self.assertAlmostEqual(
            aligned.data_infos[1]["sweeps"][0]["sensor2lidar_translation"][0], -1.9
        )
        self.assertEqual(seq[1]["sweeps"][0]["sensor2lidar_translation"][0], 0.1)

    def test_synthetic(self):
        x = np.random.default_rng(0).normal(size=(30, 3))
        for M in (make_pert_mat(2, 2), make_b_mat("scan.pcd.bin", "B200")):
            est, err, _ = kabsch(x, x @ M[:3, :3].T + M[:3, 3])
            self.assertLess(err, 1e-10)
            np.testing.assert_allclose(est, M, atol=1e-10)

    def test_diagnostics(self):
        self.assertEqual(reference([[0], [1]], [I, I]), [0, 1])
        plan = dict(
            groups=[[0], [1]], costs={"0": None, "1": None}, correction=[I.tolist(), I.tolist()]
        )
        result = stats(
            [frame("t")], dict(plans={"t": plan}, decisions={}), {"t": [shift(2), I]}, 1 / 3
        )
        self.assertFalse(result[0]["hit"])
        self.assertFalse(result[0]["key_correct"])

    def test_oracle_only(self):
        seq = [frame("a"), frame("b", 2)]
        plans = {"b": dict(correction=[shift(-2)])}
        dec = {t: dict(lidar_k_hat=0, cam_k_hat=[0] * 6) for t in ("a", "b")}
        y = {"a": [-1] * 7, "b": [1, 1, 0, 0, 0, 0, -1]}
        out = replace(seq, plans, dec, y, "gt-all")
        self.assertEqual(out["b"]["lidar_k_hat"], 0)
        self.assertEqual(out["b"]["cam_k_hat"][0], 1)
        self.assertEqual(dec["b"]["cam_k_hat"][0], 0)

    def test_export(self):
        pred = (np.array([[2.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.5, 0.0]]), [0.9], [0])
        for arch in ("bf", "mv2d"):
            box = world_boxes(frame("t"), pred, arch)[0]
            self.assertEqual(box["detection_name"], CLASSES[0])
            self.assertEqual(box["translation"][2], 1.5)
            self.assertEqual(default_attribute(CLASSES[0], *box["velocity"]), "vehicle.moving")

    def test_resistance(self):
        vals = {f"{f}_{i}": 0.5 for f in FAMILIES for i in (1, 2, 3)}
        ra = resistance(dict(clean=0.8, **vals))
        self.assertAlmostEqual(ra["mRA"], 0.625)
        self.assertAlmostEqual(ra["other8"], 0.625)
