"""4.15.0: faster runs and Make zones, cache clean-up, zone suggestions, smooth zone borders, row-aware zones,
click to fix, and checking the mask with hand labels."""

import math
import os
import shutil
import tempfile
import time
import unittest

import numpy as np
from osgeo import gdal, ogr, osr

from ppe_qgis import native_engine as ne
from ppe_qgis.native_engine import NativePPEEngine


def _field(path, W=900, H=700, pix=0.036, seed=3):
    """A small whole field: crop rows 0.76 m apart at 3 degrees, plots of green and pale plants, bare alleys and a
    road. Returns the true plant mask too."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) * pix
    a = math.radians(3.0)
    v = xx * math.cos(a) + yy * math.sin(a)
    u = -xx * math.sin(a) + yy * math.cos(a)
    period = 10 * 0.76
    col = np.floor(v / period).astype(int)
    in_col = v - col * period
    row_i = np.floor(in_col / 0.76).astype(int)
    d_row = np.abs(in_col - (row_i + 0.5) * 0.76)
    plot = (row_i < 8) & ((u % 13.8) < 12.0)
    pale = (col % 3) == 1
    half = np.where(pale, 0.08, 0.25)
    plant = plot & (d_row < half)
    soil = np.array([0.34, 0.27, 0.24])
    green = np.array([0.06, 0.15, 0.05])
    grey = np.array([0.24, 0.24, 0.20])
    img = np.empty((3, H, W), np.float32)
    for b in range(3):
        p = np.where(pale, grey[b], green[b])
        val = np.where(plant, p, soil[b]) * (1 + rng.normal(0, 0.04, (H, W)))
        img[b] = np.clip(val, 0.005, 1)
    ds = gdal.GetDriverByName("GTiff").Create(path, W, H, 3, gdal.GDT_Float32)
    ds.SetGeoTransform((300000.0, pix, 0, 3500000.0, 0, -pix))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32617)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        ds.GetRasterBand(b + 1).WriteArray(img[b])
    ds = None
    return plant


def _run(path, out, **extra):
    cfg = {"source_mode": "stacked", "stacked_path": path, "output_dir": out, "work_dir": out, "weeds": False}
    cfg.update(extra)
    return NativePPEEngine().run(cfg)


class FasterRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.img = os.path.join(cls.tmp, "field.tif")
        cls.truth = _field(cls.img)
        cls.first = _run(cls.img, os.path.join(cls.tmp, "a"))
        time.sleep(1.1)  # run folders are named by the second
        cls.zones = _run(cls.img, os.path.join(cls.tmp, "a"), zones=4, reuse_from=cls.first["run_dir"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_confident_labels_written_in_the_vote_pass_are_the_same(self):
        r = self.first
        again = os.path.join(self.tmp, "labels_again.tif")
        ne.write_confident_labels(r["vote_path"], again)
        self.assertTrue(
            np.array_equal(gdal.Open(again).ReadAsArray(), gdal.Open(r["confident_labels_path"]).ReadAsArray())
            if r.get("confident_labels_path")
            else np.array_equal(
                gdal.Open(again).ReadAsArray(),
                gdal.Open(os.path.join(r["run_dir"], "ppe_confident_labels.tif")).ReadAsArray(),
            )
        )

    def test_make_zones_reuses_the_display_image(self):
        a = os.path.join(self.first["run_dir"], "ppe_rgb_display.tif")
        b = self.zones["rgb_path"]
        self.assertNotEqual(os.path.dirname(a), os.path.dirname(b))
        self.assertTrue(np.array_equal(gdal.Open(a).ReadAsArray(), gdal.Open(b).ReadAsArray()))
        # and the zone run is the same as one made from scratch
        fresh = _run(self.img, os.path.join(self.tmp, "b"), zones=4)
        self.assertTrue(
            np.array_equal(gdal.Open(fresh["vote_path"]).ReadAsArray(), gdal.Open(self.zones["vote_path"]).ReadAsArray())
        )

    def test_another_image_does_not_reuse(self):
        other = os.path.join(self.tmp, "other.tif")
        _field(other, seed=9)
        r = _run(other, os.path.join(self.tmp, "c"), reuse_from=self.first["run_dir"])
        self.assertFalse(
            np.array_equal(
                gdal.Open(r["rgb_path"]).ReadAsArray(),
                gdal.Open(os.path.join(self.first["run_dir"], "ppe_rgb_display.tif")).ReadAsArray(),
            )
        )

    def test_sample_is_kept_for_the_same_file_only(self):
        e = NativePPEEngine()
        e._map_bands({"source_mode": "stacked", "stacked_path": self.img})
        e.scale = 1.0
        calls = []
        real = e._read_sample_bands
        e._read_sample_bands = lambda n: calls.append(n) or real(n)
        ne._SAMPLE_CACHE.clear()
        a = e._sample_bands(5000)
        b = e._sample_bands(5000)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(np.array_equal(a[k], b[k], equal_nan=True) for k in a))
        e._sample_bands(4000)  # another sample size: read again
        self.assertEqual(len(calls), 2)

    def test_zone_areas_and_tools(self):
        r = self.zones
        self.assertGreaterEqual(len(r["zones"]), 2)
        e = NativePPEEngine()
        areas = [{"name": z["name"], "wkt": z["wkt"], "bare": z.get("bare", False)} for z in r["zones"]]
        z = e.prepare_crop_areas({"vote_path": r["vote_path"], "output_dir": r["run_dir"], "crop_areas": areas})
        n = len(areas) + 1
        self.assertEqual(len(z["zone_suggested"]), n)
        self.assertTrue(all(0.3 <= s <= 0.8 for s in z["zone_suggested"][1:] if s is not None))
        base = {"vote_path": r["vote_path"], "threshold": 0.5, "zone_path": z["zone_path"], "zone_bare": z["zone_bare"]}
        # equal thresholds: smooth borders change nothing
        m0 = e.apply(dict(base, output_dir=os.path.join(self.tmp, "m0"), zone_thresholds=[0.5] * n))
        m1 = e.apply(dict(base, output_dir=os.path.join(self.tmp, "m1"), zone_thresholds=[0.5] * n, zone_blend_m=1.5))
        self.assertTrue(np.array_equal(gdal.Open(m0["mask_path"]).ReadAsArray(), gdal.Open(m1["mask_path"]).ReadAsArray()))
        # rows: found from the vote, at the right spacing and angle
        zr = e.prepare_crop_areas(
            {"vote_path": r["vote_path"], "output_dir": r["run_dir"], "crop_areas": areas, "follow_rows": True}
        )
        self.assertIsNotNone(zr["row_fit"])
        self.assertAlmostEqual(zr["row_fit"]["spacing_m"], 0.76, delta=0.03)
        self.assertAlmostEqual(zr["row_fit"]["angle_deg"] % 180, 3.0, delta=1.0)
        m2 = e.apply(
            dict(base, output_dir=os.path.join(self.tmp, "m2"), zone_thresholds=[0.5] * n, follow_rows=True,
                 rows_path=zr["rows_path"])
        )
        self.assertTrue(m2["follow_rows"])
        # hand labels: points spread over the zones, scored against the sliders
        pts = os.path.join(self.tmp, "check.gpkg")
        made = ne.make_check_points(z["preview_path"], pts, n=50, by_zone=True, seed=1)
        self.assertEqual(made["points"], 50)
        self.assertEqual(len(made["per_zone"]), n - 1)
        src = ogr.Open(pts, 1)
        lay = src.GetLayer(0)
        gt = gdal.Open(r["vote_path"]).GetGeoTransform()
        for f in lay:
            g = f.GetGeometryRef()
            c, rr = int((g.GetX() - gt[0]) / gt[1]), int((g.GetY() - gt[3]) / gt[5])
            f.SetField("label", "plant" if self.truth[rr, c] else "soil")
            lay.SetFeature(f)
        src = None
        sc = ne.score_labels(pts, z["preview_path"], [0.5] * n, by_zone=True)
        self.assertEqual(sc["points"], 50)
        self.assertGreater(sc["agreement"], 70)
        for zz in sc["zones"]:
            self.assertGreaterEqual(zz["best_agreement"], zz["agreement"])


class ZoneTools(unittest.TestCase):
    def test_suggestion_avoids_a_cliff(self):
        flat = [(round(t, 2), 40.0) for t in np.arange(0.15, 0.951, 0.01)]
        self.assertEqual(ne.zone_suggestions([flat], 0.5), [0.5])
        cliff = [(round(t, 2), 60.0 if t < 0.52 else 30.0) for t in np.arange(0.15, 0.951, 0.01)]
        s = ne.zone_suggestions([cliff], 0.5)[0]
        self.assertTrue(s <= 0.46 or s >= 0.57, s)  # 0.05 or more away from the cliff at 0.52
        self.assertEqual(ne.zone_suggestions([[(0.5, None)]]), [None])

    def test_blend_only_between_crop_zones(self):
        z = np.ones((40, 60), np.intp)
        z[:, 30:] = 2
        z[:, 50:] = 3  # bare ground
        cut = np.array([0.45, 0.35, 0.55, 0.75])
        crop = np.array([False, True, True, False])
        b = ne.blend_cuts(z, cut, crop, 5)
        self.assertTrue(np.allclose(b[:, :24], 0.35))
        self.assertTrue(np.allclose(b[:, 36:45], 0.55))
        self.assertTrue(np.allclose(b[:, 50:], 0.75))  # bare ground keeps its own
        self.assertTrue(np.all(np.diff(b[20, 24:36]) >= -1e-12))  # a ramp, not a step
        same = ne.blend_cuts(z, np.array([0.45, 0.5, 0.5, 0.5]), crop, 5)
        self.assertTrue(np.array_equal(same, np.array([0.45, 0.5, 0.5, 0.5])[z]))

    def test_threshold_to_fix(self):
        self.assertEqual(ne.threshold_to_fix(0.375, 0.5, True), 0.42)  # 0.375 >= 0.42 - 0.05
        self.assertIsNone(ne.threshold_to_fix(0.875, 0.5, True))  # already plant
        self.assertEqual(ne.threshold_to_fix(0.625, 0.5, False), 0.68)  # 0.625 < 0.68 - 0.05
        self.assertIsNone(ne.threshold_to_fix(0.25, 0.5, False))  # already soil
        self.assertIsNone(ne.threshold_to_fix(0.0, 0.5, True))  # no slider value makes a 0 vote plant
        self.assertIsNone(ne.threshold_to_fix(1.0, 0.5, False))

    def test_no_rows_in_noise(self):
        rng = np.random.default_rng(0)
        v = (rng.random((600, 600)) > 0.6).astype(np.float64)
        self.assertIsNone(ne.fit_rows(v, np.ones(v.shape, bool), 0.06))


class CacheCleanUp(unittest.TestCase):
    def test_keeps_newest_and_protected_and_foreign_folders(self):
        tmp = tempfile.mkdtemp()
        try:
            names = ["ppe_202612{:02d}_120000".format(d) for d in range(1, 10)]
            for n in names:
                os.makedirs(os.path.join(tmp, n))
                with open(os.path.join(tmp, n, "vote_fraction.tif"), "w") as f:
                    f.write("x")
            os.makedirs(os.path.join(tmp, "ppe_20261201_999999x"))  # not a run folder name
            os.makedirs(os.path.join(tmp, "ppe_20260101_000000"))  # a run folder name, but not PPE's files
            with open(os.path.join(tmp, "ppe_20260101_000000", "notes.txt"), "w") as f:
                f.write("mine")
            removed, _mb = ne.clean_old_runs(tmp, keep=5, protect=[os.path.join(tmp, names[0])])
            left = sorted(os.listdir(tmp))
            self.assertEqual(removed, 3)
            for n in names[-5:] + [names[0], "ppe_20261201_999999x", "ppe_20260101_000000"]:
                self.assertIn(n, left)
            self.assertEqual(ne.clean_old_runs(os.path.join(tmp, "missing")), (0, 0.0))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class ZoneCount(unittest.TestCase):
    """4.15.1: bare ground counts as one of the zones the user chose."""

    def _field(self):
        rng = np.random.default_rng(2)
        H, W = 200, 300
        gli = np.full((H, W), -0.01, np.float32)
        bright = np.full((H, W), 0.7, np.float32) + rng.normal(0, 0.005, (H, W)).astype(np.float32)
        for r in range(0, 150, 4):
            bright[r: r + 2, :] -= 0.2
        gli[:150, :150] = 0.12
        gli[:150, 150:] = 0.0
        return gli, bright, np.ones((H, W), bool)

    def test_two_chosen_gives_one_crop_zone_and_bare(self):
        from ppe_qgis.native_engine import detect_zones
        gli, bright, ok = self._field()
        labels, k, bare = detect_zones(gli, bright, ok, 0.25, max_zones=1)
        self.assertEqual(k, 1)
        self.assertTrue(bare)
        self.assertEqual(set(np.unique(labels[ok]).tolist()) - {0}, {1, 2})

    def test_one_crop_zone_name(self):
        from ppe_qgis.native_engine import _zone_names
        self.assertEqual(len(_zone_names(1, "area")), 1)


if __name__ == "__main__":
    unittest.main()
