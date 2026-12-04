"""4.12.0: plain error messages, map overviews, the background weed job and Batch with weeds."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr

from ppe_qgis.errors import friendly
from ppe_qgis.native_engine import NativePPEEngine, build_overviews, findings_histograms
from ppe_qgis.plant_count import WEED_IN_ROW_CODE, mark_weeds
from test_v47 import rows_field, tif


class PlainErrors(unittest.TestCase):
    def test_known_errors_get_a_next_step_and_keep_the_details(self):
        m = friendly("Traceback ...\nOSError: [Errno 13] Permission denied: '/data/out'")
        self.assertIn("Choose a folder you can write to", m)
        self.assertIn("Details:", m)
        self.assertIn("out of memory", friendly("MemoryError: Unable to allocate 2.1 GiB"))
        self.assertIn("disk is full", friendly("OSError: [Errno 28] No space left on device"))

    def test_unknown_errors_are_kept_as_they_are(self):
        self.assertEqual(friendly("RuntimeError: something new"), "RuntimeError: something new")
        self.assertEqual(friendly(""), "")


class Overviews(unittest.TestCase):
    def test_large_outputs_get_overviews_small_ones_not(self):
        tmp = tempfile.mkdtemp()
        try:
            big = tif(
                os.path.join(tmp, "big.tif"),
                np.random.default_rng(0).random((1100, 1300)).astype(np.float32),
                gdal.GDT_Float32,
            )
            small = tif(os.path.join(tmp, "small.tif"), np.zeros((100, 100), np.uint8), gdal.GDT_Byte)
            self.assertTrue(build_overviews(big))
            ds = gdal.Open(big)
            self.assertGreaterEqual(ds.GetRasterBand(1).GetOverviewCount(), 2)
            ds = None
            self.assertFalse(build_overviews(small))
            self.assertTrue(build_overviews(self._copy(big, tmp), "AVERAGE", external=True))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "big2.tif.ovr")))
            self.assertFalse(build_overviews(os.path.join(tmp, "missing.tif")))  # never fails a job
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _copy(path, tmp):
        out = os.path.join(tmp, "big2.tif")
        gdal.Translate(out, path)
        return out


class BackgroundWeeds(unittest.TestCase):
    def test_find_weeds_writes_a_new_findings_file_and_leaves_the_old_one(self):
        tmp = tempfile.mkdtemp()
        try:
            m, _ = rows_field(row_weeds=((224, 45), (284, 135)))
            vote = tif(os.path.join(tmp, "vote_fraction.tif"), m.astype(np.float32), gdal.GDT_Float32)
            find = tif(os.path.join(tmp, "ppe_findings.tif"), np.zeros(m.shape, np.uint8), gdal.GDT_Byte, nodata=255)
            with open(os.path.join(tmp, "run_summary.json"), "w") as f:
                json.dump({"findings_path": find}, f)
            e = NativePPEEngine(log=lambda msg: None)
            # same settings as the unit tests of the counter (tiny plants on a small field)
            import ppe_qgis.plant_count as pc

            real = pc.mark_weeds
            pc.mark_weeds = lambda *a, **k: real(*a, **dict(k, cfg={"min_plant_cm2": 0.05, "join_cm": 0}))
            try:
                r = e.find_weeds({"run_dir": tmp, "vote_path": vote, "findings_path": find, "threshold": 0.5})
            finally:
                pc.mark_weeds = real
            self.assertNotEqual(r["findings_path"], find)
            self.assertEqual(int((gdal.Open(find).ReadAsArray() == WEED_IN_ROW_CODE).sum()), 0)  # old file unchanged
            new = gdal.Open(r["findings_path"]).ReadAsArray()
            self.assertEqual(new[45, 224], WEED_IN_ROW_CODE)
            self.assertEqual(r["weeds"]["in_row"], 2)
            self.assertEqual(
                np.asarray(r["findings_hist"]).tolist(),
                np.asarray(findings_histograms(r["findings_path"], vote)).tolist(),
            )
            with open(os.path.join(tmp, "run_summary.json")) as f:
                self.assertEqual(json.load(f)["findings_path"], r["findings_path"])
            only = e.find_weeds(
                {"run_dir": tmp, "vote_path": vote, "findings_path": find, "threshold": 0.5, "weeds": False}
            )
            self.assertIsNone(only["weeds"])  # overviews only
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


class TestV4121(unittest.TestCase):
    def test_flood_matches_whole_window_dilation(self):
        import numpy as np
        from ppe_qgis import plant_count as pc

        rng = np.random.default_rng(3)
        for _ in range(20):
            a = rng.random((80, 120)) < 0.55
            ys, xs = np.nonzero(a)
            seed = np.zeros_like(a)
            seed[ys[0], xs[0]] = True
            for _ in range(60):
                g = pc._dilate(seed) & a
                if (g == seed).all():
                    break
                seed = g
            self.assertTrue((pc._flood(a, ys[0], xs[0], 60) == seed).all())

    def test_count_summary_sections(self):
        from ppe_qgis.dock import PPEDockWidget as PPEDock

        r = {
            "plants": 100,
            "plain_plants": 80,
            "split_by_ppe": 20,
            "weeds_not_counted": 7,
            "weeds_in_row": 3,
            "auto_split": {
                "plant_spacing_cm": 20.0,
                "spacing_from": "x",
                "groups_split": 5,
                "patches": [{"length_cm": 400.0, "plants": 20}, {"length_cm": 40.0, "plants": 2}],
            },
            "rows": {"rows": True, "spacing_cm": 76},
            "points_path": "/p/ppe_plants.gpkg",
        }
        html = PPEDock.count_summary_html(r)
        for part in (
            "100 plants counted",
            "Not counted",
            "4 between the rows, 3 inside",
            "Check first",
            "400 cm → 20",
            "crop rows 76 cm apart",
            "/p/ppe_plants.gpkg",
        ):
            self.assertIn(part, html)


class TestV4122(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def test_goal_order_and_panel_fits(self):
        from qgis.PyQt.QtWidgets import QScrollArea
        from qgis.testing.mocked import get_iface

        import ppe_qgis

        plugin = ppe_qgis.classFactory(get_iface())
        plugin.initGui()
        plugin.run()
        d = plugin.dock
        try:
            self.assertEqual(
                [d.goal.itemData(i) for i in range(d.goal.count())], ["mask", "count", "labels", "training"]
            )
            host = d.widget()
            host.setParent(None)
            host.show()
            for key in ("mask", "count", "labels", "training"):
                d.goal.setCurrentIndex(d.goal.findData(key))
                for i in range(d.tabs.count()):
                    if not d.tabs.isTabVisible(i):
                        continue
                    d.tabs.setCurrentIndex(i)
                    host.resize(host.minimumSizeHint().width(), 900)
                    from qgis.PyQt.QtWidgets import QApplication

                    QApplication.processEvents()
                    sc = d.tabs.widget(i)
                    sc = sc if isinstance(sc, QScrollArea) else sc.findChild(QScrollArea)
                    self.assertLessEqual(sc.widget().width(), sc.viewport().width() + 1, (key, d.tabs.tabText(i)))
            self.assertLess(host.minimumSizeHint().width(), 360)
        finally:
            plugin.unload()


class TestV4123(unittest.TestCase):
    def test_label_fix_switches_the_whole_plant_and_its_points(self):
        from ppe_qgis.label_points import piece_info, switch_piece
        from ppe_qgis.plant_count import WEED_IN_ROW_CODE

        tmp = tempfile.mkdtemp()
        try:
            m, _ = rows_field(row_weeds=((224, 45), (284, 135)))
            vote = tif(os.path.join(tmp, "vote.tif"), m.astype(np.float32), gdal.GDT_Float32)
            find = tif(os.path.join(tmp, "f.tif"), np.zeros_like(m, np.uint8), gdal.GDT_Byte, nodata=255)
            w = mark_weeds(
                vote, find, 0.5, tmp, cfg={"min_plant_cm2": 0.05, "join_cm": 0}, keep_dir=os.path.join(tmp, "w")
            )
            ds = gdal.Open(find)
            self.assertEqual(ds.ReadAsArray()[45, 224], WEED_IN_ROW_CODE)
            gt = ds.GetGeoTransform()
            ds = None

            def xy(c, r):
                return gt[0] + (c + 0.5) * gt[1], gt[3] + (r + 0.5) * gt[5]

            info = {"weeds": piece_info(w), "findings_path": find, "vote_path": vote}
            others = [(7, *xy(224, 45), "weed"), (8, *xy(100, 10), "soil")]  # a second point on the same weed
            res, same = switch_piece(info, *xy(224, 45), "plant", others)
            self.assertEqual(res["state"], "crop")
            self.assertEqual(same, [7])
            ds = gdal.Open(find)
            self.assertNotIn(ds.ReadAsArray()[45, 224], (7, 8))  # the plant is crop in What PPE found
            ds = None
            res, _ = switch_piece(info, *xy(224, 45), "weed", [])  # undo
            self.assertEqual(res["state"], "weed")
            self.assertIsNone(switch_piece({"weeds": None}, 0, 0, "plant")[0])  # labels without weed info
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestV4124(unittest.TestCase):
    def test_scipy_and_gdal_count_the_same_plants(self):
        from osgeo import ogr

        from ppe_qgis import plant_count as pc

        if pc._ndi is None:
            self.skipTest("SciPy not installed")
        tmp = tempfile.mkdtemp()
        try:
            m, _ = rows_field(touching=4, row_weeds=((224, 45), (284, 135)))
            mask = tif(os.path.join(tmp, "m.tif"), m, gdal.GDT_Byte)
            vote = tif(os.path.join(tmp, "v.tif"), m.astype(np.float32), gdal.GDT_Float32)
            out = {}
            before = os.environ.pop("PPE_NO_SCIPY", None)
            self.addCleanup(lambda: os.environ.__setitem__("PPE_NO_SCIPY", before) if before else None)
            for way in ("gdal", "scipy"):
                if way == "gdal":
                    os.environ["PPE_NO_SCIPY"] = "1"
                try:
                    r = pc.count_plants(
                        {
                            "mask_path": mask,
                            "vote_path": vote,
                            "output_dir": os.path.join(tmp, way),
                            "find_rows": True,
                            "min_plant_cm2": 0.05,
                            "join_cm": 5,
                        }
                    )
                finally:
                    os.environ.pop("PPE_NO_SCIPY", None)
                ds = ogr.Open(r["points_path"])
                pts = sorted(
                    (
                        round(f.GetGeometryRef().GetX(), 6),
                        round(f.GetGeometryRef().GetY(), 6),
                        f["status"],
                        f["area_cm2"],
                    )
                    for f in ds.GetLayer()
                )
                ds = None
                out[way] = (r["plants"], r.get("split_by_ppe"), r.get("weeds_not_counted"), pts)
            self.assertEqual(out["gdal"], out["scipy"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _plot_cut_rgb(path, green_plots=(0, 2), size=60, gap=20, n=6):
    """RGB image cut into n plots (nodata between): green plots with green plants, pale plots with thin grey
    plants on bright pink soil."""
    rng = np.random.default_rng(1)
    W = n * (size + gap) + gap
    H = size + 2 * gap
    img = np.zeros((3, H, W), np.float32)
    for k in range(n):
        x0 = gap + k * (size + gap)
        y0 = gap
        if k in green_plots:
            soil = np.array([150, 160, 150], np.float32)
            plant = np.array([70, 140, 80], np.float32)
        else:
            soil = np.array([205, 195, 195], np.float32)
            plant = np.array([150, 152, 146], np.float32)  # grey stems, a little darker and greener than soil
        block = np.ones((size, size, 3), np.float32) * soil
        for r in range(4, size, 10):  # rows of plants, 3 px wide
            block[r: r + 3, 3:-3] = plant
        block += rng.normal(0, 2, block.shape).astype(np.float32)
        img[:, y0: y0 + size, x0: x0 + size] = np.moveaxis(block, 2, 0)
    ds = gdal.GetDriverByName("GTiff").Create(path, W, H, 3, gdal.GDT_Float32)
    ds.SetGeoTransform((300000, 0.01, 0, 3500000, 0, -0.01))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32617)
    ds.SetProjection(srs.ExportToWkt())
    for b in range(3):
        band = ds.GetRasterBand(b + 1)
        band.SetNoDataValue(0)
        band.WriteArray(img[b])
    ds = None
    return path


class TestV4130(unittest.TestCase):
    def test_detect_plots(self):
        from ppe_qgis.native_engine import detect_plots

        cut = np.zeros((100, 400), bool)
        for k in range(6):
            cut[20:80, 10 + 65 * k: 60 + 65 * k] = True
        labels, n = detect_plots(cut)
        self.assertEqual(n, 6)
        self.assertEqual(int(labels[50, 30]), int(labels[50, 35]))
        self.assertEqual(detect_plots(np.ones((100, 400), bool)), (None, 0))  # one field: not cut into plots

    def test_pale_plots_found_and_green_plots_unchanged(self):
        from ppe_qgis.native_engine import NativePPEEngine

        tmp = tempfile.mkdtemp()
        try:
            path = _plot_cut_rgb(os.path.join(tmp, "plots.tif"))
            out = {}
            for mode in ("off", "auto"):
                r = NativePPEEngine().run(
                    {
                        "source_mode": "stacked",
                        "stacked_path": path,
                        "output_dir": os.path.join(tmp, mode),
                        "work_dir": os.path.join(tmp, mode),
                        "weeds": False,
                        "fit_by_plot": mode,
                        "rgb_darkness": mode,
                    }
                )
                ds = gdal.Open(r["vote_path"])
                out[mode] = (ds.ReadAsArray(), r)
                ds = None
            old, new = out["off"][0], out["auto"][0]
            pale = np.s_[20:80, 20 + 80 * 1: 80 + 80 * 1]  # plot 2 (pale)
            stems = np.zeros((60, 60), bool)
            for rr in range(4, 60, 10):
                stems[rr: rr + 3, 3:-3] = True
            self.assertEqual(out["auto"][1]["plots_fitted"], 6)
            self.assertIn("ldark", out["auto"][1]["chosen_layers"])
            self.assertLess(float((old[pale][stems] >= 0.5).mean()), 0.2)  # before: the grey plants are missed
            self.assertGreater(float((new[pale][stems] >= 0.5).mean()), 0.6)  # now they are found
            self.assertLess(float((new[pale][~stems] >= 0.5).mean()), 0.25)  # and the soil stays soil
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestV4140(unittest.TestCase):
    def test_zones_only_when_asked(self):
        from ppe_qgis.native_engine import NativePPEEngine

        tmp = tempfile.mkdtemp()
        try:
            path = _plot_cut_rgb(os.path.join(tmp, "plots.tif"), green_plots=(0, 2, 4), n=8)
            out = {}
            for n in (0, 3):
                out[n] = NativePPEEngine().run(
                    {
                        "source_mode": "stacked",
                        "stacked_path": path,
                        "output_dir": os.path.join(tmp, str(n)),
                        "work_dir": os.path.join(tmp, str(n)),
                        "weeds": False,
                        "zones": n,
                    }
                )
            self.assertEqual(out[0]["zones"], [])
            self.assertEqual(len(out[3]["zones"]), 3)
            self.assertTrue(all(z["wkt"].startswith("MULTIPOLYGON") for z in out[3]["zones"]))
            self.assertEqual(sum(z["plots"] for z in out[3]["zones"]), 8)
            # the zones only add sliders: with plots the vote is the same
            a = gdal.Open(out[0]["vote_path"]).ReadAsArray()
            b = gdal.Open(out[3]["vote_path"]).ReadAsArray()
            self.assertTrue(np.array_equal(a, b))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_whole_field_zones_leave_bare_ground_out(self):
        from ppe_qgis.native_engine import detect_zones

        rng = np.random.default_rng(2)
        H, W = 200, 300
        gli = np.full((H, W), -0.01, np.float32)
        bright = np.full((H, W), 0.7, np.float32) + rng.normal(0, 0.005, (H, W)).astype(np.float32)  # smooth bare
        for r in range(0, 150, 4):  # crop rows in the top 150 rows: texture
            bright[r: r + 2, :] -= 0.2
        gli[:150, :150] = 0.12  # green half of the crop
        gli[:150, 150:] = 0.0  # pale half
        labels, k, bare = detect_zones(gli, bright, np.ones((H, W), bool), 0.25, max_zones=2)
        self.assertEqual(k, 2)
        self.assertTrue(bare)
        self.assertEqual(int(np.median(labels[180:, :])), 3)  # bare ground is its own zone (no darkness there)
        self.assertNotEqual(int(np.median(labels[50:100, 20:120])), int(np.median(labels[50:100, 180:280])))


def _grid_field(alleys=True, size=(400, 560), pix=0.45, angle=6.0, seed=3):
    """A whole field seen from above: crop rows 0.9 m apart, plots 10 m x 25 m, 1.8 m bare alleys between them."""
    rng = np.random.default_rng(seed)
    h, w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64) * pix
    a = np.radians(angle)
    u = x * np.cos(a) + y * np.sin(a)  # along the rows
    v = -x * np.sin(a) + y * np.cos(a)  # across the rows
    # crop rows 0.9 m apart are finer than these cells: they show as canopy texture (noise)
    row = rng.uniform(0, 1, (h, w)) if pix > 0.3 else 0.5 + 0.5 * np.cos(2 * np.pi * v / 0.9)
    gli = 0.03 + 0.12 * row + rng.normal(0, 0.02, (h, w))
    pale = np.floor(v / 11.8) % 3 == 1  # every third strip of plots is pale
    gli[pale] = 0.0 + 0.04 * row[pale] + rng.normal(0, 0.02, pale.sum())
    if alleys:
        alley = ((v % 11.8) < 1.8) | ((u % 26.8) < 1.8)
        gli[alley] = -0.08 + rng.normal(0, 0.01, alley.sum())
    bright = 0.45 - 0.6 * gli + rng.normal(0, 0.03, (h, w))
    return gli.astype(np.float32), bright.astype(np.float32), np.ones((h, w), bool)


class TestV4141(unittest.TestCase):
    def test_plot_grid_found(self):
        from ppe_qgis.native_engine import detect_plot_grid

        gli, bright, valid = _grid_field()
        labels, count = detect_plot_grid(gli, bright, valid, 0.45)
        self.assertIsNotNone(labels)
        self.assertGreaterEqual(count, 30)  # about 7 x 9 whole and part plots
        self.assertEqual(labels.shape, gli.shape)
        # a plot does not cross an alley: the two sides of an across-row alley are different plots
        self.assertGreater(len(np.unique(labels[labels > 0])), 30)

    def test_no_alleys_no_plots(self):
        from ppe_qgis.native_engine import detect_plot_grid

        gli, bright, valid = _grid_field(alleys=False)
        labels, count = detect_plot_grid(gli, bright, valid, 0.45)
        self.assertTrue(labels is None or count < 6)

    def test_small_or_fine_image_no_plots(self):
        from ppe_qgis.native_engine import detect_plot_grid

        gli, bright, valid = _grid_field(size=(40, 56))  # 18 m x 25 m: one plot at most
        self.assertEqual(detect_plot_grid(gli, bright, valid, 0.45)[1], 0)
        # 2 cm pixels over a few metres (close-up image): crop rows must never be taken for alleys
        gli, bright, valid = _grid_field(size=(300, 400), pix=0.02)
        self.assertEqual(detect_plot_grid(gli, bright, valid, 0.02)[1], 0)

    def test_fine_pixels_coarsened(self):
        from ppe_qgis.native_engine import detect_plot_grid

        gli, bright, valid = _grid_field(size=(800, 1120), pix=0.225)
        labels, count = detect_plot_grid(gli, bright, valid, 0.225)
        self.assertIsNotNone(labels)
        self.assertEqual(labels.shape, gli.shape)
        self.assertGreaterEqual(count, 30)


class TestV4142(unittest.TestCase):
    def test_zone_colors(self):
        from ppe_qgis.crop_tools import zone_colors

        cols = zone_colors([False, False, False, False, True])
        self.assertEqual(len(cols), 5)
        self.assertEqual((cols[4].red(), cols[4].green(), cols[4].blue()), (150, 150, 150))  # bare ground grey
        names = {c.name() for c in cols[:4]}
        self.assertEqual(len(names), 4)  # every zone its own colour
        self.assertEqual(len(zone_colors([False] * 12)), 12)

    def test_plot_finder_off_by_default(self):
        import inspect

        from ppe_qgis import native_engine

        src = inspect.getsource(native_engine.NativePPEEngine.run)
        self.assertIn('cfg.get("find_plots", "off")', src)
