"""4.16.1: export accepts a mask whose CRS is worded differently; a mask on another grid is resampled; the
diagnostic log."""

import os
import sys
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr

from ppe_qgis.native_engine import NativePPEEngine, grid_match, same_crs

GT = (300000.123456789, 0.05, 0, 3500000.987654321, 0, -0.05)


def _utm(zone=17):
    s = osr.SpatialReference()
    s.ImportFromEPSG(32600 + zone)
    return s.ExportToWkt()


def _local():
    s = osr.SpatialReference()
    s.SetFromUserInput(
        'ENGCRS["unnamed",EDATUM["unknown"],CS[Cartesian,2],AXIS["easting",east,ORDER[1],LENGTHUNIT["metre",1]],'
        'AXIS["northing",north,ORDER[2],LENGTHUNIT["metre",1]]]'
    )
    return s.ExportToWkt()


def _esri():
    s = osr.SpatialReference()
    s.ImportFromEPSG(32617)
    s.MorphToESRI()
    return s.ExportToWkt()


def make_image(path, wkt, aux=True, size=40):
    """An RGB image: green plants on the left half, soil on the right; the CRS goes into a .aux.xml when aux."""
    ds = gdal.GetDriverByName("GTiff").Create(
        path, size, size, 3, gdal.GDT_Byte, options=["PROFILE=BASELINE"] if aux else []
    )
    ds.SetGeoTransform(GT)
    ds.SetProjection(wkt)
    rgb = [np.full((size, size), v, np.uint8) for v in (150, 120, 100)]
    rgb[0][:, : size // 2], rgb[1][:, : size // 2], rgb[2][:, : size // 2] = 40, 160, 40
    for i, a in enumerate(rgb):
        ds.GetRasterBand(i + 1).WriteArray(a)
        ds.GetRasterBand(i + 1).SetColorInterpretation(gdal.GCI_RedBand + i)
    ds = None


def make_mask_like_ppe(image, folder, shift_px=0):
    """vote from the image, mask from the vote, as Run and Finalize write them (SetProjection of the template)."""
    src = gdal.Open(image)
    vote = os.path.join(folder, "vote.tif")
    out = gdal.GetDriverByName("GTiff").Create(vote, src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Float32)
    gt = list(src.GetGeoTransform())
    gt[0] += shift_px * gt[1]
    out.SetGeoTransform(gt)
    out.SetProjection(src.GetProjection())
    out = None
    v = gdal.Open(vote)
    mask = os.path.join(folder, "mask.tif")
    out = gdal.GetDriverByName("GTiff").Create(mask, v.RasterXSize, v.RasterYSize, 1, gdal.GDT_Byte)
    out.SetGeoTransform(v.GetGeoTransform())
    out.SetProjection(v.GetProjection())
    a = np.zeros((v.RasterYSize, v.RasterXSize), np.uint8)
    a[:, : v.RasterXSize // 2 - shift_px] = 1
    out.GetRasterBand(1).WriteArray(a)
    out.GetRasterBand(1).SetNoDataValue(255)
    out = None
    return mask


class MaskGrid(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    def _export(self, image, mask):
        return NativePPEEngine().export_plant_only(
            {
                "action": "export_bands",
                "source_mode": "stacked",
                "stacked_path": image,
                "ortho_type": "rgb",
                "mask_path": mask,
                "export_dir": os.path.join(self.temp.name, "export"),
            }
        )

    def test_crs_worded_differently_after_geotiff_round_trip_exports(self):
        for name, wkt in (("local", _local()), ("esri", _esri())):
            image = os.path.join(self.temp.name, name + ".tif")
            make_image(image, wkt)
            mask = make_mask_like_ppe(image, self.temp.name)
            # the situation of the report: same grid, CRS text differs
            self.assertNotEqual(gdal.Open(mask).GetProjection(), gdal.Open(image).GetProjection())
            self.assertTrue(grid_match(gdal.Open(mask), gdal.Open(image))["same_grid"])
            result = self._export(image, mask)
            self.assertTrue(result["products"], name)

    def test_mask_on_a_shifted_grid_is_resampled(self):
        image = os.path.join(self.temp.name, "img.tif")
        make_image(image, _utm(), aux=False)
        mask = make_mask_like_ppe(image, self.temp.name, shift_px=3)
        self.assertFalse(grid_match(gdal.Open(mask), gdal.Open(image))["same_grid"])
        result = self._export(image, mask)
        red = next(p for k, p in result["products"].items() if "red" in k.lower() and str(p).endswith(".tif"))
        out = gdal.Open(red)
        a = out.GetRasterBand(1).ReadAsArray()
        nd = out.GetRasterBand(1).GetNoDataValue()
        plant = a != nd
        # mask columns 0-16 lie on image columns 3-19; image columns 0-2 are outside the mask
        self.assertTrue(plant[:, 3:20].all())
        self.assertFalse(plant[:, :3].any())
        self.assertFalse(plant[:, 20:].any())

    def test_mask_of_another_place_is_refused_clearly(self):
        image = os.path.join(self.temp.name, "img.tif")
        make_image(image, _utm(), aux=False)
        mask = make_mask_like_ppe(image, self.temp.name, shift_px=1000)
        with self.assertRaises(ValueError) as ctx:
            self._export(image, mask)
        self.assertIn("does not cover this image", str(ctx.exception))

    def test_same_crs(self):
        self.assertTrue(same_crs(_utm(), _esri()))
        self.assertTrue(same_crs(_utm(), ""))
        self.assertFalse(same_crs(_utm(17), _utm(16)))
        self.assertFalse(same_crs(_utm(17), _local()))


class DiagnosticLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def setUp(self):
        from qgis.testing.mocked import get_iface

        import ppe_qgis

        self.temp = tempfile.TemporaryDirectory()
        self.plugin = ppe_qgis.classFactory(get_iface())
        self.plugin.initGui()
        self.plugin.run()
        self.d = self.plugin.dock

    def tearDown(self):
        self.plugin.unload()
        self.temp.cleanup()

    def test_report_holds_versions_image_mask_and_errors(self):
        from ppe_qgis import diagnostics

        image = os.path.join(self.temp.name, "field.tif")
        make_image(image, _local())
        mask = make_mask_like_ppe(image, self.temp.name)
        logs = os.path.join(self.temp.name, "out", "logs")
        os.makedirs(logs)
        with open(os.path.join(logs, "ppe_20261205_135213.log"), "w") as f:
            f.write("Validating source imagery and finalized mask\n")
        diagnostics.record("Error shown: test error")
        text = diagnostics.build_report(
            {
                "config": {"source_mode": "stacked", "stacked_path": image,
                           "output_dir": os.path.join(self.temp.name, "out")},
                "result": {"mask_path": mask},
                "log_text": "line one",
                "goal": "Plant mask",
            }
        )
        for needle in ("PPE plugin version", "QGIS:", "GDAL:", "PROJ:", "System:", "40 x 40 px",
                       "sidecar files: field.tif.aux.xml", "Mask vs image: same grid: True", "test error",
                       "line one", "Validating source imagery"):
            self.assertIn(needle, text)

    def test_dock_saves_the_log_and_the_hook_records_ppe_errors(self):
        from ppe_qgis import diagnostics

        self.assertEqual(len(self.d.diagnostic_buttons), 2)  # Run and Export tabs
        self.d.append_log("hello from the run")
        path = self.d.save_diagnostic_log(os.path.join(self.temp.name, "diag.txt"))
        with open(path, encoding="utf-8") as f:
            self.assertIn("hello from the run", f.read())
        try:
            raise RuntimeError("boom in ppe_qgis")
        except RuntimeError:
            info = sys.exc_info()
        seen = []
        previous = diagnostics._HOOK["previous"]
        diagnostics._HOOK["previous"] = lambda *a: seen.append(a)
        try:
            diagnostics._excepthook(*info)
        finally:
            diagnostics._HOOK["previous"] = previous
        self.assertTrue(seen)  # QGIS's own handler still runs
        self.assertIn("boom in ppe_qgis", diagnostics.recorded()[-1][1])


if __name__ == "__main__":
    unittest.main()


class GoalLayout(unittest.TestCase):
    """4.16.1: tabs 1-3 are shared, but a goal change shows on them (steps line, titles, Finalize button)."""

    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def setUp(self):
        from qgis.testing.mocked import get_iface

        import ppe_qgis

        self.plugin = ppe_qgis.classFactory(get_iface())
        self.plugin.initGui()
        self.plugin.run()
        self.d = self.plugin.dock

    def tearDown(self):
        self.plugin.unload()

    def _tabs(self):
        return [self.d.tabs.tabText(i) for i in range(self.d.tabs.count())]

    def test_each_goal_has_its_own_tabs_and_texts(self):
        d = self.d
        d.goal.setCurrentIndex(d.goal.findData("count"))
        self.assertEqual(self._tabs(), ["1 Image", "2 Run", "3 Review", "4 Count", "5 Batch"])
        self.assertIn("Count", d.goal_steps.text())
        self.assertIn("count", d.apply_button.text())
        self.assertIn("count", d.review_title.text())
        d.goal.setCurrentIndex(d.goal.findData("mask"))
        self.assertEqual(self._tabs(), ["1 Image", "2 Run", "3 Review", "4 Export", "5 Plots", "6 Batch"])
        self.assertEqual(d.apply_button.text(), "Finalize mask")
        d.goal.setCurrentIndex(d.goal.findData("labels"))
        self.assertEqual(self._tabs(), ["1 Image", "2 Labels"])

    def test_finalized_mask_goes_to_the_new_goals_step(self):
        d = self.d
        d.tabs.setCurrentIndex(2)
        d.result = {"mask_path": "/tmp/x.tif"}
        d.goal.setCurrentIndex(d.goal.findData("count"))
        self.assertEqual(d.tabs.tabText(d.tabs.currentIndex()), "4 Count")
        d.result = {}
        d.goal.setCurrentIndex(d.goal.findData("mask"))
        d.tabs.setCurrentIndex(2)
        d.goal.setCurrentIndex(d.goal.findData("training"))
        self.assertEqual(d.tabs.tabText(d.tabs.currentIndex()), "3 Review")  # nothing finalized: stays


class QuickCount(unittest.TestCase):
    """4.16.1: Quick count runs PPE, finalizes at the suggested threshold and counts, in one click."""

    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def test_one_click_count(self):
        import time

        from qgis.PyQt.QtWidgets import QApplication
        from qgis.testing.mocked import get_iface

        import ppe_qgis
        from test_v43 import field, tif

        root = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        img, _p, _w = field()
        path = tif(os.path.join(root, "f.tif"), img, gdal.GDT_Float32)
        plugin = ppe_qgis.classFactory(get_iface())
        plugin.initGui()
        plugin.run()
        self.addCleanup(plugin.unload)
        d = plugin.dock
        self.assertFalse(d.count_now_button.isVisibleTo(d))  # Plant mask goal: hidden
        d.goal.setCurrentIndex(d.goal.findData("count"))
        self.assertTrue(d.count_now_button.isVisibleTo(d))
        d.stacked_path.setText(path)
        d.output_path.setText(os.path.join(root, "out"))
        d.work_path.setText(os.path.join(root, "work"))
        d.count_now_button.click()
        seen, start = [], time.time()
        while time.time() - start < 240:
            QApplication.processEvents()
            time.sleep(0.02)
            if not seen or seen[-1] != plugin.current_action:
                seen.append(plugin.current_action)
            if plugin.current_action == "count" and not plugin.runner.is_running and not d.chain:
                break
        QApplication.processEvents()
        self.assertEqual(seen, ["run", "apply", "count"])
        self.assertTrue(d.result.get("mask_path"))
        self.assertEqual(d.tabs.tabText(d.tabs.currentIndex()), "4 Count")
        self.assertIn("36 plants counted", d.count_status.text())  # 4 rows x 9 plants


class LocalCrsOnTheMap(unittest.TestCase):
    """4.16.1: a Pix4D image with a local (engineering) CRS in a WGS 84 project: the project takes the image's CRS
    instead of QGIS showing 'No transform is available ... (code 4096)'."""

    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def test_project_takes_a_local_crs_but_keeps_a_convertible_one(self):
        from qgis.core import QgsCoordinateReferenceSystem, QgsProject, QgsRasterLayer

        from ppe_qgis.layer_utils import match_project_crs

        temp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(temp, ignore_errors=True))
        project = QgsProject.instance()
        for name, wkt, changes in (("local.tif", _local(), True), ("utm.tif", _utm(), False)):
            path = os.path.join(temp, name)
            make_image(path, wkt, aux=False)
            project.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
            layer = QgsRasterLayer(path, name, "gdal")
            self.assertEqual(match_project_crs(layer), changes, name)
            self.assertEqual(project.crs() == layer.crs(), changes, name)


class UtmForLocalCrs(unittest.TestCase):
    """4.16.1: a local-CRS image with UTM numbers can be read as a chosen UTM zone (through a VRT; file unchanged)."""

    @classmethod
    def setUpClass(cls):
        from qgis.testing import start_app

        start_app()

    def setUp(self):
        from qgis.testing.mocked import get_iface

        import ppe_qgis

        self.temp = tempfile.mkdtemp()
        self.plugin = ppe_qgis.classFactory(get_iface())
        self.plugin.initGui()
        self.plugin.run()
        self.d = self.plugin.dock
        self.d._request_preview = lambda: None  # no background preview thread in this test

    def tearDown(self):
        self.d._undo_utm_zone()
        self.plugin.unload()
        __import__("shutil").rmtree(self.temp, ignore_errors=True)

    def test_choose_a_zone(self):
        d = self.d
        path = os.path.join(self.temp, "pix4d.tif")
        make_image(path, _local(), aux=False)
        self.assertEqual(d.local_crs_info(path), (True, True))
        d.source_mode.setCurrentIndex(d.source_mode.findData("stacked"))
        d.stacked_path.setText(path)
        d.work_path.setText(os.path.join(self.temp, "work"))
        d._show_crs_fix()
        self.assertTrue(d.crs_box.isVisibleTo(d) or not d.isVisible())
        self.assertFalse(d.crs_use.isHidden())
        d.crs_zone.setCurrentIndex(d.crs_zone.findData(32617))
        d._use_utm_zone()
        cfg = d.build_config("run")
        self.assertTrue(cfg["stacked_path"].endswith("_epsg32617.vrt"))
        self.assertEqual(cfg["georef_from"], path)
        srs = osr.SpatialReference(wkt=gdal.Open(cfg["stacked_path"]).GetProjection())
        self.assertEqual(srs.GetAuthorityCode(None), "32617")
        self.assertTrue(osr.SpatialReference(wkt=gdal.Open(path).GetProjection()).IsLocal())  # original unchanged
        self.assertTrue(d.crs_use.isHidden() and not d.crs_undo.isHidden())
        d._undo_utm_zone()
        self.assertEqual(d.build_config("run")["stacked_path"], path)
        utm = os.path.join(self.temp, "utm.tif")
        make_image(utm, _utm(), aux=False)
        self.assertEqual(d.local_crs_info(utm)[0], False)
