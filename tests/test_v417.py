"""4.17.0: Review tab one way at a time, folded slider with zones, busy line, mask on another image, counter layout."""

import os
import shutil
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr

from ppe_qgis.native_engine import NativePPEEngine


def _tif(path, arr, px, dtype, nodata=None):
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32617)
    arr = arr if arr.ndim == 3 else arr[None]
    ds = gdal.GetDriverByName("GTiff").Create(path, arr.shape[2], arr.shape[1], arr.shape[0], dtype)
    ds.SetGeoTransform((500000, px, 0, 3500000, 0, -px))
    ds.SetProjection(srs.ExportToWkt())
    for i in range(arr.shape[0]):
        ds.GetRasterBand(i + 1).WriteArray(arr[i])
        if nodata is not None:
            ds.GetRasterBand(i + 1).SetNoDataValue(nodata)
    ds = None
    return path


class MaskOnAnotherImage(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.mkdtemp()
        m = np.zeros((100, 100), np.uint8)
        m[:, :50] = 1  # left half plant (1 cm pixels, 1 m x 1 m)
        self.mask = _tif(os.path.join(self.temp, "mask.tif"), m, 0.01, gdal.GDT_Byte, 255)

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def _run(self, other):
        return NativePPEEngine().mask_other_image(
            {"other_path": other, "mask_path": self.mask, "export_dir": os.path.join(self.temp, "out")}
        )

    def test_coarser_thermal_gets_plant_share(self):
        other = _tif(os.path.join(self.temp, "thermal.tif"), np.full((2, 10, 10), 30, np.float32), 0.1,
                     gdal.GDT_Float32)
        r = self._run(other)
        self.assertEqual(len(r["bands"]), 2)
        self.assertAlmostEqual(r["plant_pct"], 50.0, places=3)
        frac = gdal.Open(r["fraction_path"]).ReadAsArray()
        self.assertAlmostEqual(float(frac[0, 0]), 1.0)
        self.assertAlmostEqual(float(frac[0, 9]), 0.0)
        band = gdal.Open(r["bands"][0])
        a = band.ReadAsArray()
        nd = band.GetRasterBand(1).GetNoDataValue()
        self.assertTrue((a[:, :5] == 30).all() and (a[:, 5:] == nd).all())

    def test_finer_image_uses_nearest(self):
        other = _tif(os.path.join(self.temp, "ms.tif"), np.full((5, 200, 200), 0.2, np.float32), 0.005,
                     gdal.GDT_Float32)
        r = self._run(other)
        self.assertEqual(len(r["bands"]), 5)
        self.assertEqual(r["fraction_path"], "")
        m = gdal.Open(r["mask_path"]).ReadAsArray()
        self.assertTrue((m[:, :100] == 1).all() and (m[:, 100:] == 0).all())

    def test_other_place_is_refused(self):
        far = np.full((1, 10, 10), 1, np.float32)
        path = os.path.join(self.temp, "far.tif")
        _tif(path, far, 0.1, gdal.GDT_Float32)
        ds = gdal.Open(path, gdal.GA_Update)
        ds.SetGeoTransform((600000, 0.1, 0, 3600000, 0, -0.1))
        ds = None
        with self.assertRaises(ValueError):
            self._run(path)


class ReviewOneWayAtATime(unittest.TestCase):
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

    def test_zones_fold_the_one_slider_and_block_crops(self):
        d = self.d
        tmp = tempfile.mkdtemp()
        try:
            path = _tif(os.path.join(tmp, "vote.tif"), np.zeros((40, 40), np.float32), 1, gdal.GDT_Float32)
            d.result = {"vote_path": path}
            self.assertEqual(d.review_mode(), "one")
            d._one_page_mode()
            self.assertFalse(d.one_slider_box.isHidden())
            self.assertTrue(d.one_folded.isHidden())
            self.assertFalse(d.zones_tip.isHidden())  # 'Try zones' while one slider is used
            box = "POLYGON(({0} 3499960, {1} 3499960, {1} 3500000, {0} 3500000, {0} 3499960))"
            d._drawn_rows = lambda: []
            d._add_zone_rows([{"name": "zone 1", "wkt": box.format(500000, 500020)},
                              {"name": "zone 2", "wkt": box.format(500020, 500040), "bare": True}])
            self.assertEqual(d.review_mode(), "zones")
            self.assertTrue(d.one_slider_box.isHidden())
            self.assertFalse(d.one_folded.isHidden())
            self.assertTrue(d.zones_tip.isHidden())
            self.assertFalse(d.crops_moved_note.isHidden())  # crops page: zones must go first
            self.assertTrue(d.add_crop_button.isHidden())
            self.assertTrue(d.same_threshold.isHidden())
            self.assertTrue(d.zonal_check.isHidden())  # no separate tick: Make zones is the switch
        finally:
            d.result = {}
            shutil.rmtree(tmp, ignore_errors=True)

    def test_busy_line(self):
        d = self.d
        d.set_running(True, "run")
        self.assertFalse(d.busy_label.isHidden())
        self.assertIn("Running PPE", d.busy_label.text())
        d.set_progress(45, "Voting")
        self.assertIn("45 %", d.busy_label.text())
        d.set_running(False, "run")
        self.assertTrue(d.busy_label.isHidden())

    def test_counter_settings_fold_and_export_has_other_image(self):
        d = self.d
        self.assertTrue(d.count_settings.findChild(type(d.count_min)) is not None)
        self.assertFalse(d.other_button.isEnabled())  # until a mask is finalized
        self.assertTrue(d.check_frame.isHidden())


if __name__ == "__main__":
    unittest.main()
