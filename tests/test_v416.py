"""4.16.0: a cleaner Review tab (pinned Finalize, folded Check card, zone colour squares, keyboard sliders)."""

import os
import shutil
import tempfile
import unittest

import numpy as np
from osgeo import gdal, osr


class ReviewTab(unittest.TestCase):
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

    def test_finalize_is_outside_the_scrolling_page(self):
        from qgis.PyQt.QtWidgets import QScrollArea

        d = self.d
        w = d.apply_button
        while w is not None and not isinstance(w, QScrollArea):
            w = w.parentWidget()
        self.assertIsNone(w)  # no scroll area above it: always in view
        self.assertLess(d.widget().minimumSizeHint().width(), 360)  # same limit as the 4.12.2 test (fonts differ)

    def test_check_card_is_folded_and_opens(self):
        d = self.d
        self.assertFalse(d.check_toggle.isChecked())
        self.assertTrue(d.check_body.isHidden())
        d.check_toggle.setChecked(True)
        self.assertFalse(d.check_body.isHidden())

    def test_sliders_take_keyboard_focus(self):
        from qgis.PyQt.QtCore import Qt

        d = self.d
        self.assertEqual(d.threshold_slider.focusPolicy(), Qt.FocusPolicy.StrongFocus)
        self.assertEqual((d.threshold_slider.singleStep(), d.threshold_slider.pageStep()), (1, 5))

    def test_zone_rows_show_their_colour_and_no_redraw(self):
        from ppe_qgis.crop_tools import zone_colors

        d = self.d
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "vote.tif")
            ds = gdal.GetDriverByName("GTiff").Create(path, 40, 40, 1, gdal.GDT_Float32)
            ds.SetGeoTransform((500000, 1, 0, 3500000, 0, -1))
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(32617)
            ds.SetProjection(srs.ExportToWkt())
            ds.GetRasterBand(1).WriteArray(np.zeros((40, 40), np.float32))
            ds = None
            d.result = {"vote_path": path}
            box = "POLYGON(({0} 3499960, {1} 3499960, {1} 3500000, {0} 3500000, {0} 3499960))"
            zones = [
                {"name": "zone 1: palest area", "wkt": box.format(500000, 500020)},
                {"name": "zone 2: bare ground", "wkt": box.format(500020, 500040), "bare": True},
            ]
            d._drawn_rows = lambda: []  # no zone preview job in this test
            d._add_zone_rows(zones)
            self.assertEqual(len(d.crop_rows), 2)
            colors = zone_colors([False, True])
            for row, color in zip(d.crop_rows, colors):
                self.assertTrue(row["draw"].isHidden())
                self.assertTrue(row["remove"].isHidden())
                self.assertFalse(row["swatch"].isHidden())
                self.assertIn(color.name(), row["swatch"].styleSheet())
            self.assertEqual(d.review_bar.currentIndex(), 1)
        finally:
            d.result = {}
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
