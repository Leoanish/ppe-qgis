"""Diagnostic log for support (4.16.1).

One plain-text file a user can save and send: plugin, QGIS, GDAL/PROJ and system versions, the chosen image(s)
and the finalized mask (size, CRS, pixel grid, sidecar files), the panel's settings, Python errors PPE met in this
QGIS session, the Processing log and the last job logs written beside the outputs."""

import glob
import os
import platform
import sys
import traceback
from collections import deque
from datetime import datetime

from .version import PLUGIN_VERSION

_ERRORS = deque(maxlen=40)  # (time, text) of Python errors and PPE messages seen in this session
_HOOK = {"previous": None, "installed": False, "log": None}
_LOG_TAGS = ("python error", "python warning", "plant pixel extractor", "ppe")


def record(text):
    """Keep a message (an error text or a traceback) for the next diagnostic log."""
    text = str(text or "").strip()
    if text:
        _ERRORS.append((datetime.now().strftime("%Y-%m-%d %H:%M:%S"), text))


def recorded():
    return list(_ERRORS)


def _excepthook(kind, value, tb):
    try:
        text = "".join(traceback.format_exception(kind, value, tb))
        if "ppe_qgis" in text or "plant pixel" in text.lower():
            record("Uncaught Python error:\n" + text)
    except Exception as err:  # never let the hook itself fail: QGIS must still get the error
        sys.stderr.write("PPE diagnostics could not record an error: {}\n".format(err))
    previous = _HOOK["previous"] or sys.__excepthook__
    previous(kind, value, tb)


def _log_received(message, tag, level):
    try:
        if str(tag or "").strip().lower() in _LOG_TAGS and ("ppe_qgis" in str(message) or "ppe" in str(tag).lower()
                                                            or "plant pixel" in str(tag).lower()):
            record("[{}] {}".format(tag, message))
    except Exception as err:  # a log message that cannot be read must not break QGIS's message log
        sys.stderr.write("PPE diagnostics could not read a log message: {}\n".format(err))


def install():
    """Start recording PPE's Python errors (the excepthook is chained: QGIS still shows its own message)."""
    if _HOOK["installed"]:
        return
    _HOOK["previous"] = sys.excepthook
    sys.excepthook = _excepthook
    try:
        from qgis.core import QgsApplication

        log = QgsApplication.messageLog()
        log.messageReceived.connect(_log_received)
        _HOOK["log"] = log
    except Exception:
        _HOOK["log"] = None
    _HOOK["installed"] = True


def uninstall():
    if not _HOOK["installed"]:
        return
    if sys.excepthook is _excepthook:
        sys.excepthook = _HOOK["previous"] or sys.__excepthook__
    if _HOOK["log"] is not None:
        try:
            _HOOK["log"].messageReceived.disconnect(_log_received)
        except (TypeError, RuntimeError) as err:  # already disconnected, or the log is gone
            sys.stderr.write("PPE diagnostics: message log was already disconnected ({})\n".format(err))
    _HOOK.update(previous=None, installed=False, log=None)


def environment_lines():
    lines = ["PPE plugin version: {}".format(PLUGIN_VERSION)]
    try:
        from qgis.core import Qgis

        lines.append("QGIS: {} ({})".format(Qgis.version(), getattr(Qgis, "devVersion", lambda: "")() or ""))
    except Exception as err:
        lines.append("QGIS: unknown ({})".format(err))
    try:
        from qgis.PyQt.QtCore import QT_VERSION_STR, PYQT_VERSION_STR

        lines.append("Qt: {} · PyQt: {}".format(QT_VERSION_STR, PYQT_VERSION_STR))
    except ImportError as err:
        lines.append("Qt: unknown ({})".format(err))
    try:
        from osgeo import gdal, osr

        proj = ".".join(
            str(f()) for f in (osr.GetPROJVersionMajor, osr.GetPROJVersionMinor, osr.GetPROJVersionMicro)
        )
        lines.append("GDAL: {} · PROJ: {}".format(gdal.__version__, proj))
    except Exception as err:
        lines.append("GDAL/PROJ: unknown ({})".format(err))
    for name in ("numpy", "scipy"):
        try:
            module = __import__(name)
            lines.append("{}: {}".format(name, getattr(module, "__version__", "?")))
        except Exception:
            lines.append("{}: not installed".format(name))
    lines.append("Python: {}".format(sys.version.split()[0]))
    lines.append("System: {} ({})".format(platform.platform(), platform.machine()))
    lines.append("Processors: {}".format(os.cpu_count()))
    return lines


def raster_lines(path, label="Raster"):
    """Size, bands, CRS and pixel grid of a raster, and the sidecar files that can change how GDAL reads it."""
    if not path:
        return []
    lines = ["{}: {}".format(label, path)]
    if not os.path.exists(path):
        return lines + ["  (file not found)"]
    try:
        from osgeo import gdal

        from .native_engine import crs_label

        lines.append("  file size: {:.1f} MB".format(os.path.getsize(path) / 1e6))
        sidecars = [os.path.basename(p) for p in glob.glob(glob.escape(path) + ".*") + glob.glob(
            glob.escape(os.path.splitext(path)[0]) + ".*") if p != path and not p.endswith((".tif", ".tiff"))]
        if sidecars:
            lines.append("  sidecar files: {}".format(", ".join(sorted(set(sidecars)))))
        ds = gdal.Open(path)
        if ds is None:
            return lines + ["  GDAL could not open it"]
        band = ds.GetRasterBand(1)
        lines.append(
            "  {} x {} px, {} band(s), {}, driver {}".format(
                ds.RasterXSize, ds.RasterYSize, ds.RasterCount, gdal.GetDataTypeName(band.DataType),
                ds.GetDriver().ShortName,
            )
        )
        lines.append("  nodata: {}".format(band.GetNoDataValue()))
        descriptions = [ds.GetRasterBand(i).GetDescription() for i in range(1, min(ds.RasterCount, 12) + 1)]
        if any(descriptions):
            lines.append("  band names: {}".format(", ".join(d or "-" for d in descriptions)))
        lines.append("  geotransform: {}".format(tuple(ds.GetGeoTransform())))
        lines.append("  area or point: {}".format(ds.GetMetadataItem("AREA_OR_POINT") or "-"))
        wkt = ds.GetProjection()
        lines.append("  CRS: {}".format(crs_label(wkt)))
        lines.append("  CRS WKT: {}".format(wkt or "-"))
    except Exception as err:
        lines.append("  could not read: {}".format(err))
    return lines


def grid_lines(mask_path, image_path):
    """How the finalized mask's grid compares with the image's (the check run before an export)."""
    if not (mask_path and image_path and os.path.exists(mask_path) and os.path.exists(image_path)):
        return []
    try:
        from osgeo import gdal

        from .native_engine import grid_match

        info = grid_match(gdal.Open(mask_path), gdal.Open(image_path))
        return [
            "Mask vs image: same grid: {}, same CRS: {}, overlap: {}".format(
                info["same_grid"], info["crs_same"], info["overlaps"]
            ),
            "  " + info["grid_note"],
        ] + (["  " + info["crs_note"]] if info["crs_note"] else [])
    except Exception as err:
        return ["Mask vs image: could not compare ({})".format(err)]


def _tail(path, n=600):
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError as err:
        return ["(could not read: {})".format(err)]
    return (["… ({} earlier lines left out)".format(len(lines) - n)] if len(lines) > n else []) + lines[-n:]


def job_logs(folders, newest=3):
    """The newest PPE job logs (ppe_YYYYMMDD_HHMMSS.log) in the logs folder of each output folder."""
    found = set()
    for folder in folders:
        if folder:
            found.update(glob.glob(os.path.join(glob.escape(folder), "logs", "ppe_*.log")))
    return sorted(found, key=lambda p: os.path.getmtime(p), reverse=True)[:newest]


def build_report(state):
    """The diagnostic log as text. state: config (dict), result (dict), log_text, goal, tab, last_error."""
    config = state.get("config") or {}
    result = state.get("result") or {}
    out = [
        "Plant Pixel Extractor · diagnostic log",
        "Written: {}".format(datetime.now().isoformat(timespec="seconds")),
        "Send this file to the PPE author with a short note of what you did. It holds file paths and settings,",
        "but no image data.",
        "",
        "== Computer and software ==",
    ]
    out += environment_lines()
    out += ["", "== Panel =="]
    out.append("Goal: {} · tab: {}".format(state.get("goal") or "-", state.get("tab") or "-"))
    if state.get("last_error"):
        out += ["Last error shown:", "  " + str(state["last_error"]).replace("\n", "\n  ")]
    keys = ("source_mode", "ortho_type", "rgb_order", "output_dir", "work_dir", "zones", "plot_path", "threads")
    for key in keys:
        if config.get(key) not in (None, "", {}):
            out.append("{}: {}".format(key, config[key]))
    out += ["", "== Image =="]
    image = config.get("stacked_path") if config.get("source_mode") == "stacked" else ""
    if image:
        out += raster_lines(image, "Image")
    else:
        files = list((config.get("bands") or {}).values()) or list((config.get("folder_bands") or {}).values())
        if config.get("folder_path"):
            out.append("Band folder: {}".format(config["folder_path"]))
        for i, path in enumerate(files[:6]):
            out += raster_lines(path, "Band file {}".format(i + 1))
        image = files[0] if files else ""
    out += ["", "== PPE result on screen =="]
    for key in ("run_dir", "vote_path", "mask_path", "zone_path", "findings_path", "threshold", "canopy_pct"):
        if result.get(key) not in (None, ""):
            out.append("{}: {}".format(key, result[key]))
    if result.get("vote_path"):
        out += raster_lines(result["vote_path"], "Vote raster")
    if result.get("mask_path"):
        out += raster_lines(result["mask_path"], "Finalized mask")
        out += grid_lines(result["mask_path"], image)
    out += ["", "== Python errors and PPE messages in this QGIS session =="]
    errors = recorded()
    out += ["{}  {}".format(t, text) for t, text in errors] or ["(none recorded)"]
    out += ["", "== Processing log (panel) =="]
    out += (state.get("log_text") or "(empty)").splitlines()
    folders = {config.get("output_dir"), config.get("output_root"), result.get("run_dir")}
    if result.get("mask_path"):
        folders.add(os.path.dirname(result["mask_path"]))
    for path in job_logs(folders):
        out += ["", "== Job log: {} ==".format(path)]
        out += _tail(path)
    return "\n".join(str(line) for line in out) + "\n"


def write_report(path, state):
    text = build_report(state)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def default_name():
    return "PPE_diagnostic_log_{}.txt".format(datetime.now().strftime("%Y%m%d_%H%M%S"))
