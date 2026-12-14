"""Native NumPy/GDAL implementation of PPE's proven classic Method 1 workflow."""

import logging
import csv
import json
import math
import threading
import os
import re
import shutil
import time
from datetime import datetime

import numpy as np
from osgeo import gdal, ogr, osr
from .version import PLUGIN_VERSION

_LOG = logging.getLogger(__name__)  # errors PPE deliberately ignores are kept here (debug level)

gdal.UseExceptions()

NODATA = -9999.0
CANONICAL = ("blue", "green", "red", "re", "nir")
SENSORS = {
    "micasense_rededge": CANONICAL,
    "dji_p4m": CANONICAL,
    "altum": ("blue", "green", "red", "nir", "re"),
}
HSI_WINDOWS = {
    "blue": (450.0, 520.0),
    "green": (520.0, 600.0),
    "red": (630.0, 690.0),
    "re": (700.0, 750.0),
    "nir": (780.0, 900.0),
}

# name: (required bands, polarity). Formulas are centralized in compute_vi().
VI_META = {
    "ndvi": (("nir", "red"), 1),
    "gndvi": (("nir", "green"), 1),
    "ndre": (("nir", "re"), 1),
    "savi": (("nir", "red"), 1),
    "osavi": (("nir", "red"), 1),
    "msavi": (("nir", "red"), 1),
    "evi": (("nir", "red", "blue"), 1),
    "evi2": (("nir", "red"), 1),
    "cigreen": (("nir", "green"), 1),
    "cire": (("nir", "re"), 1),
    "clre": (("nir", "re"), 1),
    "vari": (("red", "green", "blue"), 1),
    "exg": (("red", "green", "blue"), 1),
    "ngrdi": (("red", "green"), 1),
    "nirv": (("nir", "red"), 1),
    "rvi": (("nir", "red"), 1),
    "msr": (("nir", "red"), 1),
    "rdvi": (("nir", "red"), 1),
    "dvi": (("nir", "re"), 1),
    "psri": (("red", "green", "re"), -1),
    "tvi": (("nir", "red", "green"), 1),
    "mcari": (("re", "red", "green"), 1),
    "tcari": (("re", "red", "green"), 1),
    "gli": (("red", "green", "blue"), 1),
    "brightness": (("red", "green", "blue"), -1),
    "sr": (("nir", "red"), 1),
    "ndwi": (("green", "nir"), -1),
    "grvi": (("green", "red"), 1),
    "rgri": (("red", "green"), -1),
    "arvi": (("nir", "red", "blue"), 1),
    "ndrer": (("re", "red"), 1),
}

# The PPE framework (as first designed, restored in 3.7.0):
#   1. candidate layers are ranked by how widely their values are spread over the field;
#   2. the top layers are each split into soil and plant by four methods
#      (Otsu, CDF knee, k-means, multi-Otsu);
#   3. every layer x method result is one vote, and the vote fraction is thresholded.
#
# Three repairs keep step 1 honest.
#   * Spread is measured without units (see unit_free_spread), so an index that simply runs
#     on bigger numbers cannot win.
#   * Only normalised-difference indices are candidates. They have no units, so they keep
#     their value on any reflectance scale; difference indices (ExG, DVI, TVI, MCARI, TCARI,
#     NIRv, RDVI) and indices with a fixed constant (SAVI, OSAVI, MSAVI, EVI, EVI2) do not.
#     Simple ratios (SR/RVI, MSR, CIre, CIgreen, GRVI, RGRI) rank pixels in exactly the same
#     order as their normalised-difference twin but pile most pixels at the low end with a
#     long tail, and thresholds on that tail cut weak plants (on the Tifton test field Otsu
#     on RVI kept 39 % of the low-vigour plant pixels, Otsu on NDVI kept 100 %).
#   * Indices built from the same pair of bands carry the same information, so they are
#     grouped and only the highest-spread member of a group can be chosen. That replaces the
#     old correlation filter and guarantees the chosen layers look at different parts of the
#     spectrum.
# Every other index is still calculated and exported; it just never votes.
VI_GROUPS = {
    "nir_red": ("ndvi", "arvi"),
    "nir_red_edge": ("ndre",),
    "nir_green": ("gndvi",),
    "red_edge_red": ("ndrer",),
    "visible": ("gli", "ngrdi", "vari"),
}
VI_DOMAINS = VI_GROUPS  # older name, kept so existing scripts keep working
MAX_LAYERS = 3  # the classic PPE design: the three highest-spread layers vote
METHOD_NAMES = ("otsu", "cdf", "kmeans", "multiotsu")
ALGAE_GUARD_SHARE = 0.25  # see _fit_algae_guard
WEAK_GREEN = 0.02  # colour guard: below this plants are barely greener than soil
NON_VOTING = frozenset(VI_META) - frozenset(name for members in VI_GROUPS.values() for name in members)


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype=np.float32), where=np.abs(b) > 1e-12)


def compute_vi(name, b):
    n, r, g = b.get("nir"), b.get("red"), b.get("green")
    u, e = b.get("blue"), b.get("re")
    with np.errstate(invalid="ignore", over="ignore"):
        return {
            "ndvi": lambda: _ratio(n - r, n + r),
            "gndvi": lambda: _ratio(n - g, n + g),
            "ndre": lambda: _ratio(n - e, n + e),
            "savi": lambda: _ratio(1.5 * (n - r), n + r + 0.5),
            "osavi": lambda: _ratio(1.16 * (n - r), n + r + 0.16),
            "msavi": lambda: (2 * n + 1 - np.sqrt(np.maximum(0, (2 * n + 1) ** 2 - 8 * (n - r)))) / 2,
            "evi": lambda: 2.5 * _ratio(n - r, n + 6 * r - 7.5 * u + 1),
            "evi2": lambda: 2.5 * _ratio(n - r, n + 2.4 * r + 1),
            "cigreen": lambda: _ratio(n, g) - 1,
            "cire": lambda: _ratio(n, e) - 1,
            "clre": lambda: _ratio(n, e) - 1,
            "vari": lambda: _ratio(g - r, g + r - u),
            "exg": lambda: 2 * g - r - u,
            "ngrdi": lambda: _ratio(g - r, g + r),
            "nirv": lambda: n * _ratio(n - r, n + r),
            "rvi": lambda: _ratio(n, r),
            "msr": lambda: _ratio(_ratio(n, r) - 1, np.sqrt(np.maximum(0, _ratio(n, r) + 1))),
            "rdvi": lambda: _ratio(n - r, np.sqrt(np.maximum(0, n + r))),
            "dvi": lambda: n - e,
            "cvi": lambda: _ratio(n, e) * _ratio(r, g),
            "psri": lambda: _ratio(r - g, e),
            "tvi": lambda: 0.5 * (120 * (n - g) - 200 * (r - g)),
            "mcari": lambda: ((e - r) - 0.2 * (e - g)) * _ratio(e, r),
            "tcari": lambda: 3 * ((e - r) - 0.2 * (e - g)) * _ratio(e, r),
            "gli": lambda: _ratio(2 * g - r - u, 2 * g + r + u),
            "brightness": lambda: (r + g + u) / 3,
            "sr": lambda: _ratio(n, r),
            "ndwi": lambda: _ratio(g - n, g + n),
            "grvi": lambda: _ratio(g, r),
            "rgri": lambda: _ratio(r, g),
            "arvi": lambda: _ratio(n - (2 * r - u), n + (2 * r - u)),
            "ndrer": lambda: _ratio(e - r, e + r),
        }[name]().astype(np.float32, copy=False)


THERMAL_WORDS = ("thermal", "lwir", "tir", "temp", "temperature", "celsius", "kelvin", "radiometric")


def is_thermal_name(name):
    """True for a thermal band or file (FLIR, Altum LWIR, H20T...). Thermal bands measure
    temperature, not reflectance, so PPE never uses them as a colour band."""
    tokens = re.split(r"[^a-z0-9]+", os.path.basename(str(name)).lower())
    return any(token in THERMAL_WORDS for token in tokens)


def infer_band(filename):
    """Which band a file or band name refers to: blue, green, red, re (red edge) or nir.

    Recognises plain words (blue, green, red, red edge, nir) as written by Pix4D, Agisoft and
    most pipelines, and the short names cameras use: Parrot Sequoia (GRE, RED, REG, NIR),
    DJI multispectral (MS_G, MS_R, MS_RE, MS_NIR), MicaSense (Blue, Green, Red, Red edge, NIR).
    A wavelength in the name (e.g. "band_717nm") is used when no word matches. Thermal bands
    and anything unrecognised return None, so they are left out.
    """
    base = os.path.splitext(os.path.basename(str(filename)))[0].lower()
    if not base or is_thermal_name(base):
        return None
    tokens = [t for t in re.split(r"[^a-z0-9]+", base) if t]
    joined = "_" + "_".join(tokens) + "_"
    # Every place a band word occurs, with where it ends. When a name holds several (the camera
    # "MicaSense RedEdge-P" in "..._RedEdge-P_..._blue.tif"), the one nearest the end is the band:
    # pipelines add the band last. Equal positions keep the order nir, re, green, blue, red.
    patterns = (
        ("nir", r"near_?infra_?red|_(?:nir|nir1|nir2|nearir)_|nir"),
        ("re", r"rededge|_red_edge_|_(?:re|reg|rde|edge)_"),
        ("green", r"_(?:green|grn|gre)_|green|_ms_g_"),
        ("blue", r"_(?:blue|blu)_|blue|_ms_b_"),
        ("red", r"_(?:red|rd)_|_ms_r_"),
    )
    found = []
    for rank, (slot, pattern) in enumerate(patterns):
        compiled = re.compile(pattern)
        # try every start position, so matches that overlap (the "_" between words) all count
        ends = [m.end() for m in (compiled.match(joined, i) for i in range(len(joined))) if m]
        if ends:
            found.append((max(ends), -rank, slot))
    if found:
        return max(found)[2]
    hit = re.search(r"(?<!\d)(\d{3,4})\s*nm", base)
    if hit:
        wl = float(hit.group(1))
        for slot, (lo, hi) in (
            ("blue", (420, 510)),
            ("green", (510, 590)),
            ("red", (620, 690)),
            ("re", (690, 760)),
            ("nir", (760, 1000)),
        ):
            if lo <= wl < hi:
                return slot
    return None


# Band order for a 3-band file whose bands carry no names, colour tags or wavelengths.
THREE_BAND_ORDERS = {
    "rgb": ("red", "green", "blue"),
    "bgr": ("blue", "green", "red"),
    "nir_re_red": ("nir", "re", "red"),
    "nir_red_green": ("nir", "red", "green"),
}
BAND_LABELS = {"blue": "blue", "green": "green", "red": "red", "re": "red edge", "nir": "NIR"}


def scan_band_folder(folder):
    """Every GeoTIFF in a band folder, with the band PPE would read from it and why a file would
    not be used. Reads file names and metadata only (no pixels). The panel shows this list so the
    user can tick the files that really are bands.

    Returns {"files": [{"path", "file", "band", "use", "note", "size"}], "other_files": n} where
    band is blue/green/red/re/nir or None, use is PPE's proposal, size is (columns, rows).
    """
    files = []
    other = 0
    taken = {}
    grid = None
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or name.startswith("."):
            continue
        if not name.lower().endswith((".tif", ".tiff")):
            other += 1
            continue
        entry = {"path": path, "file": name, "band": None, "use": False, "note": "", "size": None}
        try:
            ds = gdal.Open(path)
        except Exception:
            ds = None
        if ds is None:
            entry["note"] = "cannot be opened as a raster"
            files.append(entry)
            continue
        entry["size"] = (ds.RasterXSize, ds.RasterYSize)
        if is_thermal_name(name):
            entry["note"] = "thermal band: not used for plant and soil"
            files.append(entry)
            continue
        if ds.RasterCount != 1:
            entry["note"] = "holds {} bands: a stacked file, not one band".format(ds.RasterCount)
            files.append(entry)
            continue
        band = infer_band(name)
        how = "from the file name"
        if band is None:
            band = next(iter(named_band_map(ds)), None)
            how = "from the band name inside the file"
        if band is None:
            wavelength = dataset_wavelengths(ds, {"ortho_type": "ms"})[0]
            if wavelength is not None:
                for slot, (lo, hi) in (
                    ("blue", (420, 510)),
                    ("green", (510, 590)),
                    ("red", (620, 690)),
                    ("re", (690, 760)),
                    ("nir", (760, 1000)),
                ):
                    if lo <= wavelength < hi:
                        band = slot
                        how = "from its wavelength ({:g} nm)".format(wavelength)
        entry["band"] = band
        if band is None:
            entry["note"] = "band not recognised: choose it if this is a band file"
        elif band in taken:
            entry["note"] = "a second {} file ({} is already used)".format(BAND_LABELS.get(band, band), taken[band])
        elif grid is not None and entry["size"] != grid:
            entry["note"] = "{} x {} pixels, unlike the other band files".format(*entry["size"])
        else:
            entry["use"] = True
            entry["note"] = "{} {}".format(BAND_LABELS.get(band, band), how)
            taken[band] = name
            grid = grid or entry["size"]
        files.append(entry)
    return {"files": files, "other_files": other}


def describe_image(cfg):
    """What kind of image the chosen source is, from band names, colour tags, wavelengths and
    file names only (no pixels are read). Used by the panel to say what was found.

    Returns {"kind", "bands", "count", "named"}: kind is "rgb", "ms", "hsi", "limited",
    "unnamed3" (three bands with no names), "unnamed" or "none"; bands are the canonical
    band names found, in blue-to-NIR order.
    """
    mode = cfg.get("source_mode", "stacked")
    found = []
    count = 0
    named = True
    try:
        if mode == "stacked":
            ds = gdal.Open(cfg.get("stacked_path", ""))
            if ds is None:
                return {"kind": "none", "bands": [], "count": 0, "named": False}
            count = ds.RasterCount
            if count > 15:
                return {"kind": "hsi", "bands": [], "count": count, "named": True}
            found = list(named_band_map(ds))
            if len(found) < min(3, count):
                waves = dataset_wavelengths(ds, {"ortho_type": "ms"})
                slots = []
                for w in waves:
                    if w is None:
                        continue
                    for slot, (lo, hi) in (
                        ("blue", (420, 510)),
                        ("green", (510, 590)),
                        ("red", (620, 690)),
                        ("re", (690, 760)),
                        ("nir", (760, 1000)),
                    ):
                        if lo <= w < hi and slot not in slots:
                            slots.append(slot)
                if len(slots) > len(found):
                    found = slots
            if len(found) < min(3, count):
                named = False
                if count == 3:
                    return {"kind": "unnamed3", "bands": [], "count": 3, "named": False}
                if count == 5:
                    found = list(CANONICAL)  # read in the standard blue..NIR order
                else:
                    return {"kind": "unnamed", "bands": [], "count": count, "named": False}
        elif mode == "folder" and cfg.get("folder_bands"):
            found = [k for k, v in cfg["folder_bands"].items() if v]
            count = len(found)
        elif mode == "folder":
            folder = cfg.get("folder_path", "")
            for name in sorted(os.listdir(folder)):
                if not name.lower().endswith((".tif", ".tiff")):
                    continue
                band = infer_band(name)
                if band is None:
                    ds = gdal.Open(os.path.join(folder, name))
                    if ds is not None and ds.RasterCount == 1:
                        band = next(iter(named_band_map(ds)), None)
                if band and band not in found:
                    found.append(band)
            count = len(found)
        else:
            found = [k for k, v in (cfg.get("bands") or {}).items() if v]
            count = len(found)
    except Exception:
        return {"kind": "none", "bands": [], "count": count, "named": False}
    found = [b for b in CANONICAL if b in found]
    if not found:
        kind = "none"
    elif "nir" in found or "re" in found:
        kind = "ms"
    elif set(found) >= {"red", "green", "blue"}:
        kind = "rgb"
    else:
        kind = "limited"
    return {"kind": kind, "bands": found, "count": count, "named": named}


def _wavelength_number(value):
    hit = re.search(r"(?<!\d)(\d{3,4}(?:\.\d+)?)(?:\s*nm)?", str(value), re.I)
    if hit:
        return float(hit.group(1))
    hit = re.search(r"(?<!\d)(0?\.\d+)(?:\s*(?:um|µm))", str(value), re.I)
    return float(hit.group(1)) * 1000.0 if hit else None


def dataset_wavelengths(ds, cfg=None):
    """Read per-band wavelengths from descriptions/metadata or an explicit HSI grid."""
    cfg = cfg or {}
    values = [None] * ds.RasterCount
    for index in range(ds.RasterCount):
        band = ds.GetRasterBand(index + 1)
        candidates = [band.GetDescription()]
        candidates.extend(
            value
            for key, value in band.GetMetadata().items()
            if "wavelength" in key.lower() or "band_name" in key.lower()
        )
        for value in candidates:
            wavelength = _wavelength_number(value)
            if wavelength is not None:
                values[index] = wavelength
                break
    for domain in ("ENVI", "", "IMAGERY"):
        metadata = ds.GetMetadata(domain) or {}
        for key, value in metadata.items():
            if "wavelength" not in key.lower():
                continue
            parsed = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(value))]
            if len(parsed) == ds.RasterCount:
                if max(parsed) < 10:
                    parsed = [x * 1000 for x in parsed]
                values = [values[i] if values[i] is not None else parsed[i] for i in range(ds.RasterCount)]

    # Explicit HSI grid is ONLY processed for hyperspectral imagery (ortho_type == 'hsi' or >15 bands)
    kind = cfg.get("ortho_type", "auto")
    is_hsi = (kind == "hsi") or (kind == "auto" and ds.RasterCount > 15)
    if is_hsi:
        start = float(cfg.get("hsi_min_wavelength", 0) or 0)
        end = float(cfg.get("hsi_max_wavelength", 0) or 0)
        interval = float(cfg.get("hsi_interval", 0) or 0)
        if cfg.get("hsi_grid_confirmed"):
            if start < 300 or end <= start or interval <= 0:
                raise ValueError("The HSI wavelength grid requires valid minimum, maximum, and interval values.")
            calculated_end = start + (ds.RasterCount - 1) * interval
            if abs(calculated_end - end) > max(0.1, interval * 0.5):
                raise ValueError(
                    "The HSI wavelength grid does not match {} bands: its calculated last band is {:.3f} nm, not"
                    " {:.3f} nm.".format(ds.RasterCount, calculated_end, end)
                )
            return [start + i * interval for i in range(ds.RasterCount)]
        if sum(x is not None for x in values) < 3:
            if start >= 300 and interval > 0 and end > start:
                calculated_end = start + (ds.RasterCount - 1) * interval
                if abs(calculated_end - end) <= max(0.1, interval * 0.5):
                    values = [start + i * interval for i in range(ds.RasterCount)]
    return values


def named_band_map(ds):
    """Resolve canonical names from explicit GDAL colors and band descriptions."""
    colors = {gdal.GCI_RedBand: "red", gdal.GCI_GreenBand: "green", gdal.GCI_BlueBand: "blue"}
    found = {}
    for index in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(index)
        name = colors.get(band.GetColorInterpretation())
        if name is None:
            name = infer_band(band.GetDescription() or "")
        if name and name not in found:
            found[name] = index
    return found


def _srs(wkt):
    if not wkt:
        return None
    srs = osr.SpatialReference()
    try:
        if srs.SetFromUserInput(wkt) != 0:
            return None
    except Exception:
        return None
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def _crs_words(srs):
    """The parts of a CRS that decide where a coordinate is: kind, linear unit and projection parameters."""
    if srs is None:
        return None
    words = [bool(srs.IsProjected()), bool(srs.IsGeographic()), bool(srs.IsLocal()), round(srs.GetLinearUnits(), 9)]
    if srs.IsProjected():
        for name in ("central_meridian", "latitude_of_origin", "scale_factor", "false_easting", "false_northing",
                     "standard_parallel_1", "standard_parallel_2"):
            words.append(round(srs.GetProjParm(name, 0.0), 9))
        words.append(round(srs.GetSemiMajor(), 3))
    return words


def same_crs(wkt_a, wkt_b):
    """True when two CRS descriptions mean the same CRS, however they are worded (4.16.1).

    GDAL can word one CRS in several ways: an EPSG code with or without authority tags, ESRI or WKT1 or WKT2
    names, LOCAL_CS with or without a datum. A CRS missing on either side counts as the same (nothing to
    compare). Compared in order: the exact text, OSR IsSame (ignoring axis order), then the projection
    parameters, linear unit and ellipsoid."""
    if not wkt_a or not wkt_b or wkt_a == wkt_b:
        return True
    a, b = _srs(wkt_a), _srs(wkt_b)
    if a is None or b is None:
        return False
    try:
        same = a.IsSame(
            b, ["IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING=YES", "CRITERION=EQUIVALENT_EXCEPT_AXIS_ORDER_GEOGCRS"]
        )
    except (TypeError, RuntimeError, ValueError):  # older GDAL: compare the parameters below
        same = False
    if same:
        return True
    if a.IsLocal() and b.IsLocal():
        return abs(a.GetLinearUnits() - b.GetLinearUnits()) < 1e-9
    return _crs_words(a) == _crs_words(b)


def crs_label(wkt):
    srs = _srs(wkt)
    if srs is None:
        return "none" if not wkt else "unreadable"
    name = srs.GetName() or "unnamed"
    code = srs.GetAuthorityCode(None)
    return "{}{}".format(name, " (EPSG:{})".format(code) if code and srs.GetAuthorityName(None) == "EPSG" else "")


def grid_match(ds, template):
    """Compare a raster's grid with the template's (4.16.1). Same grid = same rows and columns, and a
    geotransform within a thousandth of a pixel; the CRS wording does not matter (see same_crs)."""
    gt_a, gt_b = ds.GetGeoTransform(), template.GetGeoTransform()
    px = max(abs(gt_b[1]), abs(gt_b[5]), abs(gt_b[2]), abs(gt_b[4]), 1e-12)
    same_size = ds.RasterXSize == template.RasterXSize and ds.RasterYSize == template.RasterYSize
    origin_ok = abs(gt_a[0] - gt_b[0]) <= 1e-3 * px and abs(gt_a[3] - gt_b[3]) <= 1e-3 * px
    steps_ok = all(abs(gt_a[i] - gt_b[i]) <= 1e-6 * px + 1e-12 for i in (1, 2, 4, 5))
    wkt_a, wkt_b = ds.GetProjection(), template.GetProjection()
    crs_same = same_crs(wkt_a, wkt_b)
    note = ""
    if wkt_a != wkt_b and wkt_a and wkt_b:
        note = (
            "the mask's CRS is worded differently from the image's ({} vs {}) but means the same CRS."
            if crs_same
            else "the mask's CRS ({}) differs from the image's ({})."
        ).format(crs_label(wkt_a), crs_label(wkt_b))
    elif bool(wkt_a) != bool(wkt_b):
        note = "only one of mask and image has a CRS ({} vs {}); the image's is used.".format(
            crs_label(wkt_a), crs_label(wkt_b)
        )

    def extent(d, gt):
        xs = [gt[0] + gt[1] * c + gt[2] * r for c in (0, d.RasterXSize) for r in (0, d.RasterYSize)]
        ys = [gt[3] + gt[4] * c + gt[5] * r for c in (0, d.RasterXSize) for r in (0, d.RasterYSize)]
        return min(xs), min(ys), max(xs), max(ys)

    ea, eb = extent(ds, gt_a), extent(template, gt_b)
    if crs_same:
        overlaps = ea[0] < eb[2] and eb[0] < ea[2] and ea[1] < eb[3] and eb[1] < ea[3]
    else:
        overlaps = True  # different CRSs: gdal.Warp finds out; an empty result is refused there
    same_grid = same_size and origin_ok and steps_ok and crs_same
    grid_note = (
        "mask {} x {} px, pixel {:.6g} at ({:.6f}, {:.6f}); image {} x {} px, pixel {:.6g} at ({:.6f}, {:.6f})"
        "{}.".format(
            ds.RasterXSize, ds.RasterYSize, abs(gt_a[1]), gt_a[0], gt_a[3],
            template.RasterXSize, template.RasterYSize, abs(gt_b[1]), gt_b[0], gt_b[3],
            "" if crs_same else "; CRS differs",
        )
    )
    return {"same_grid": same_grid, "crs_same": crs_same, "crs_note": note, "grid_note": grid_note,
            "overlaps": overlaps}


def align_to_grid(ds, template, vrt_path):
    """ds resampled (nearest neighbour) onto the template's grid, as a lazy in-memory VRT; None if GDAL fails
    or the result holds no data."""
    gt = template.GetGeoTransform()
    w, h = template.RasterXSize, template.RasterYSize
    xs = [gt[0], gt[0] + gt[1] * w]
    ys = [gt[3], gt[3] + gt[5] * h]
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    kw = dict(
        format="VRT",
        outputBounds=(min(xs), min(ys), max(xs), max(ys)),
        width=w,
        height=h,
        resampleAlg="near",
        dstNodata=255 if nodata is None else nodata,
    )
    src_wkt, dst_wkt = ds.GetProjection(), template.GetProjection()
    if src_wkt and dst_wkt and not same_crs(src_wkt, dst_wkt):
        kw.update(srcSRS=src_wkt, dstSRS=dst_wkt)
    elif dst_wkt:
        kw.update(srcSRS=dst_wkt, dstSRS=dst_wkt)
    try:
        out = gdal.Warp(vrt_path, ds, **kw)
    except Exception:
        return None
    if out is None:
        return None
    if gt[2] or gt[4]:
        return None  # rotated image grids are not resampled
    sample = out.GetRasterBand(1).ReadAsArray(buf_xsize=min(w, 512), buf_ysize=min(h, 512))
    fill = 255 if nodata is None else nodata
    if sample is None or not np.any(sample != fill):
        return None
    return out


def safe_gdal_open(path):
    """Open a raster dataset with actionable diagnostics for cloud-provider (OneDrive/iCloud) dehydration locks."""
    if not path or not os.path.exists(path):
        raise ValueError("Raster path does not exist: {}".format(path))
    try:
        with open(path, "rb") as handle:
            _ = handle.read(16)
    except (TimeoutError, OSError) as err:
        if getattr(err, "errno", None) == 60 or "timed out" in str(err).lower():
            fname = os.path.basename(path)
            parent = os.path.dirname(os.path.abspath(path))
            raise RuntimeError(
                "Cannot open '{}': Operation timed out.\n\nRoot Cause: This file is an online-only cloud placeholder"
                " managed by OneDrive or iCloud Files On-Demand, and macOS timed out waiting for the file"
                " download.\n\nHow to fix in 10 seconds:\n1. Open Finder and go to: {}\n2. Right-click on '{}' (or the"
                " folder).\n3. Click 'Always Keep on This Device' (wait until the solid checkmark finishes"
                " downloading).\n4. Re-run PPE.".format(fname, parent, fname)
            ) from None
        raise
    ds = gdal.Open(path)
    if ds is None:
        fname = os.path.basename(path)
        raise RuntimeError(
            "GDAL could not open '{}'. If this file is stored in OneDrive or iCloud, please right-click it in Finder"
            " and select 'Always Keep on This Device' to ensure all bytes are stored locally.".format(fname)
        )
    return ds


def otsu(x, bins=256):
    x = x[np.isfinite(x)]
    if x.size < 10:
        return np.nan
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return lo
    h, edges = np.histogram(x, bins=bins, range=(lo, hi))
    p = h.astype(float) / max(1, h.sum())
    w1 = np.cumsum(p)
    w2 = 1 - w1
    mid = (edges[:-1] + edges[1:]) / 2
    mu = np.cumsum(p * mid)
    mt = np.sum(p * mid)
    score = (mt * w1 - mu) ** 2 / (w1 * w2 + 1e-12)
    return float(mid[int(np.argmax(score))])


def separability(x, bins=256):
    """How clearly a layer splits into two groups: Otsu's between-group variance over the total
    variance (0 = one blurred group, 1 = two sharp groups), after trimming the extreme 0.5 percent."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size < 50:
        return float("nan")
    lo, hi = np.percentile(x, (0.5, 99.5))
    if hi - lo < 1e-12:
        return 0.0
    h, e = np.histogram(np.clip(x, lo, hi), bins=bins)
    p = h / float(h.sum())
    m = (e[:-1] + e[1:]) / 2
    w = np.cumsum(p)
    mu = np.cumsum(p * m)
    mt = mu[-1]
    between = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    total = float(np.sum(p * (m - mt) ** 2))
    return float(between.max() / total) if total > 0 else 0.0


def unit_free_spread(x):
    """Spread of a layer without units: interquartile range as a share of the 1-99 % range.

    The original PPE ranked layers by their raw interquartile range. That favours any index
    that runs on large numbers (TVI is in the tens, NDVI below one). Dividing by the layer's
    own range removes the units: a layer whose values pile up at one end with a long tail
    scores low, a layer that spreads soil and plants well apart scores high (0 to 1).
    """
    x = x[np.isfinite(x)]
    if x.size < 20:
        return 0.0
    p1, p25, p75, p99 = np.percentile(x, (1, 25, 75, 99))
    return float((p75 - p25) / (p99 - p1)) if p99 - p1 > 1e-12 else 0.0


def cdf_threshold(x, rng=None, limit=None):
    """Knee of the cumulative distribution.

    Sort the values and draw them against their rank (both scaled 0 to 1). A layer with one
    dominant class makes a curve that hugs one side of the diagonal, and the point farthest
    from the diagonal is where that dominant class ends: the knee. That is the classic PPE
    CDF threshold.

    Two things made the classic version change its answer from run to run on the same image
    (on the IH test field the knee of one layer was 0.207 with one sample and 0.633 with
    another, moving canopy by 6 points):
      * it used the absolute minimum and maximum, so a few extreme pixels moved the diagonal;
        the lowest and highest 0.5 % are now left out;
      * when the curve crosses the diagonal there are two knees, one on each side, and it took
        whichever was a hair larger. When the smaller knee is at least half as strong as the
        larger, both are now returned as (low, high) and pixels between them get half a vote,
        the same way multi-Otsu treats its middle class.
    Returns a number, a (low, high) pair, or nan. The rng and limit arguments are ignored;
    they are kept so older scripts still run.
    """
    x = x[np.isfinite(x)]
    if x.size < 30:
        return np.nan
    lo, hi = np.percentile(x, (0.5, 99.5))
    x = np.sort(x[(x >= lo) & (x <= hi)])
    span = float(x[-1] - x[0]) if x.size else 0.0
    if x.size < 30 or span <= 0:
        return np.nan
    rank = (np.arange(x.size) + 0.5) / x.size
    gap = (x - x[0]) / span - rank
    below, above = int(np.argmin(gap)), int(np.argmax(gap))
    d_below, d_above = -float(gap[below]), float(gap[above])
    weak, strong = min(d_below, d_above), max(d_below, d_above)
    if strong <= 0:
        return np.nan
    if weak >= 0.5 * strong and x[above] != x[below]:
        return float(min(x[above], x[below])), float(max(x[above], x[below]))
    return float(x[below] if d_below >= d_above else x[above])


def kmeans_threshold(x, split, k=10, limit=100000):
    """k-means threshold of the classic PPE: group the values into k clusters, call a cluster
    plant when its centre is above the Otsu split, and return the value halfway between the
    highest soil centre and the lowest plant centre.

    Starting the centres at evenly spaced quantiles makes the result repeatable (no random
    restarts) and one-dimensional sorting keeps it fast.
    """
    x = x[np.isfinite(x)]
    if x.size < 100 or not np.isfinite(split):
        return np.nan
    if x.size > limit:
        x = x[:: int(math.ceil(x.size / float(limit)))]
    x = np.sort(x.astype(np.float64))
    k = max(2, min(k, x.size // 20))
    centers = np.quantile(x, (np.arange(k) + 0.5) / k)
    csum = np.concatenate(([0.0], np.cumsum(x)))
    for _ in range(100):
        cuts = np.concatenate(([0], np.searchsorted(x, (centers[:-1] + centers[1:]) / 2.0), [x.size]))
        counts = np.diff(cuts)
        sums = np.diff(csum[cuts])
        updated = np.where(counts > 0, sums / np.maximum(counts, 1), centers)
        updated.sort()
        if np.max(np.abs(updated - centers)) < 1e-9:
            break
        centers = updated
    plant = centers > split
    if plant.all() or not plant.any():
        return float(split)
    return float((centers[~plant].max() + centers[plant].min()) / 2.0)


def half_mix_threshold(name, bands, x, share=0.5):
    """Optional fifth method: the index value of a pixel that is half plant and half soil.

    Otsu and k-means put the cut between the two groups of values as they find them. When
    one class fills most of the field the groups are lopsided and the cut is pulled toward
    the big class: in a dense crop it lands inside the canopy and half-covered pixels are
    called soil. This method ignores how many pixels each class has. It takes the purest
    plant pixels (upper half of the plant side of the Otsu split) and the purest soil pixels
    (lower half of the soil side), mixes their typical band values 50:50, and returns the
    index value of that mixed spectrum.

    It is not part of the original four-method PPE design, so it only votes when the user
    switches it on. On the two real test fields it moved canopy toward the unmixing reference
    on both (IH: 51 to 58 %, reference 65; Tifton: 41 to 39 %, reference 37).
    """
    good = np.isfinite(x)
    if good.sum() < 60:
        return np.nan
    t = otsu(x[good])
    if not np.isfinite(t):
        return np.nan
    hi = good & (x >= t)
    lo = good & (x < t)
    if hi.sum() < 15 or lo.sum() < 15:
        return np.nan
    hi_cut = float(np.median(x[hi]))
    lo_cut = float(np.median(x[lo]))
    top = hi & (x >= hi_cut)
    bottom = lo & (x <= lo_cut)
    mix = {}
    for key, values in bands.items():
        a = np.nanmedian(values[top])
        b = np.nanmedian(values[bottom])
        if not (np.isfinite(a) and np.isfinite(b)):
            return np.nan
        mix[key] = np.array([share * a + (1.0 - share) * b], dtype=np.float32)
    value = float(compute_vi(name, mix)[0])
    return value if np.isfinite(value) and min(lo_cut, hi_cut) <= value <= max(lo_cut, hi_cut) else np.nan


# NDVI (or, without NIR, the green-red difference NGRDI) below / above which a whole class
# cannot be vegetation / bare soil. Both are ratios, so the limits hold at any reflectance scale.
ONE_CLASS_LIMITS = {"ndvi": (0.30, 0.50), "ngrdi": (0.00, 0.10)}


def single_class_check(bands):
    """Warn when an image looks like all soil or all canopy.

    Every automatic threshold splits its input in two, even when only one class is there, so
    a bare field comes out about half 'plant'. This looks at the extremes of a referee index:
    if even the greenest 1 % of pixels look like soil the image is probably all soil, and if
    even the least green 1 % look like canopy it is probably all canopy.

    It only produces a warning. Versions 3.6.0 and 3.7.0 overrode the mask with it, using a
    looser rule, and turned a normal dense field (IH, 6 June 2023) into 100 % canopy.
    Returns "soil", "plant" or None, with the referee name and the two percentiles.
    """
    name = (
        "ndvi"
        if all(k in bands for k in ("nir", "red"))
        else ("ngrdi" if all(k in bands for k in ("red", "green")) else None)
    )
    if name is None:
        return None, None, None, None
    x = compute_vi(name, bands)
    x = x[np.isfinite(x)]
    if x.size < 60:
        return None, name, None, None
    low, high = (float(v) for v in np.percentile(x, (1, 99)))
    soil_max, plant_min = ONE_CLASS_LIMITS[name]
    if high < soil_max:
        return "soil", name, low, high
    if low > plant_min:
        return "plant", name, low, high
    return None, name, low, high


def multi_otsu(x, bins=256):
    x = x[np.isfinite(x)]
    if x.size < 80 or float(np.ptp(x)) < 1e-10:
        return None
    h, edges = np.histogram(x, bins=bins)
    p = h.astype(float) / h.sum()
    m = (edges[:-1] + edges[1:]) / 2
    wp = np.cumsum(p)
    mp = np.cumsum(p * m)
    total = mp[-1]
    best = (-np.inf, 0, 0)
    for i in range(bins - 2):
        w0 = wp[i]
        if w0 < 0.02:
            continue
        mu0 = mp[i] / w0
        js = np.arange(i + 1, bins - 1)
        w1 = wp[js] - wp[i]
        w2 = 1 - wp[js]
        good = (w1 >= 0.02) & (w2 >= 0.02)
        if not good.any():
            continue
        mu1 = (mp[js] - mp[i]) / np.maximum(w1, 1e-12)
        mu2 = (total - mp[js]) / np.maximum(w2, 1e-12)
        vb = w0 * (mu0 - total) ** 2 + w1 * (mu1 - total) ** 2 + w2 * (mu2 - total) ** 2
        vb[~good] = -np.inf
        q = int(np.argmax(vb))
        if vb[q] > best[0]:
            best = (float(vb[q]), i, int(js[q]))
    _, i, j = best
    t1, t2 = float(edges[i + 1]), float(edges[j + 1])
    return None if best[0] <= 0 or t2 - t1 < 0.01 * np.ptp(x) else (t1, t2, max(t2 - t1, float(np.std(x))))


def _smooth_grid2d(grid):
    """3 x 3 mean over the tile grid that ignores tiles with no value."""
    pad = np.pad(grid, 1, mode="constant", constant_values=np.nan)
    total = np.zeros(grid.shape, np.float64)
    count = np.zeros(grid.shape, np.float64)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            part = pad[dy: dy + grid.shape[0], dx: dx + grid.shape[1]]
            good = np.isfinite(part)
            total += np.where(good, part, 0.0)
            count += good
    return np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)


SUGGEST_THRESHOLDS = np.round(np.arange(0.15, 0.951, 0.05), 2)  # candidate slider values
SUGGEST_MIN_PURE = 30  # pure plant / pure soil sample pixels needed for a tile's own spectra
SUGGEST_MAX_RESIDUAL = 0.25  # pixels a plant-soil mix explains this poorly are left out (algae, shade, objects)


def suggest_threshold(votes, bands, valid, grid_h, grid_w):
    """Suggested vote threshold: the slider value whose mask best matches "at least half of the
    pixel is plant".

    How much of each sample pixel is plant is estimated by mixing two spectra: the plant spectrum
    (median of pixels where every vote says plant) and the soil spectrum (median of pixels where no
    vote says plant). Both are taken per tile, so a pale plot is judged against its own pale plants,
    and fall back to the whole-field spectra where a tile has too few pure pixels. Pixels that are
    neither plant nor soil (a plant-soil mix explains them poorly) are left out. The suggestion is
    the threshold whose mask overlaps best (IoU) with the pixels that are at least half plant; the
    good range is every threshold within one IoU point of it.

    votes: 2-D vote fractions on the sample grid; bands: dict of 2-D reflectance arrays on the same
    grid; valid: 2-D bool. Returns a dict, or None when the image has too few pure pixels.
    """
    names = [k for k in CANONICAL if k in bands] or list(bands)
    X = np.stack([np.asarray(bands[k], dtype=np.float64) for k in names])
    v = np.asarray(votes, dtype=np.float64)
    ok = valid & np.isfinite(v) & np.isfinite(X).all(0)
    if ok.sum() < 500:
        return None
    pure_p = ok & (v >= 0.99)
    pure_s = ok & (v <= 0.01)
    if pure_p.sum() < SUGGEST_MIN_PURE or pure_s.sum() < SUGGEST_MIN_PURE:
        return None
    all_p = np.median(X[:, pure_p], 1)
    all_s = np.median(X[:, pure_s], 1)
    rows, cols = v.shape
    ys = np.linspace(0, rows, grid_h + 1).astype(int)
    xs = np.linspace(0, cols, grid_w + 1).astype(int)
    frac = np.full(v.shape, np.nan)
    for j in range(grid_h):
        for i in range(grid_w):
            sl = (slice(ys[j], ys[j + 1]), slice(xs[i], xs[i + 1]))
            o = ok[sl]
            if not o.any():
                continue
            T = X[(slice(None),) + sl]
            p = np.median(T[:, pure_p[sl]], 1) if pure_p[sl].sum() >= SUGGEST_MIN_PURE else all_p
            q = np.median(T[:, pure_s[sl]], 1) if pure_s[sl].sum() >= SUGGEST_MIN_PURE else all_s
            d = p - q
            dd = float(d @ d)
            if not dd > 0:
                p, q = all_p, all_s
                d = p - q
                dd = float(d @ d)
                if not dd > 0:
                    continue
            f = np.clip(np.tensordot(d, T - q[:, None, None], 1) / dd, 0, 1)
            fit = q[:, None, None] + f[None] * d[:, None, None]
            resid = np.sqrt(((T - fit) ** 2).sum(0)) / np.sqrt(dd)
            frac[sl] = np.where(o & (resid <= SUGGEST_MAX_RESIDUAL), f, np.nan)
    use = np.isfinite(frac)
    if use.sum() < 500:
        return None
    half = frac[use] >= 0.5
    vv = v[use]
    iou = np.array(
        [((vv >= t - 0.05) & half).sum() / max(1, ((vv >= t - 0.05) | half).sum()) for t in SUGGEST_THRESHOLDS]
    )
    best = int(np.argmax(iou))
    good = SUGGEST_THRESHOLDS[iou >= iou[best] - 0.01]
    return {
        "threshold": float(SUGGEST_THRESHOLDS[best]),
        "low": float(good.min()),
        "high": float(good.max()),
        "agreement": float(100 * iou[best]),
        "half_plant_cover": float(100 * half.mean()),
        "pixels_used": float(use.sum() / ok.sum()),
    }


def _bilinear_interp_block(grid, y, h, width, grid_h, grid_w, height, x_cache=None):
    """Bilinear interpolation from the tile grid to a block of full-resolution rows."""
    if x_cache is None:
        step_x = float(width) / max(1, grid_w)
        x_idx = np.clip((np.arange(width, dtype=np.float32) + 0.5) / step_x - 0.5, 0, grid_w - 1)
        x0 = np.floor(x_idx).astype(int)
        x1 = np.minimum(x0 + 1, grid_w - 1)
        fx = (x_idx - x0)[None, :]
    else:
        x0, x1, fx = x_cache
    step_y = float(height) / max(1, grid_h)
    y_idx = np.clip((np.arange(y, y + h, dtype=np.float32) + 0.5) / step_y - 0.5, 0, grid_h - 1)
    y0 = np.floor(y_idx).astype(int)
    y1 = np.minimum(y0 + 1, grid_h - 1)
    fy = (y_idx - y0)[:, None]
    top = (1.0 - fx) * grid[y0, :][:, x0] + fx * grid[y0, :][:, x1]
    bot = (1.0 - fx) * grid[y1, :][:, x0] + fx * grid[y1, :][:, x1]
    return ((1.0 - fy) * top + fy * bot).astype(np.float32)


# "What PPE found" (4.0). Six kinds of pixel worth pointing out. Every reference is measured on the
# image itself, from the sample pixels the voters agree on (vote 0.9 or more: green plant; 0.1 or
# less: ground), so no number belongs to one field:
#   - the green-leaf NDVI, colour (green/red), brightness and NIR, and the ground's NDVI and NIR;
#   - leaf-side NDVI cut-offs are the values first tuned on Kritis, scaled by this image's green-leaf
#     NDVI over Kritis's (0.88); colour cut-offs are shares of this image's green-leaf green/red.
# Each check runs whenever the image has the bands it needs, and the card says which could not run:
#   1, 2  plant parts that are not green / leaf edges over soil: NIR, red, green;
#   3, 4  shaded leaves / unclear: a brightness (RGB, else NIR) and NDVI (else everything dark is unclear);
#   5     dry or yellowing plant parts: NIR, red, green;
#   6     faint plants in sparse spots: the vote alone (mark_sparse_spots, after the run).
# A weak NIR band (green leaves under 1.3 x the NIR of sunlit ground, e.g. an uncalibrated one) no longer
# switches the checks off: the NIR-brightness rules are dropped and NDVI, a ratio, decides instead.
# The vote is never changed; the user leaves kinds out of the mask (or adds code 6) and can undo it.
FINDING_NAMES = {
    1: "plant parts that are not green",
    2: "leaf edges over soil",
    3: "shaded leaves",
    4: "unclear",
    5: "dry or yellowing plant parts",
    6: "faint plants in sparse spots",
    7: "weeds between the rows",
    8: "weeds inside the rows",
}
FINDING_FILE_NAMES = {
    1: "plant_parts",
    2: "leaf_edges",
    3: "shaded",
    4: "unclear",
    5: "dry",
    6: "sparse",
    7: "weeds_between_rows",
    8: "weeds_in_rows",
}
FINDING_COLUMNS = {
    1: "plant_parts_pct",
    2: "leaf_edges_pct",
    3: "shaded_leaves_pct",
    4: "unclear_pct",
    5: "dry_parts_pct",
    6: "sparse_faint_pct",
    7: "weeds_between_rows_pct",
    8: "weeds_in_rows_pct",
}
#   7, 8  weeds between / inside the crop rows (4.10.0): the plant counter runs behind the scenes at the
#         suggested threshold (rows, plant spacing, weed? plants); their pixels get these codes. The user
#         reviews them piece by piece (weed <-> crop) and leaves them out of the mask.
ADD_CODES = (
    6,
)  # kinds PPE finds below the threshold on purpose (faint plants); since 4.6.5 every kind can be added or left out
FINDING_CODES = tuple(sorted(FINDING_NAMES))
LEVEL_SURE = 0.9  # vote at or above: green plant; at or below 1 - this: ground
REFERENCE_LEAF_NDVI = 0.88  # Kritis green leaves, where the NDVI cut-offs were first tuned
REFERENCE_LEAF_GREEN_RED = 2.26  # Kritis green leaves' green/red
LEAF_SIDE = ("pale_low", "pale_high", "shaded", "plant", "canopy", "leaf")
FIXED_NDVI = {
    "soil": 0.25,
    "dark": 0.30,
    "pale_low": 0.50,
    "pale_high": 0.82,
    "shaded": 0.50,
    "plant": 0.60,
    "canopy": 0.70,
    "leaf": 0.80,
}
GREEN_RED_SHARE = {"leaf": 2.0 / 2.26, "pale": 1.5 / 2.26, "dry": 1.1 / 2.26}  # of the image's green-leaf green/red
PALE_NIR_OVER_SOIL = 1.4  # pale parts: NIR well above sunlit ground...
PALE_NIR_OF_LEAF = 0.5  # ...and at least half that of the green leaves (strong NIR only)
PALE_CLEAR_OF_SOIL_M = 0.15  # plant parts and dry parts sit inside the canopy: no soil within 15 cm
FINDING_CLEAR_CANOPY = 0.90  # plant parts sit in closed canopy: at least 90 percent plant within 0.5 m
FINDING_CANOPY_M = 0.5
FINDING_MIN_CONTRAST = 1.3  # NIR is "strong" when green leaves reflect 1.3 x the NIR of sunlit ground
FINDING_DARK_SHARE = 0.5  # dark = under half as bright as this image's green leaves
DRY_MIN_VOTE = 0.10  # dry parts only where the vote can reach a mask (the slider starts at 0.15)
DARK_MIN_VOTE = 0.10  # without NDVI, a dark pixel counts only where some voters call it plant
FINDING_PLANT_NDVI = FIXED_NDVI["plant"]
FINDING_CANOPY_NDVI = FIXED_NDVI["canopy"]  # kept for older callers
# Weak split warning (4.1): Otsu's separability (between-group variance over total variance, 0 to 1)
# of the top layer, on the sample. Under this, plants and ground are not clearly two groups (very few
# or tiny plants, RGB-only images) and the mask needs a closer look. Message only.
WEAK_SPLIT = 0.65


def level_cut(levels, name, fixed=None):
    """NDVI cut-off `name` for this image: the Kritis value, scaled for leaf-side cut-offs by this
    image's green-leaf NDVI over Kritis's (by 0.6 to 1.1 at most). Without levels: the Kritis value."""
    fixed = FIXED_NDVI.get(name, fixed) if fixed is None else fixed
    if not levels or "leaf_ndvi" not in levels or name not in LEAF_SIDE:
        return fixed
    return fixed * min(1.1, max(0.6, levels["leaf_ndvi"] / REFERENCE_LEAF_NDVI))


def _bright(bands):
    """Brightness for the 'dark' check: mean of red, green and blue when there are at least two of them,
    else NIR (a shadow darkens NIR as well)."""
    visible = [bands[k] for k in ("red", "green", "blue") if k in bands]
    if len(visible) >= 2:
        return sum(np.asarray(v, np.float64) for v in visible) / float(len(visible))
    return np.asarray(bands["nir"], np.float64) if "nir" in bands else None


def fit_levels(ndvi, vote, green_red=None, nir=None, min_pixels=200):
    """The image's green-leaf and ground levels from the pixels the voters agree on (kept for scripts)."""
    ndvi = np.asarray(ndvi, np.float64)
    vote = np.asarray(vote, np.float64)
    ok = np.isfinite(ndvi) & np.isfinite(vote)
    plant = ok & (vote >= LEVEL_SURE)
    soil = ok & (vote <= 1.0 - LEVEL_SURE)
    if plant.sum() < min_pixels or soil.sum() < min_pixels:
        return None
    leaf, ground = float(np.median(ndvi[plant])), float(np.median(ndvi[soil]))
    if not (leaf >= 0.45 and leaf - ground >= 0.15):
        return None
    out = {"soil_ndvi": ground, "leaf_ndvi": leaf, "plant_pixels": int(plant.sum()), "soil_pixels": int(soil.sum())}
    if nir is not None:
        nir = np.asarray(nir, np.float64)
        out["leaf_nir"] = float(np.nanmedian(nir[plant]))
        out["soil_nir"] = float(np.nanmedian(nir[soil]))
    if green_red is not None:
        gr = np.asarray(green_red, np.float64)[plant]
        gr = gr[np.isfinite(gr)]
        if gr.size >= min_pixels:
            out["leaf_green_red"] = float(np.median(gr))
    return out


def _near(mask, r):
    """True where a True pixel of `mask` lies within r pixels (a square window), via an integral image."""
    if r <= 0:
        return mask.copy()
    m = np.pad(mask.astype(np.int32), r)
    c = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = 2 * r + 1
    h, w = mask.shape
    return (c[k: k + h, k: k + w] - c[0:h, k: k + w] - c[k: k + h, 0:w] + c[0:h, 0:w]) > 0


def fit_findings(sample, pixel_m=None, vote=None, levels=None, min_pixels=200):
    """References for What PPE found, all measured on this image (see the block comment above).
    `sample` holds the valid sample pixels per band, `vote` their votes (the same order).
    Returns a dict with the references, `checks` (the checks that will run) and `not_checked`
    (name -> reason), or None when not even the dark check can run."""
    has = {k: k in sample for k in ("red", "green", "blue", "nir")}

    def get(k):
        return np.asarray(sample[k], np.float64)

    n = len(next(iter(sample.values())))
    vote = np.asarray(vote, np.float64) if vote is not None else np.full(n, np.nan)
    sure_plant = np.isfinite(vote) & (vote >= LEVEL_SURE)
    ground = np.isfinite(vote) & (vote <= 1.0 - LEVEL_SURE)
    fit = {
        "levels": None,
        "checks": [],
        "not_checked": {},
        "strong_nir": None,
        "soil_nir": None,
        "dark_threshold": None,
        "pale": None,
        "dry": None,
    }
    ndvi = None
    if has["nir"] and has["red"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (get("nir") - get("red")) / (get("nir") + get("red"))
    if sure_plant.sum() < min_pixels or ground.sum() < min_pixels:
        fit["not_checked"][
            "all but sparse spots"
        ] = "too few pixels the voters agree on to measure this image's leaves and ground"
        return fit
    bright = _bright(sample)
    levels = dict(levels or {})
    if ndvi is not None:
        leaf_ndvi = float(np.nanmedian(ndvi[sure_plant]))
        if leaf_ndvi >= 0.45:
            levels["leaf_ndvi"] = leaf_ndvi
        levels["soil_ndvi"] = float(np.nanmedian(ndvi[ground]))
    if has["green"] and has["red"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            gr = get("green") / get("red")
        levels["leaf_green_red"] = float(np.nanmedian(gr[sure_plant]))
    fit["levels"] = levels or None
    for name in FIXED_NDVI:
        fit["ndvi_" + name] = level_cut(levels, name)
    if bright is not None:
        fit["leaf_bright"] = float(np.nanmedian(bright[sure_plant]))
        fit["dark_threshold"] = FINDING_DARK_SHARE * fit["leaf_bright"]
    if has["nir"]:
        nir = get("nir")
        # sunlit green leaves (the brighter half of the agreed plant), against sunlit bare ground below
        lit = sure_plant & (bright >= np.nanmedian(bright[sure_plant])) if bright is not None else sure_plant
        leaf_nir = float(np.nanmedian(nir[lit]))
        bare = ground
        if ndvi is not None:
            # bare soil: NDVI under 0.25 (bare soil sits at about 0.05-0.25 in any image). Ground between
            # rows can be greenish (IH: NDVI 0.45), so the agreed ground alone is not bare soil; without
            # enough bare pixels, the barer half of the agreed ground.
            bare = ground & (ndvi < FIXED_NDVI["soil"])
            if bare.sum() < min_pixels:
                bare = ground & (ndvi <= np.nanmedian(ndvi[ground]))
        sunlit = bare & (bright >= np.nanmedian(bright[bare])) if bright is not None else bare
        soil_nir = float(np.nanmedian(nir[sunlit]))
        fit["bare_nir"] = float(np.nanmedian(nir[bare]))  # all bare soil, for the pale-plant floor
        fit.update(leaf_nir=leaf_nir, soil_nir=soil_nir, strong_nir=bool(leaf_nir >= FINDING_MIN_CONTRAST * soil_nir))
    leaf_gr = levels.get("leaf_green_red")
    if ndvi is not None and has["green"] and leaf_gr and fit["strong_nir"] is False:
        fit["not_checked"]["plant parts that are not green, leaf edges, dry parts"] = (
            "they compare NIR brightness with the ground's, and NIR is weak in this image (green leaves {:.3f}, sunlit"
            " ground {:.3f})".format(fit["leaf_nir"], fit["soil_nir"])
        )
    elif ndvi is not None and has["green"] and leaf_gr:
        floor = (
            max(PALE_NIR_OF_LEAF * fit["leaf_nir"], PALE_NIR_OVER_SOIL * fit["bare_nir"]) if fit["strong_nir"] else None
        )
        fit["pale"] = {
            "nir_floor": floor,
            "leaf_nir": fit["leaf_nir"],
            "soil_nir": fit["soil_nir"],
            "ndvi_low": fit["ndvi_pale_low"],
            "ndvi_high": fit["ndvi_pale_high"],
            "green_red_max": GREEN_RED_SHARE["pale"] * leaf_gr,
        }
        fit["dry"] = {
            "ndvi_low": fit["ndvi_dark"],
            "ndvi_high": fit["ndvi_pale_low"],
            "green_red_max": GREEN_RED_SHARE["dry"] * leaf_gr,
            "nir_min": fit["soil_nir"] if fit["strong_nir"] else None,
        }
        fit["checks"] += ["plant parts and leaf edges", "dry or yellowing parts"]
    else:
        need = "NIR, red and green bands"
        fit["not_checked"]["plant parts that are not green, leaf edges, dry parts"] = "they need " + need
    fit["shaded_by_colour"] = ndvi is None and has["red"] and has["green"] and has["blue"]
    if fit["dark_threshold"] is not None:
        if ndvi is not None:
            fit["checks"].append("shaded leaves and unclear")
        elif fit["shaded_by_colour"]:
            fit["checks"].append("shaded leaves (by colour, no NIR) and unclear")
        else:
            fit["checks"].append("unclear (dark) pixels")
            fit["not_checked"]["shaded leaves"] = (
                "telling a shaded leaf from shaded soil needs NIR and red, or red, green and blue; dark pixels are"
                " listed as unclear"
            )
    else:
        fit["not_checked"]["shaded leaves and unclear"] = "they need a brightness band"
    fit["bright_from_nir"] = bright is not None and sum(has[k] for k in ("red", "green", "blue")) < 2
    if fit["strong_nir"] is False:
        fit["note"] = (
            "NIR is weak here (green leaves {:.3f}, sunlit ground {:.3f}): shaded leaves are told from unclear pixels"
            " by NDVI".format(fit["leaf_nir"], fit["soil_nir"])
        )
    step = pixel_m or 0.02
    fit["soil_radius_px"] = int(min(20, max(2, round(PALE_CLEAR_OF_SOIL_M / step))))
    fit["canopy_radius_px"] = int(min(60, max(3, round(FINDING_CANOPY_M / step))))
    return fit if fit["checks"] else fit


def fit_pale_plant(sample, levels=None):
    """Pale-plant references alone (older scripts and tests): the image's green leaves are the pixels
    with a green-leaf NDVI and colour. Needs NIR, red and green."""
    if not all(k in sample for k in ("nir", "red", "green")):
        return None
    nir, red, green = (np.asarray(sample[k], np.float64) for k in ("nir", "red", "green"))
    ok = np.isfinite(nir) & np.isfinite(red) & np.isfinite(green) & (nir > 0) & (red > 0)
    nir, red, green = nir[ok], red[ok], green[ok]
    if nir.size < 500:
        return None
    ndvi = (nir - red) / (nir + red)
    lv = levels or {}
    leaf = (ndvi >= level_cut(lv, "leaf")) & (green / red >= 2.0)
    if leaf.sum() < 200:
        return None
    leaf_nir = float(np.median(nir[leaf]))
    soil = ndvi < level_cut(lv, "soil")
    soil_nir = float(np.median(nir[soil])) if soil.sum() >= 200 else None
    floor = PALE_NIR_OF_LEAF * leaf_nir
    if soil_nir is not None:
        floor = max(floor, PALE_NIR_OVER_SOIL * soil_nir)
    return {
        "nir_floor": floor,
        "leaf_nir": leaf_nir,
        "soil_nir": soil_nir,
        "ndvi_low": level_cut(lv, "pale_low"),
        "ndvi_high": level_cut(lv, "pale_high"),
        "green_red_max": 1.5,
    }


def pale_plant_mask(bands, fit):
    nir, red, green = bands["nir"], bands["red"], bands["green"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
        green_red = green / red
    m = (ndvi > fit["ndvi_low"]) & (ndvi < fit["ndvi_high"]) & (green_red < fit["green_red_max"])
    if fit.get("nir_floor") is not None:
        m &= nir > fit["nir_floor"]
    return m


def display_stretch(channel_names, values):
    """Low and high display value for each of the three channels shown on the map.

    True colour (red, green, blue): ONE stretch shared by the three bands, from zero reflectance to
    the 99.5th percentile of all three together. That keeps the real colour balance: stretching
    each band on its own (what PPE did before) turned brown soil grey-white and leaves cyan-green.
    False colour and single-band pictures keep a stretch per band (0.2 and 99 percentiles), the
    usual way to show them. `values` maps band name -> array of sampled values."""
    names = list(channel_names)
    clean = {
        n: np.asarray(values[n], np.float64)[np.isfinite(values[n]) & (np.asarray(values[n]) > 0)] for n in set(names)
    }
    if names == ["red", "green", "blue"] and all(clean[n].size for n in names):
        hi = float(np.percentile(np.concatenate([clean[n] for n in names]), 99.5))
        if np.isfinite(hi) and hi > 0:
            return [(0.0, hi)] * 3
    out = []
    for n in names:
        v = clean[n]
        lo, hi = (float(x) for x in np.percentile(v, (0.2, 99.0))) if v.size else (0.0, 1.0)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = 0.0, 1.0
        out.append((lo, hi))
    return out


def classify_findings(bands, ok, fit, ndvi_halo, offset, vote=None):
    """Codes for one block: 0 nothing to point out, 1 plant parts that are not green (tassels,
    flowers, heads), 2 leaf edges over soil, 3 shaded leaves, 4 unclear (dark, could be soil in shade),
    5 dry or yellowing plant parts inside the canopy; 255 no data. `ndvi_halo` is the NDVI of the
    block plus `offset` rows above and enough rows below for the neighbourhood checks (None without
    NIR and red). `vote` is the block's vote fraction."""
    h = ok.shape[0]
    code = np.zeros(ok.shape, np.uint8)
    ndvi = None
    if "nir" in bands and "red" in bands:
        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (bands["nir"] - bands["red"]) / (bands["nir"] + bands["red"])
    pale = np.zeros(ok.shape, bool)
    if fit.get("pale") and ndvi is not None and "green" in bands and ndvi_halo is not None:
        pale = pale_plant_mask(bands, fit["pale"]) & ok
        soilish = np.isfinite(ndvi_halo) & (ndvi_halo < fit["ndvi_plant"])
        near_soil = _near(soilish, fit["soil_radius_px"])[offset: offset + h]
        r = fit["canopy_radius_px"]
        plantish = (np.isfinite(ndvi_halo) & (ndvi_halo >= fit["ndvi_canopy"])).astype(
            np.int32
        )  # integer sums: same cover, half the memory
        m = np.pad(plantish, r, mode="edge")
        c = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        k = 2 * r + 1
        hh, ww = plantish.shape
        cover = (
            (c[k: k + hh, k: k + ww] - c[0:hh, k: k + ww] - c[k: k + hh, 0:ww] + c[0:hh, 0:ww]) / float(k * k)
        )[offset: offset + h]
        parts = pale & ~near_soil & (cover >= FINDING_CLEAR_CANOPY)
        code[parts] = 1
        code[pale & ~parts] = 2
    dark = np.zeros(ok.shape, bool)
    bright = _bright(bands) if fit.get("dark_threshold") is not None else None
    if bright is not None:
        if ndvi is not None:
            dark = ok & ~pale & (bright < fit["dark_threshold"]) & np.isfinite(ndvi) & (ndvi >= fit["ndvi_dark"])
            shaded = dark & (ndvi >= fit["ndvi_shaded"])
            if fit.get("strong_nir") and not fit.get("bright_from_nir"):
                shaded &= bands["nir"] > fit["soil_nir"]  # more NIR than ground in full sun: a leaf
            code[shaded] = 3
            code[dark & ~shaded] = 4
        elif vote is not None:
            dark = ok & (bright < fit["dark_threshold"]) & np.isfinite(vote) & (vote >= DARK_MIN_VOTE)
            if fit.get("shaded_by_colour") and all(k in bands for k in ("red", "green", "blue")):
                # 4.2.1, no NIR: a leaf in shade keeps green as its strongest colour; shaded soil does not.
                # On PhenoBench (37 test images, RGB) 98 percent of such dark green pixels were plant at the
                # seedling and middle stages, and leaving out only the rest raised the IoU at 0.70 from 84.5 to 87.3.
                leafy = dark & (bands["green"] > bands["red"]) & (bands["green"] > bands["blue"])
                code[leafy] = 3
                code[dark & ~leafy] = 4
            else:
                code[dark] = 4
    dry_fit = fit.get("dry")
    if dry_fit and ndvi is not None and "green" in bands and ndvi_halo is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            green_red = bands["green"] / bands["red"]
        dryish = (
            ok
            & ~pale
            & ~dark
            & np.isfinite(ndvi)
            & (ndvi >= dry_fit["ndvi_low"])
            & (ndvi < dry_fit["ndvi_high"])
            & (green_red < dry_fit["green_red_max"])
        )
        if dry_fit.get("nir_min") is not None:
            dryish &= bands["nir"] > dry_fit["nir_min"]
        if vote is not None:
            dryish &= np.isfinite(vote) & (vote >= DRY_MIN_VOTE)
        if dryish.any():
            bare = np.isfinite(ndvi_halo) & (ndvi_halo < fit["ndvi_soil"])
            near_bare = _near(bare, fit["soil_radius_px"])[offset: offset + h]
            code[dryish & ~near_bare] = 5  # beside bare soil it is more likely a leaf-soil mix: not marked
    code[~ok] = 255
    return code


# Faint plants in sparse spots (4.0). Where the canopy is thin, plants are small and pale and many of
# their pixels get fewer votes than the threshold. Tested on Tifton against its reference mask: in 3 m
# squares where PPE's own canopy at the suggested threshold is under 25 percent, a threshold 0.20 lower
# raised the match with the reference there from 77.9 to 86.7 (IoU; canopy bias -4.7 to -0.3 points)
# and on the whole field from 91.5 to 92.2, with the rule chosen on one half of the squares and checked
# on the other. Bringing back faint pixels along the crop rows instead did less (82.9), so rows are not
# used. PPE marks these pixels; the user decides whether to add them.
SPARSE_BLOCK_M = 3.0
SPARSE_COVER_MAX = 25.0  # percent plant in a 3 m square at the suggested threshold
SPARSE_DROP = 0.20  # the lower threshold used inside sparse squares
SPARSE_MIN_VOTE = 0.10  # never below the lowest mask the slider can make
SPARSE_MAX_SHARE = 30.0  # if more of the squares than this are thin, the whole field is thin: use the slider


def mark_sparse_spots(vote_path, findings_path, threshold, block_px):
    """Mark code 6 in the findings raster: pixels in sparse squares (canopy under SPARSE_COVER_MAX
    percent at `threshold`) that a threshold SPARSE_DROP lower would add. Returns a summary dict."""
    v_ds = safe_gdal_open(vote_path)
    f_ds = gdal.Open(findings_path, gdal.GA_Update)
    width, height = v_ds.RasterXSize, v_ds.RasterYSize
    b = max(8, int(block_px))
    cut = max(0.0, threshold - 0.05)
    low = max(SPARSE_MIN_VOTE, threshold - SPARSE_DROP - 0.05)
    squares = sparse = marked = valid_all = 0
    # first pass: how many squares are thin
    for y in range(0, height, b):
        h = min(b, height - y)
        v = v_ds.GetRasterBand(1).ReadAsArray(0, y, width, h)
        valid = (v != NODATA) & np.isfinite(v) & (v >= 0) & (v <= 1)
        nb = (width + b - 1) // b
        pad = nb * b - width
        n = np.pad(valid, ((0, 0), (0, pad))).reshape(h, nb, b).sum(axis=(0, 2))
        plant = np.pad(valid & (v >= cut), ((0, 0), (0, pad))).reshape(h, nb, b).sum(axis=(0, 2))
        full = n >= 0.5 * h * b
        squares += int(full.sum())
        sparse += int((full & (100.0 * plant < SPARSE_COVER_MAX * np.maximum(n, 1))).sum())
    share = 100.0 * sparse / max(1, squares)
    if share > SPARSE_MAX_SHARE:
        f_ds = None
        return {
            "threshold": float(threshold),
            "lower_threshold": float(low + 0.05),
            "squares_pct": share,
            "pixels": 0,
            "pixels_pct": 0.0,
            "square_m": SPARSE_BLOCK_M,
            "vote_from": float(low),
            "whole_field_thin": True,
        }
    squares = sparse = 0
    for y in range(0, height, b):
        h = min(b, height - y)
        v = v_ds.GetRasterBand(1).ReadAsArray(0, y, width, h)
        f = f_ds.GetRasterBand(1).ReadAsArray(0, y, width, h)
        valid = (v != NODATA) & np.isfinite(v) & (v >= 0) & (v <= 1)
        valid_all += int(valid.sum())
        nb = (width + b - 1) // b
        pad = nb * b - width
        vv = np.pad(valid, ((0, 0), (0, pad)))
        pp = np.pad(valid & (v >= cut), ((0, 0), (0, pad)))
        n = vv.reshape(h, nb, b).sum(axis=(0, 2))
        plant = pp.reshape(h, nb, b).sum(axis=(0, 2))
        full = n >= 0.5 * h * b
        thin = full & (100.0 * plant < SPARSE_COVER_MAX * np.maximum(n, 1))
        squares += int(full.sum())
        sparse += int(thin.sum())
        if thin.any():
            in_thin = np.repeat(thin, b)[:width][None, :]
            add = valid & in_thin & (v >= low) & (v < cut)
            if add.any():
                f = np.where(add, 6, f).astype(np.uint8)
                f_ds.GetRasterBand(1).WriteArray(f, 0, y)
                marked += int(add.sum())
    f_ds.FlushCache()
    f_ds = None
    return {
        "threshold": float(threshold),
        "lower_threshold": float(low + 0.05),
        "squares_pct": 100.0 * sparse / max(1, squares),
        "pixels": int(marked),
        "pixels_pct": 100.0 * marked / max(1, valid_all),
        "square_m": SPARSE_BLOCK_M,
        "vote_from": float(low),
    }


# Confident labels (4.1): PPE's sure pixels as a labels raster, for training a model or checking PPE.
# 1 = plant (every voter agrees), 0 = soil (at most LABEL_SOIL_VOTE of the voters say plant),
# 255 = not labelled (the voters disagree, or no data). Tested on PhenoBench (sugar beet, RGB): a small
# U-Net trained on these labels alone reached 94.7 IoU on unseen images, against 95.4 with hand labels.
LABEL_PLANT_VOTE = 1.0
# 4.15.0: every raster PPE writes is compressed with the fastest DEFLATE level on all cores. The values are the same;
# the files are a little bigger, and writing them takes a fraction of the time (confident labels 1.9 -> 0.1 s on a
# 48-megapixel field).
_SAMPLE_CACHE = {}  # 4.15.0: the last fitting sample read (see NativePPEEngine._sample_bands)
FAST_TIFF = ["TILED=YES", "COMPRESS=DEFLATE", "ZLEVEL=1", "NUM_THREADS=ALL_CPUS", "BIGTIFF=IF_SAFER"]
LABEL_SOIL_VOTE = 0.1


def write_confident_labels(vote_path, out_path, block_rows=512):
    """Write the confident-labels raster next to the vote; returns the share of valid pixels per label."""
    v_ds = safe_gdal_open(vote_path)
    width, height = v_ds.RasterXSize, v_ds.RasterYSize
    out = gdal.GetDriverByName("GTiff").Create(out_path, width, height, 1, gdal.GDT_Byte, options=FAST_TIFF)
    out.SetGeoTransform(v_ds.GetGeoTransform())
    out.SetProjection(v_ds.GetProjection())
    band = out.GetRasterBand(1)
    band.SetNoDataValue(255)
    n = np.zeros(3, np.int64)
    for y in range(0, height, block_rows):
        h = min(block_rows, height - y)
        lab, counts = confident_block(v_ds.GetRasterBand(1).ReadAsArray(0, y, width, h))
        band.WriteArray(lab, 0, y)
        n += counts
    band.FlushCache()
    out = None
    v_ds = None
    return confident_summary(out_path, n)


def confident_block(v):
    """Confident labels of one block of votes, and how many pixels are plant, soil and not labelled."""
    valid = (v != NODATA) & np.isfinite(v) & (v >= 0) & (v <= 1)
    lab = np.full(v.shape, 255, np.uint8)
    lab[valid & (v <= LABEL_SOIL_VOTE)] = 0
    lab[valid & (v >= LABEL_PLANT_VOTE)] = 1
    return lab, np.array([int((lab == 1).sum()), int((lab == 0).sum()), int((valid & (lab == 255)).sum())], np.int64)


def confident_summary(out_path, n):
    total = max(1, int(n.sum()))
    return {
        "path": out_path,
        "plant_pct": 100.0 * n[0] / total,
        "soil_pct": 100.0 * n[1] / total,
        "unlabelled_pct": 100.0 * n[2] / total,
    }


# 4.15.0: per-zone starting points, smooth zone borders and row-aware zones (all on the Review tab, after a run).
ZONE_SUGGEST_RANGE = (0.30, 0.80)  # the suggestion for a zone stays in this range of the slider
ZONE_BLEND_M = 1.5  # zone borders: thresholds blend over this many metres across a border between crop zones
ROW_BONUS = 0.08  # row-aware zones: votes on a row line count this much more, between rows this much less
ROW_CELL_M = 4.0  # the rows' position (phase) is measured in cells of this size, so slightly bent rows still fit
ROW_MIN_PERIOD_M, ROW_MAX_PERIOD_M = 0.25, 1.6  # crop rows PPE looks for: 25 cm to 1.6 m apart


def zone_suggestions(curves, reference=0.5, low=ZONE_SUGGEST_RANGE[0], high=ZONE_SUGGEST_RANGE[1]):
    """4.15.0: a starting threshold for each zone from its own canopy curve: the setting where the zone's mask changes
    least when the slider moves 0.05 either way (the steadiest point between plant and soil), nearest to `reference`
    when several are as steady. Works for camera RGB images too (it needs no NIR). None for a zone without pixels.
    curves: one list of (threshold, canopy %) per zone, as prepare_crop_areas returns them."""
    out = []
    for curve in curves:
        pts = {round(float(t), 2): c for t, c in curve if c is not None}
        if not pts:
            out.append(None)
            continue
        best = None
        for t in np.round(np.arange(low, high + 1e-9, 0.01), 2):
            a, b = pts.get(round(t - 0.05, 2)), pts.get(round(t + 0.05, 2))
            if a is None or b is None:
                continue
            change = abs(a - b)  # percent of the zone's pixels that switch within +-0.05
            score = (round(change, 1), abs(t - reference))
            if best is None or score < best[0]:
                best = (score, float(t))
        out.append(best[1] if best else None)
    return out


def _box_sum(a, r):
    """Sum over a (2r+1) x (2r+1) window with zeros outside (cumulative sums: the cost does not grow with r)."""
    if r <= 0:
        return a.astype(np.float64)
    p = np.pad(a.astype(np.float64), ((r + 1, r), (r + 1, r)))
    c = np.cumsum(np.cumsum(p, 0), 1)
    n = 2 * r + 1
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]


def blend_cuts(z, cut, crop_lut, r):
    """4.15.0: per-pixel cut-off where zone thresholds blend across borders between crop zones (bare ground and
    pixels outside every zone keep their own). Where all crop zones within r pixels share a threshold the value is
    exactly the zone's, so equal thresholds give the same mask as before."""
    own = cut[z]
    crop = crop_lut[z]
    if r <= 0 or not crop.any():
        return own
    w = np.maximum(_box_sum(crop.astype(np.float64), r), 1e-12)
    c = np.where(crop, own, 0.0)
    t = _box_sum(c, r) / w
    var = _box_sum(c * c, r) / w - t * t
    mixed = crop & (var > 1e-10)  # thresholds differ within reach (they differ by 0.01 or more)
    return np.where(mixed, t, own)


def fit_rows(vote, crop, pixel_m):
    """4.15.0: crop rows in the vote. vote: 2-D votes (NaN = no data) on a grid of pixel_m metres; crop: where rows
    may be (crop zones). Finds the row direction and spacing over the field (FFT, refined by phase coherence), then
    the rows' position in cells of ROW_CELL_M, with how clearly rows show there (0..1). Returns a dict, or None when
    no clear rows are seen."""
    v = np.where(crop & np.isfinite(vote), vote, np.nan).astype(np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 20000:
        return None
    H, W = v.shape
    n = 256 if (H // 256) * (W // 256) >= 4 else (128 if min(H, W) >= 128 else 0)
    if not n:
        return None
    pmin, pmax = ROW_MIN_PERIOD_M / pixel_m, ROW_MAX_PERIOD_M / pixel_m
    if pmin < 2.5:  # pixels too coarse to see rows
        pmin = 2.5
    if pmax <= pmin:
        return None
    win = np.outer(np.hanning(n), np.hanning(n))
    power = np.zeros((n, n))
    tiles = []
    for y in range(0, H - n + 1, n):
        for x in range(0, W - n + 1, n):
            t = v[y: y + n, x: x + n]
            o = np.isfinite(t)
            if o.mean() < 0.4:
                continue
            t = np.where(o, t - np.nanmean(t), 0.0)
            if t.std() < 0.05:
                continue  # closed canopy or bare: nothing to see
            tiles.append((y, x))
    if len(tiles) < 2:
        return None
    rng = np.random.default_rng(0)
    pick = [tiles[i] for i in sorted(rng.choice(len(tiles), min(12, len(tiles)), replace=False))]
    for y, x in pick:
        t = v[y: y + n, x: x + n]
        t = np.where(np.isfinite(t), t - np.nanmean(t), 0.0)
        power += np.abs(np.fft.fft2(t * win)) ** 2
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    r = np.sqrt(kx * kx + ky * ky)
    band = (r >= 1.0 / pmax) & (r <= 1.0 / pmin) & (ky >= 0)
    if not band.any():
        return None
    pw = np.where(band, power, 0.0)
    i = int(np.argmax(pw))
    fy, fx = float(ky.flat[i]), float(kx.flat[i])
    # how much the peak stands out of the band: rows give a sharp peak, texture a flat spread
    if pw.flat[i] < 8.0 * float(np.median(power[band])):
        return None
    ang = math.atan2(fy, fx)
    period = 1.0 / math.hypot(fx, fy)

    def coherence(a, p):
        nx, ny = math.cos(a), math.sin(a)
        total = 0.0
        for y, x in pick:
            t = v[y: y + n, x: x + n]
            o = np.isfinite(t)
            w = np.where(o, t - np.nanmean(t), 0.0)
            yy, xx = np.mgrid[y: y + n, x: x + n]
            total += abs(np.sum(w * np.exp(-2j * np.pi * (xx * nx + yy * ny) / p))) / max(np.abs(w).sum(), 1e-9)
        return total

    best = (coherence(ang, period), ang, period)
    for da, dp in ((0.004, 0.01), (0.001, 0.0025)):  # refine the angle (radians) and the period (share)
        improved = True
        while improved:
            improved = False
            for a2, p2 in (
                (best[1] + da, best[2]),
                (best[1] - da, best[2]),
                (best[1], best[2] * (1 + dp)),
                (best[1], best[2] * (1 - dp)),
            ):
                c = coherence(a2, p2)
                if c > best[0] + 1e-9:
                    best = (c, a2, p2)
                    improved = True
    _c, ang, period = best
    nx, ny = math.cos(ang), math.sin(ang)
    cell = max(8, int(round(ROW_CELL_M / pixel_m)))
    gh, gw = -(-H // cell), -(-W // cell)
    # every cell at once: sums of w * exp(-i theta) and of |w| per cell (w = vote minus the cell's mean)
    o = np.isfinite(v)
    cid = (np.arange(H) // cell)[:, None] * gw + (np.arange(W) // cell)[None, :]
    ids = cid[o]
    vals = v[o]
    cnt = np.bincount(ids, minlength=gh * gw).astype(np.float64)
    mean = np.bincount(ids, weights=vals, minlength=gh * gw) / np.maximum(cnt, 1)
    w = vals - mean[ids]
    yy, xx = np.nonzero(o)
    theta = 2 * np.pi * (xx * nx + yy * ny) / period
    re_ = np.bincount(ids, weights=w * np.cos(theta), minlength=gh * gw)
    im_ = -np.bincount(ids, weights=w * np.sin(theta), minlength=gh * gw)
    absw = np.bincount(ids, weights=np.abs(w), minlength=gh * gw)
    rr = np.hypot(re_, im_) / np.maximum(absw, 1e-9)
    enough = cnt >= 0.3 * cell * cell
    phase = np.where(enough, np.arctan2(im_, re_), 0.0).reshape(gh, gw).astype(np.float32)
    gate = np.where(enough, np.clip((rr - 0.15) / 0.25, 0.0, 1.0), 0.0).reshape(gh, gw).astype(np.float32)
    if not (gate > 0).any():
        return None
    return {
        "nx": nx,
        "ny": ny,
        "period_px": period,
        "pixel_m": pixel_m,
        "spacing_m": period * pixel_m,
        "angle_deg": math.degrees(ang),
        "cell_px": cell,
        "phase": phase.tolist(),
        "gate": gate.tolist(),
        "rows_share": float((gate > 0.5).mean()),
    }


ROW_BINS = 32  # the vote's profile across a row is kept in this many steps from one row to the next


def _row_theta(model, ys, xs):
    """Position across the rows (radians, 0 = a row line) of model-grid points; also the cell of each point."""
    phase = np.asarray(model["phase"], np.float32)
    cell = model["cell_px"]
    ci = np.clip((xs // cell).astype(int), 0, phase.shape[1] - 1)
    cj = np.clip((ys // cell).astype(int), 0, phase.shape[0] - 1)
    theta = 2 * np.pi * (xs[None, :] * model["nx"] + ys[:, None] * model["ny"]) / model["period_px"]
    return np.mod(theta - phase[cj][:, ci], 2 * np.pi), cj, ci


def row_profiles(model, vote):
    """4.15.0: in each cell (ROW_CELL_M), the mean vote from one row to the next, scaled to -1 (between rows) .. +1
    (the row line): thin pale rows get a narrow plus band, wide canopy rows a wide one, so the change follows the rows
    actually there. Cells where the vote hardly changes across the rows (closed canopy, no rows) get none (zeros)."""
    gate = np.asarray(model["gate"], np.float32)
    H, W = vote.shape
    cell = model["cell_px"]
    gh, gw = gate.shape
    theta, _cj, _ci = _row_theta(model, np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64))
    b = np.minimum((theta / (2 * np.pi) * ROW_BINS).astype(int), ROW_BINS - 1)
    cid = np.minimum(np.arange(H) // cell, gh - 1)[:, None] * gw + np.minimum(np.arange(W) // cell, gw - 1)[None, :]
    m = np.isfinite(vote) & (gate.ravel()[cid] > 0)
    key = cid[m] * ROW_BINS + b[m]
    size = gh * gw * ROW_BINS
    cnt = np.bincount(key, minlength=size).reshape(gh * gw, ROW_BINS)
    tot = np.bincount(key, weights=vote[m], minlength=size).reshape(gh * gw, ROW_BINS)
    prof = tot / np.maximum(cnt, 1)
    prof = (prof + np.roll(prof, 1, 1) + np.roll(prof, -1, 1)) / 3.0  # smooth a little (it wraps round)
    top, low = prof.max(1, keepdims=True), prof.min(1, keepdims=True)
    mid = 0.5 * (top + low)
    shape = np.clip((prof - mid) / np.maximum(0.5 * (top - low), 1e-9), -1.0, 1.0)
    good = (cnt.sum(1) >= 15 * ROW_BINS) & (cnt.min(1) >= 5) & ((top - low)[:, 0] >= 0.1)
    shape[~good] = 0.0
    return shape.reshape(gh, gw, ROW_BINS).astype(np.float32)


def row_bonus(model, y, h, width, full_pixel_m=None, strength=ROW_BONUS, zones=None):
    """The vote change of row-aware zones for full-resolution rows y..y+h: +strength on a row line, -strength midway
    between rows (as the cell's own profile across the rows says), faded where rows are unclear (model from fit_rows,
    measured on a coarser grid)."""
    fx = model.get("fx") or model["pixel_m"] / (full_pixel_m or model["pixel_m"])  # full pixels per model pixel
    fy = model.get("fy") or fx
    xs = (np.arange(width) + 0.5) / fx - 0.5
    ys = (np.arange(y, y + h) + 0.5) / fy - 0.5
    phase = np.asarray(model["phase"], np.float32)
    gate = np.asarray(model["gate"], np.float32)
    gh, gw = phase.shape
    cell = model["cell_px"]
    ci = np.clip((xs // cell).astype(np.int32), 0, gw - 1)
    cj = np.clip((ys // cell).astype(np.int32), 0, gh - 1)
    idx = (cj * gw)[:, None] + ci[None, :]
    # position across the rows in cycles (0 = a row line), from the cell's own row phase
    u = (ys * model["ny"] / model["period_px"]).astype(np.float32)[:, None] + (
        xs * model["nx"] / model["period_px"]
    ).astype(np.float32)[None, :]
    u -= (phase / np.float32(2 * np.pi)).ravel()[idx]
    u -= np.floor(u)
    prof = model.get("_profiles")
    if prof is None and model.get("profiles_path") and os.path.isfile(model["profiles_path"]):
        prof = model["_profiles"] = np.load(model["profiles_path"])
    if prof is None:
        return (strength * gate.ravel()[idx] * np.cos(2 * np.pi * u)).astype(np.float32)
    table = model.get("_table")
    if table is None:
        table = model["_table"] = (strength * gate[:, :, None] * prof).astype(np.float32).ravel()
    b = np.minimum((u * ROW_BINS).astype(np.int32), ROW_BINS - 1)
    return table[idx * ROW_BINS + b]


def read_spot(path, x, y, by_zone=False):
    """4.15.0 (click to fix): the vote at a map point (image coordinates): the median of the 3 x 3 pixels around it.
    by_zone: path is the zone preview (vote + 10 x zone); returns (zone, vote) with the zone of the clicked pixel.
    None outside the image or on no-data."""
    ds = safe_gdal_open(path) if path and os.path.isfile(path) else None
    if ds is None:
        return None
    gt = ds.GetGeoTransform()
    inv = gdal.InvGeoTransform(gt)
    if inv is None:
        return None
    px = int(math.floor(inv[0] + inv[1] * x + inv[2] * y))
    py = int(math.floor(inv[3] + inv[4] * x + inv[5] * y))
    if not (0 <= px < ds.RasterXSize and 0 <= py < ds.RasterYSize):
        return None
    x0, y0 = max(0, px - 1), max(0, py - 1)
    w, h = min(ds.RasterXSize, px + 2) - x0, min(ds.RasterYSize, py + 2) - y0
    a = ds.GetRasterBand(1).ReadAsArray(x0, y0, w, h).astype(np.float64)
    centre = a[py - y0, px - x0]
    if centre == NODATA or not np.isfinite(centre) or centre < 0:
        return None
    if by_zone:
        zone = int(math.floor(centre / 10.0 + 1e-9))
        same = (a != NODATA) & np.isfinite(a) & (np.floor(a / 10.0 + 1e-9) == zone)
        return zone, float(np.median(a[same] - 10.0 * zone))
    ok = (a != NODATA) & np.isfinite(a) & (a >= 0) & (a <= 1)
    return 0, float(np.median(a[ok]))


def threshold_to_fix(vote, now, want_plant, low=0.15, high=0.95):
    """4.15.0 (click to fix): the slider value nearest to `now` that makes a pixel with this vote plant (or soil).
    A pixel is plant when vote >= threshold - 0.05. None when it already is, or no slider value can do it."""
    edge = math.floor((vote + 0.05) * 100 + 1e-6) / 100.0  # the highest threshold at which it is plant
    if want_plant:
        if vote >= max(0.0, now - 0.05) - 1e-9:
            return None
        return round(edge, 2) if edge >= low else None
    if vote < max(0.0, now - 0.05) - 1e-9:
        return None
    t = round(edge + 0.01, 2)
    return t if t <= high else None


# 4.15.0: hand labels to measure the mask with numbers, not by eye
CHECK_POINTS = 100
PLANT_WORDS = ("plant", "p", "1", "yes", "y", "crop", "weed")
SOIL_WORDS = ("soil", "s", "0", "no", "n", "ground", "bare")


def make_check_points(path, out_path, n=CHECK_POINTS, by_zone=False, seed=None):
    """Random points to label by hand (field 'label': plant or soil), spread evenly over the zones when by_zone (path
    is then the zone preview, vote + 10 x zone), else over the image (path is the vote). The points carry no PPE
    answer, so the labels are not swayed by it. Writes a GeoPackage; returns how many points per zone."""
    ds = safe_gdal_open(path)
    if ds is None:
        raise ValueError("The result of this run is missing; run PPE again.")
    W, H = ds.RasterXSize, ds.RasterYSize
    gt = ds.GetGeoTransform()
    f = max(1, int(math.ceil(math.sqrt(W * H / 4.0e6))))  # read at most about 4 million pixels to pick from
    bx, by = max(1, W // f), max(1, H // f)
    a = ds.GetRasterBand(1).ReadAsArray(buf_xsize=bx, buf_ysize=by).astype(np.float64)
    ok = (a != NODATA) & np.isfinite(a) & (a >= 0)
    zone = np.where(ok, np.floor(a / 10.0 + 1e-9), -1).astype(int) if by_zone else np.where(ok, 0, -1)
    zones = sorted(int(z) for z in np.unique(zone[zone >= (1 if by_zone else 0)]))
    if not zones:
        raise ValueError("No pixels to place points on.")
    rng = np.random.default_rng(seed)
    per = [n // len(zones) + (1 if i < n % len(zones) else 0) for i in range(len(zones))]
    picks = []
    for z, k in zip(zones, per):
        idx = np.flatnonzero(zone == z)
        if not idx.size:
            continue
        for i in rng.choice(idx, size=min(k, idx.size), replace=False):
            r, c = divmod(int(i), bx)
            # a random full-resolution pixel inside the coarse cell, at its centre
            px = min(W - 1, int(c * W / bx + rng.uniform(0, W / bx)))
            py = min(H - 1, int(r * H / by + rng.uniform(0, H / by)))
            x = gt[0] + (px + 0.5) * gt[1] + (py + 0.5) * gt[2]
            y = gt[3] + (px + 0.5) * gt[4] + (py + 0.5) * gt[5]
            picks.append((z, x, y))
    rng.shuffle(picks)  # so the zones are not labelled one after the other
    driver = ogr.GetDriverByName("GPKG")
    if os.path.exists(out_path):
        driver.DeleteDataSource(out_path)
    out = driver.CreateDataSource(out_path)
    srs = None
    if ds.GetProjection():
        srs = osr.SpatialReference()
        srs.ImportFromWkt(ds.GetProjection())
    layer = out.CreateLayer("ppe_check_points", srs=srs, geom_type=ogr.wkbPoint)
    for name, kind in (("point", ogr.OFTInteger), ("zone", ogr.OFTInteger), ("label", ogr.OFTString)):
        layer.CreateField(ogr.FieldDefn(name, kind))
    counts = {}
    layer.StartTransaction()
    for i, (z, x, y) in enumerate(picks, start=1):
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField("point", i)
        feat.SetField("zone", int(z))
        feat.SetField("label", "")
        g = ogr.Geometry(ogr.wkbPoint)
        g.AddPoint_2D(x, y)
        feat.SetGeometry(g)
        layer.CreateFeature(feat)
        counts[int(z)] = counts.get(int(z), 0) + 1
    layer.CommitTransaction()
    out = None
    return {"path": out_path, "points": len(picks), "per_zone": counts}


def read_labels(points_path):
    """(x, y, is_plant) of every labelled point in a point file (field 'label', or 'class'); unlabelled are skipped."""
    src = ogr.Open(points_path)
    if src is None:
        raise ValueError("Cannot open the point file.")
    layer = src.GetLayer(0)
    defn = layer.GetLayerDefn()
    names = [defn.GetFieldDefn(i).GetName().lower() for i in range(defn.GetFieldCount())]
    field = next((f for f in ("label", "class", "truth") if f in names), None)
    if field is None:
        raise ValueError("The point file needs a field 'label' with plant or soil.")
    out = []
    srs = layer.GetSpatialRef()
    for feat in layer:
        value = str(feat.GetField(defn.GetFieldDefn(names.index(field)).GetName()) or "").strip().lower()
        g = feat.GetGeometryRef()
        if g is None or not value:
            continue
        if value in PLANT_WORDS:
            out.append((g.GetX(), g.GetY(), True))
        elif value in SOIL_WORDS:
            out.append((g.GetX(), g.GetY(), False))
    return out, (srs.ExportToWkt() if srs is not None else "")


def score_labels(points_path, path, thresholds, by_zone=False):
    """4.15.0: how well the current sliders agree with hand labels. path: the zone preview (vote + 10 x zone) when
    by_zone, else the vote; thresholds: [rest of image, zone 1, zone 2, ...] (or [threshold]). Returns overall and
    per-zone agreement, and per zone the slider that agrees best with the labels."""
    labels, wkt = read_labels(points_path)
    ds = safe_gdal_open(path)
    if ds is None:
        raise ValueError("The result of this run is missing; run PPE again.")
    ct = None
    if wkt and ds.GetProjection():
        a_srs, b_srs = osr.SpatialReference(), osr.SpatialReference()
        a_srs.ImportFromWkt(wkt)
        b_srs.ImportFromWkt(ds.GetProjection())
        for x in (a_srs, b_srs):
            x.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        if not a_srs.IsSame(b_srs):
            ct = osr.CoordinateTransformation(a_srs, b_srs)
    inv = gdal.InvGeoTransform(ds.GetGeoTransform())
    band = ds.GetRasterBand(1)
    rows = []
    for x, y, plant in labels:
        if ct is not None:
            x, y = ct.TransformPoint(x, y)[:2]
        px = int(math.floor(inv[0] + inv[1] * x + inv[2] * y))
        py = int(math.floor(inv[3] + inv[4] * x + inv[5] * y))
        if not (0 <= px < ds.RasterXSize and 0 <= py < ds.RasterYSize):
            continue
        val = float(band.ReadAsArray(px, py, 1, 1)[0, 0])
        if val == NODATA or not np.isfinite(val) or val < 0:
            continue
        zone = int(math.floor(val / 10.0 + 1e-9)) if by_zone else 0
        rows.append((zone, val - 10.0 * zone, plant))
    if not rows:
        raise ValueError("No labelled point falls on the image. Type plant or soil in the 'label' field first.")
    thr = [float(t) for t in thresholds] or [0.5]

    def agree(sub, t):
        hit = [(v >= max(0.0, t - 0.05) - 1e-9) == p for _z, v, p in sub]
        return 100.0 * sum(hit) / len(hit)

    def stats(sub, t):
        tp = sum(1 for _z, v, p in sub if p and v >= max(0.0, t - 0.05) - 1e-9)
        fp = sum(1 for _z, v, p in sub if not p and v >= max(0.0, t - 0.05) - 1e-9)
        fn = sum(1 for _z, v, p in sub if p and v < max(0.0, t - 0.05) - 1e-9)
        return {
            "points": len(sub),
            "plant_points": sum(1 for r in sub if r[2]),
            "agreement": agree(sub, t),
            "plants_found": 100.0 * tp / (tp + fn) if tp + fn else None,
            "plant_calls_right": 100.0 * tp / (tp + fp) if tp + fp else None,
        }

    per = []
    hits = 0
    for z in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == z]
        t = thr[z] if z < len(thr) else thr[0]
        st = stats(sub, t)
        st["zone"], st["threshold"] = z, t
        cand = np.round(np.arange(0.15, 0.951, 0.01), 2)
        scores = [agree(sub, c) for c in cand]
        top = max(scores)
        good = [float(c) for c, sc in zip(cand, scores) if sc >= top - 1e-9]
        st["best_threshold"] = min(good, key=lambda c: abs(c - t))  # the best one nearest to the slider now
        st["best_agreement"] = top
        per.append(st)
        hits += st["agreement"] * len(sub) / 100.0
    return {
        "points": len(rows),
        "agreement": 100.0 * hits / len(rows),
        "zones": per,
        "skipped": len(labels) - len(rows),
    }


RUN_DIR_RE = re.compile(r"^ppe_\d{8}_\d{6}$")  # the run folders PPE makes in the working cache
KEEP_RUNS = 5


def clean_old_runs(work_dir, keep=KEEP_RUNS, protect=()):
    """4.15.0: each run leaves about 100 MB in the working cache. Remove the run folders PPE made there (ppe_ +
    date and time, holding PPE's own files), except the newest `keep` and every folder in `protect` (the result on
    screen, the one undo brings back, and any folder a map layer still reads). Finalized masks are written to the
    output folder, never here. Files QGIS still holds open are skipped. Returns (folders removed, MB freed)."""
    if not work_dir or not os.path.isdir(work_dir):
        return 0, 0.0
    guard = set()
    for p in protect or ():
        if p:
            guard.add(os.path.normcase(os.path.abspath(p)))
    runs = sorted(
        (d for d in os.listdir(work_dir) if RUN_DIR_RE.match(d) and os.path.isdir(os.path.join(work_dir, d))),
        reverse=True,
    )
    removed, freed = 0, 0
    for name in runs[max(0, int(keep)):]:
        path = os.path.join(work_dir, name)
        if os.path.normcase(os.path.abspath(path)) in guard:
            continue
        files = os.listdir(path)
        if files and not any(f.startswith(("vote_fraction", "ppe_")) for f in files):
            continue  # not a PPE run folder after all: leave it alone
        size = 0
        for root, _dirs, names in os.walk(path):
            for f in names:
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            removed += 1
            freed += size
    return removed, freed / 1e6


def findings_histograms(findings_path, vote_path, levels=1200):
    """For each finding code, how many pixels have each vote value (votes rounded to 1/1200):
    from these the share of the plant in every category follows for any threshold."""
    f_ds = safe_gdal_open(findings_path)
    v_ds = safe_gdal_open(vote_path)
    width, height = v_ds.RasterXSize, v_ds.RasterYSize
    n = max(FINDING_CODES) + 1
    hist = np.zeros((n, levels + 1), np.int64)
    for y in range(0, height, 512):
        h = min(512, height - y)
        v = v_ds.GetRasterBand(1).ReadAsArray(0, y, width, h)
        f = f_ds.GetRasterBand(1).ReadAsArray(0, y, width, h)
        valid = (v != NODATA) & np.isfinite(v) & (v >= 0) & (v <= 1) & (f != 255)
        q = np.rint(v[valid] * levels).astype(np.intp)
        code = np.clip(f[valid].astype(np.intp), 0, n - 1)
        hist += np.bincount(code * (levels + 1) + q, minlength=n * (levels + 1)).reshape(n, levels + 1)
    return hist.tolist()


def finding_shares(hist, threshold, levels=1200):
    """Percent of the plant (vote >= threshold - 0.05) in each finding code (0 for codes an older
    run did not have)."""
    hist = np.asarray(hist)
    start = int(np.ceil(max(0.0, threshold - 0.05) * levels - 1e-9))
    plant = hist[:, start:].sum(axis=1)
    total = plant.sum()
    return {k: 100.0 * plant[k] / total if total and k < plant.size else 0.0 for k in FINDING_CODES}


def physical_memory_bytes():
    """Total RAM of the computer (macOS, Linux, Windows); 4 GB if it cannot be read."""
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            value = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if value > 0:
                return float(value)
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong),
                    ("page_total", ctypes.c_ulonglong),
                    ("page_available", ctypes.c_ulonglong),
                    ("virtual_total", ctypes.c_ulonglong),
                    ("virtual_available", ctypes.c_ulonglong),
                    ("extended", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.total)
    except Exception:
        _LOG.debug("PPE: ignored error", exc_info=True)
    return 4.0 * 1024**3


def _interp_columns(grid, width, grid_w):
    """First half of _bilinear_interp_block, done once per run: every grid row interpolated to full width."""
    step_x = float(width) / max(1, grid_w)
    x_idx = np.clip((np.arange(width, dtype=np.float32) + 0.5) / step_x - 0.5, 0, grid_w - 1)
    x0 = np.floor(x_idx).astype(int)
    x1 = np.minimum(x0 + 1, grid_w - 1)
    fx = (x_idx - x0)[None, :]
    return (1.0 - fx) * grid[:, x0] + fx * grid[:, x1]


def build_overviews(path, resampling="AVERAGE", external=False):
    """4.12.0: overviews (pyramids) so QGIS draws a large output fast when zoomed out. external=True writes a
    separate .ovr file, safe while the image is open in QGIS. Small images get none. Never fails a job."""
    try:
        ds = gdal.Open(path, gdal.GA_ReadOnly if external else gdal.GA_Update)
        if ds is None or ds.GetRasterBand(1).GetOverviewCount() > 0:
            return False
        levels, f = [], 2
        while max(ds.RasterXSize, ds.RasterYSize) / f >= 256:
            levels.append(f)
            f *= 2
        if not levels:
            return False
        gdal.SetConfigOption("COMPRESS_OVERVIEW", "DEFLATE")
        try:
            ds.BuildOverviews(resampling, levels)
        finally:
            gdal.SetConfigOption("COMPRESS_OVERVIEW", None)
        ds = None
        return True
    except Exception:
        return False


def _strip_thinning(ds):
    """4.11.1: a thinned read (the fitting sample) of a compressed file without overviews is done in full-
    resolution strips on several threads (_thinned_read): the same pixels, up to 8 x faster (IH, 5 bands,
    pixel-interleaved DEFLATE: 6.2 s -> 0.8 s on 2 threads). Other files keep GDAL's own thinned read."""
    try:
        comp = (ds.GetMetadata("IMAGE_STRUCTURE") or {}).get("COMPRESSION")
        return (
            bool(comp) and ds.GetRasterBand(1).GetOverviewCount() == 0 and ds.RasterXSize * ds.RasterYSize > 4_000_000
        )
    except Exception:
        return False


def _thinned_read(path, band_list, bx, by, threads=2, strip=512):
    """Exactly what ds.ReadAsArray(0, 0, W, H, buf_xsize=bx, buf_ysize=by, band_list=...) returns (GDAL's
    nearest pixel: column floor((i + 0.5) * W / bx), the same for rows), read as full-resolution strips in
    parallel, each thread with its own dataset. Returns (bands, by, bx)."""
    from concurrent.futures import ThreadPoolExecutor

    ds = safe_gdal_open(path)
    W, H = ds.RasterXSize, ds.RasterYSize
    ds = None
    cols = np.minimum(np.floor((np.arange(bx) + 0.5) * (W / bx) + 1e-10).astype(np.int64), W - 1)
    rows = np.minimum(np.floor((np.arange(by) + 0.5) * (H / by) + 1e-10).astype(np.int64), H - 1)
    local = threading.local()

    def one(y0):
        sel = rows[(rows >= y0) & (rows < y0 + strip)]
        if not len(sel):
            return y0, None
        if not hasattr(local, "ds"):
            local.ds = safe_gdal_open(path)
        a = local.ds.ReadAsArray(0, y0, W, min(strip, H - y0), band_list=list(band_list))
        a = a if a.ndim == 3 else a[None]
        return y0, a[:, sel - y0][:, :, cols]

    with ThreadPoolExecutor(max_workers=max(1, min(8, int(threads or 1)))) as pool:
        parts = [p for _y, p in sorted(pool.map(one, range(0, H, strip)), key=lambda t: t[0]) if p is not None]
    return np.concatenate(parts, axis=1)


def _interp_rows(columns, y, h, grid_h, height):
    """Second half: the same result as _bilinear_interp_block for rows y .. y+h."""
    step_y = float(height) / max(1, grid_h)
    y_idx = np.clip((np.arange(y, y + h, dtype=np.float32) + 0.5) / step_y - 0.5, 0, grid_h - 1)
    y0 = np.floor(y_idx).astype(int)
    y1 = np.minimum(y0 + 1, grid_h - 1)
    fy = (y_idx - y0)[:, None]
    return ((1.0 - fy) * columns[y0] + fy * columns[y1]).astype(np.float32)


# 4.13.0: images cut into plots. When the valid pixels fall apart into many separate plots, the
# plots can look completely different (a closed green canopy next to pale plots of thin plants).
# Tiles then mix plots, and one field-wide fit splits green plots from pale plots instead of plants
# from soil. With "fit by plot" every plot gets its own local shift (the same rules as a tile) and
# its own ground brightness for the RGB darkness layer.
LDARK = "ldark"  # RGB images: how much darker a pixel is than the bright ground nearby (see below)
LDARK_LABEL = "darker than the ground nearby"
PLOT_MIN_PIECES = 4  # at least this many separate plots before the image counts as cut into plots
PLOT_MIN_SHARE = 0.9  # ... and those plots hold at least this share of the valid pixels
GROUND_PERCENTILE = 80.0  # ground brightness of a plot or tile: its 80th brightness percentile


def _label_pieces(mask):
    """8-connected pieces of a 2-D bool array: (labels int32, count). SciPy when available, else GDAL."""
    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
        return lab.astype(np.int32), int(n)
    except ImportError:
        pass
    h, w = mask.shape
    mem = gdal.GetDriverByName("MEM")
    src = mem.Create("", w, h, 1, gdal.GDT_Byte)
    src.SetGeoTransform((0, 1, 0, 0, 0, 1))
    band = src.GetRasterBand(1)
    band.WriteArray(mask.astype(np.uint8))
    vec = ogr.GetDriverByName("Memory").CreateDataSource("pieces")
    lay = vec.CreateLayer("pieces", None, ogr.wkbPolygon)
    lay.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(band, band, lay, 0, ["8CONNECTED=8"])
    feats = list(lay)
    for k, f in enumerate(feats, 1):
        f.SetField("v", k)
        lay.SetFeature(f)
    out = mem.Create("", w, h, 1, gdal.GDT_Int32)
    out.SetGeoTransform((0, 1, 0, 0, 0, 1))
    gdal.RasterizeLayer(out, [1], lay, options=["ATTRIBUTE=v"])
    return out.GetRasterBand(1).ReadAsArray().astype(np.int32), len(feats)


def detect_plots(valid, force=False, min_pixels=150):
    """Plots on the sample grid when the image is cut into separate plots (nodata between them).
    Returns (labels, count) with labels 1..count on the plots, extended a few cells into the gaps so
    full-resolution edge pixels find their plot; or (None, 0) when the image is not cut into plots."""
    lab, n = _label_pieces(valid)
    if n < 2:
        return None, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1).astype(np.int64)
    sizes[0] = 0
    total = max(1, int(sizes.sum()))
    big = sizes >= max(min_pixels, 0.002 * total)
    k = int(big.sum())
    share = float(sizes[big].sum()) / total
    if k < 2 or (not force and (k < PLOT_MIN_PIECES or share < PLOT_MIN_SHARE)):
        return None, 0
    new = np.zeros(n + 1, np.int32)
    new[np.nonzero(big)[0]] = np.arange(1, k + 1, dtype=np.int32)
    labels = new[lab]
    for _ in range(3):  # reach a few cells into the gaps (no plot overwrites another)
        grown = labels.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = np.roll(np.roll(labels, dy, 0), dx, 1)
                take = (grown == 0) & (shifted > 0)
                grown[take] = shifted[take]
        labels = grown
    return labels, k


def _zone_names(k, what):
    """Zone names from the palest to the greenest, e.g. 'zone 1: palest plots'."""
    if k == 1:
        tags = ("crop",)
    elif k == 2:
        tags = ("palest", "greenest")
    elif k == 3:
        tags = ("palest", "middle", "greenest")
    else:
        tags = ("palest",) + tuple("level {}".format(i) for i in range(2, k)) + ("greenest",)
    return tuple("zone {}: {} {}".format(i + 1, t, what) for i, t in enumerate(tags))


def _kmeans_1d(x, k, iters=50):
    centers = np.percentile(x, np.linspace(10, 90, k))
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - centers[None, :]), axis=1)
        new = np.array([x[lab == j].mean() if (lab == j).any() else centers[j] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return np.sort(centers)


def _box_mean(a, size):
    """Mean over a size x size window (separable, edges padded by reflection); no SciPy needed."""
    size = max(1, int(size))
    if size == 1:
        return a
    pad = size // 2
    k = np.ones(size) / size
    b = np.pad(a, pad, mode="reflect")
    b = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, b)
    b = np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, b)
    return b[: a.shape[0], : a.shape[1]]


def detect_zones(gli, bright, valid, pixel_m, max_zones=4, min_gap=0.0, min_share=0.02):
    """4.14.0: areas of a whole field (not cut into plots) that look different. First the crop area is told
    from bare ground (roads, alleys, field edges) by its texture: crop rows make the brightness change
    within a metre, bare ground is smooth. Inside the crop area, 2 or 3 zones by greenness averaged over
    about 3 m (closed canopy, small plants, pale plants). Returns (labels, k, bare): labels 1..k are the
    crop zones, k+1 is bare ground; or (None, 0, False) when the crop area looks the same everywhere."""
    ok = valid & np.isfinite(gli) & np.isfinite(bright)
    if ok.sum() < 2000:
        return None, 0, False
    w = ok.astype(np.float64)
    t = max(3, int(round(1.0 / max(pixel_m, 1e-6))) | 1)  # about 1 m
    b = np.where(ok, bright, 0.0).astype(np.float64)
    n1 = np.maximum(_box_mean(w, t), 1e-6)
    m = _box_mean(b, t) / n1
    sd = np.sqrt(np.maximum(_box_mean(b * b, t) / n1 - m * m, 0.0))
    cv = sd / np.maximum(m, 1e-6)
    z = max(3, int(round(3.0 / max(pixel_m, 1e-6))) | 1)  # about 3 m
    n3 = np.maximum(_box_mean(w, z), 1e-6)
    texture = _box_mean(np.where(ok, cv, 0.0), z) / n3
    green = _box_mean(np.where(ok, gli, 0.0).astype(np.float64), z) / n3
    cut = otsu(texture[ok])
    crop = ok & (texture >= cut) if np.isfinite(cut) else ok.copy()
    bare_share = 1.0 - crop.sum() / float(ok.sum())
    has_bare = bare_share >= 0.05 and crop.sum() >= 1000
    if not has_bare:
        crop = ok
    vals = green[crop]
    best = None
    if max_zones == 1 and has_bare:  # 4.15.1: one crop zone and bare ground
        labels = np.where(crop, 1, 2).astype(np.int32)
        labels[~valid] = 0
        return labels, 1, True
    for k in range(max_zones, 1, -1):
        centers = _kmeans_1d(vals[:: max(1, vals.size // 50000)], k)
        if np.min(np.diff(centers)) < min_gap:
            continue
        lab = np.argmin(np.abs(green[..., None] - centers[None, None, :]), axis=2) + 1
        shares = np.bincount(lab[crop], minlength=k + 1)[1:] / float(crop.sum())
        if shares.min() < min_share:
            continue
        best = (lab.astype(np.int32), k)
        break
    if best is None:
        return None, 0, False
    labels, k = best
    labels[~crop] = k + 1 if has_bare else 0
    labels[~valid] = 0
    return labels, k, has_bare


GRID_CELL_M = 0.4  # the plot finder works on cells of at least 40 cm, so crop rows (< 1 m apart) blur away


def _grid_dips(G, ok, axis, win, smooth):
    """Alley cells along one axis of the rotated frame: in bands `win` cells wide (half overlapping), the mean
    greenness across the band dips well below the greenness on both sides (an alley is a narrow straight line of
    bare soil between plots)."""
    out = np.zeros(G.shape, bool)
    size = G.shape[0] if axis == 0 else G.shape[1]
    span = G.shape[1] if axis == 0 else G.shape[0]
    for s0 in range(0, span, max(1, win // 2)):
        sl = (slice(None), slice(s0, s0 + win)) if axis == 0 else (slice(s0, s0 + win), slice(None))
        g_, o_ = G[sl], ok[sl]
        n = o_.sum(1 if axis == 0 else 0)
        good = n >= 0.6 * min(win, o_.shape[1 if axis == 0 else 0])
        if good.sum() < 4 * smooth:
            continue
        with np.errstate(all="ignore"):
            p = np.where(good, np.where(o_, g_, 0.0).sum(axis=1 if axis == 0 else 0) / np.maximum(n, 1), np.nan)
        # an alley is lower than BOTH sides (1.5 to 4 m away); the edge of a wide pale strip is not
        near = max(2, smooth * 3 // 8)
        pad = np.pad(p, smooth, mode="edge")
        left = np.stack([pad[smooth - k: smooth - k + size] for k in range(near, smooth + 1)])
        right = np.stack([pad[smooth + k: smooth + k + size] for k in range(near, smooth + 1)])
        with np.errstate(all="ignore"):
            dip = np.fmin(np.nanmedian(left, 0), np.nanmedian(right, 0)) - p
        dv = dip[np.isfinite(dip)]
        if dv.size < 10:
            continue
        hit = good & (dip > max(0.03, 4.0 * float(np.median(np.abs(dv)))))
        out[sl] |= (hit[:, None] if axis == 0 else hit[None, :]) & o_
    return out


def _extend_runs(lines, stop, area, min_run, max_len):
    """Alley segments (runs along axis 1) found in some bands only are carried on along their own line, through
    the crop area, until a cross alley or the field edge (at most max_len cells)."""
    out = lines.copy()
    for y in np.nonzero(lines.any(1))[0]:
        xs = np.nonzero(lines[y])[0]
        cut = np.nonzero(np.diff(xs) > 1)[0]
        for a, e in zip(np.r_[xs[0], xs[cut + 1]], np.r_[xs[cut], xs[-1]]):
            if e - a + 1 < min_run:
                continue
            for step, x in ((-1, a - 1), (1, e + 1)):
                k = 0
                while 0 <= x < lines.shape[1] and k < max_len and area[y, x] and not stop[y, x]:
                    out[y, x] = True
                    x += step
                    k += 1
    return out


def detect_plot_grid(gli, bright, valid, pixel_m, min_plots=6):
    """4.14.1: the plots of a whole-field image (not cut into plots), found from the straight alleys of bare
    soil between them. The row direction comes from the greenness gradients; in a frame turned to it, alleys
    are dips of greenness along and across the rows. Returns (labels, count) on the sample grid, with labels
    1..count reaching a few cells into the alleys, or (None, 0) when no plot grid is found."""
    f = max(1, int(math.ceil(GRID_CELL_M / max(pixel_m, 1e-6) - 1e-6)))
    H0, W0 = valid.shape
    if f > 1:
        h, w = H0 // f, W0 // f
        if h < 20 or w < 20:
            return None, 0

        def coarse(a):
            return a[: h * f, : w * f].reshape(h, f, w, f).mean(axis=(1, 3))

        share = coarse(valid.astype(np.float32))
        g_c = coarse(np.where(valid, gli, 0.0)) / np.maximum(share, 1e-6)
        b_c = coarse(np.where(valid, bright, 0.0)) / np.maximum(share, 1e-6)
        gli, bright, valid = g_c, b_c, share >= 0.5
    pix = pixel_m * f
    valid = valid & np.isfinite(gli) & np.isfinite(bright)
    H, W = valid.shape
    if valid.sum() < 2000:
        return None, 0
    win, smooth = int(round(20.0 / pix)), int(round(4.0 / pix))
    if min(H, W) < 2 * win or smooth < 2:
        return None, 0  # the image is too small to hold several plots
    g0 = np.where(valid, gli, 0.0).astype(np.float64)
    gy, gx = np.gradient(g0)
    m = valid & np.isfinite(gx) & np.isfinite(gy)
    jxx, jyy, jxy = float((gx[m] ** 2).sum()), float((gy[m] ** 2).sum()), float((gx[m] * gy[m]).sum())
    ang = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy)) + 90.0  # rows run across the strongest gradients
    ang = (ang + 45.0) % 90.0 - 45.0  # the grid has two directions: use the one nearer the image axes
    s, c = math.sin(math.radians(ang)), math.cos(math.radians(ang))
    D = int(math.ceil(math.hypot(H, W)))
    v, u = np.mgrid[0:D, 0:D].astype(np.float32) - D / 2.0
    xi = np.round(u * c - v * s + W / 2.0).astype(np.int32)
    yi = np.round(u * s + v * c + H / 2.0).astype(np.int32)
    inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    xi, yi = xi.clip(0, W - 1), yi.clip(0, H - 1)
    ok = inside & valid[yi, xi]
    G = np.where(ok, gli[yi, xi], np.nan).astype(np.float32)
    # crop area: crop rows make brightness change within a metre, bare ground is smooth (as in detect_zones)
    wv = valid.astype(np.float64)
    t = max(3, int(round(1.0 / pix)) | 1)
    n1 = np.maximum(_box_mean(wv, t), 1e-6)
    bb = np.where(valid, bright, 0.0).astype(np.float64)
    mb = _box_mean(bb, t) / n1
    cv = np.sqrt(np.maximum(_box_mean(bb * bb, t) / n1 - mb * mb, 0.0)) / np.maximum(mb, 1e-6)
    z = max(3, int(round(3.0 / pix)) | 1)
    texture = _box_mean(np.where(valid, cv, 0.0), z) / np.maximum(_box_mean(wv, z), 1e-6)
    cut = otsu(texture[valid])
    crop = valid & (texture >= cut) if np.isfinite(cut) else valid.copy()
    C = ok & crop[yi, xi]
    across = _grid_dips(G, ok, 0, win, smooth)
    along = _grid_dips(G, ok, 1, win, smooth)
    max_len, min_run = int(round(30.0 / pix)), max(3, int(round(6.0 / pix)))
    lines = _extend_runs(across, along, C, min_run, max_len) | _extend_runs(along.T, across.T, C.T, min_run, max_len).T
    alley = np.zeros((H, W), bool)
    alley[yi[lines & ok], xi[lines & ok]] = True
    grown = alley.copy()  # close one-cell gaps left by the rotation
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(alley, dy, 0), dx, 1)
    lab, n = _label_pieces(crop & ~grown)
    if n < 2:
        return None, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1).astype(np.int64)
    sizes[0] = 0
    big = sizes >= (6.0 / pix) ** 2  # a plot is at least about 6 m x 6 m
    k = int(big.sum())
    if k < min_plots or sizes[big].sum() < 0.5 * crop.sum():
        return None, 0
    # the plots must come from the alleys: without them the crop area would not fall into (nearly) as many pieces
    lab0, n0 = _label_pieces(crop)
    sizes0 = np.bincount(lab0.ravel(), minlength=n0 + 1)[1:]
    if k < int((sizes0 >= (6.0 / pix) ** 2).sum()) + min_plots - 2:
        return None, 0
    new = np.zeros(n + 1, np.int32)
    new[np.nonzero(big)[0]] = np.arange(1, k + 1, dtype=np.int32)
    labels = new[lab]
    for _ in range(3):  # reach into the alleys, so their pixels find a plot
        g2 = labels.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sh = np.roll(np.roll(labels, dy, 0), dx, 1)
                take = (g2 == 0) & (sh > 0) & valid
                g2[take] = sh[take]
        labels = g2
    if f > 1:
        full = np.zeros((H0, W0), np.int32)
        full[: H * f, : W * f] = np.repeat(np.repeat(labels, f, 0), f, 1)
        if H * f < H0:
            full[H * f:, :] = full[H * f - 1: H * f, :]
        if W * f < W0:
            full[:, W * f:] = full[:, W * f - 1: W * f]
        labels = full
    return labels, k


def plot_labels_from_file(path, layer_name, raster_wkt, gt, width, height, s_rows, s_cols):
    """4.14.0: the plots of a plot-boundary file on the sample grid (labels 1..n in file order; where plots
    overlap the later one wins) and their outlines in image coordinates."""
    datasource, layer, _info = open_plot_file(path, layer_name)
    transform = _plot_transform(layer, raster_wkt)
    mem = gdal.GetDriverByName("MEM").Create("", s_cols, s_rows, 1, gdal.GDT_Int32)
    mem.SetGeoTransform((gt[0], gt[1] * width / float(s_cols), gt[2], gt[3], gt[4], gt[5] * height / float(s_rows)))
    if raster_wkt:
        mem.SetProjection(raster_wkt)
    vec = ogr.GetDriverByName("Memory").CreateDataSource("plots")
    srs = osr.SpatialReference()
    if raster_wkt:
        srs.ImportFromWkt(raster_wkt)
    out = vec.CreateLayer("plots", srs if raster_wkt else None, ogr.wkbMultiPolygon)
    out.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    outlines = []
    layer.ResetReading()
    for feature in layer:
        try:
            geometry = _plot_geometry(feature, transform)
        except Exception:
            geometry = None
        if geometry is None:
            continue
        outlines.append(geometry.ExportToWkt())
        f = ogr.Feature(out.GetLayerDefn())
        f.SetField("v", len(outlines))
        f.SetGeometry(geometry)
        out.CreateFeature(f)
    if not outlines:
        return None, 0, []
    gdal.RasterizeLayer(mem, [1], out, options=["ATTRIBUTE=v"])
    labels = mem.GetRasterBand(1).ReadAsArray().astype(np.int32)
    return labels, len(outlines), outlines


def group_plots(values, labels, count, valid, max_zones=4, min_gap=0.0, min_plots=1):
    """4.14.0: plots grouped into 2 or 3 zones by how green they are (median of `values` per plot), so the
    user gets one threshold slider per zone instead of one per plot. Returns (zone of every plot 0..count,
    number of zones, median greenness per zone), zone 0 = no zone; or (None, 0, []) when the plots look alike."""
    med = np.full(count + 1, np.nan, np.float32)
    for p in range(1, count + 1):
        v = values[(labels == p) & valid]
        v = v[np.isfinite(v)]
        if v.size >= 30:
            med[p] = float(np.median(v))
    have = np.isfinite(med[1:])
    if have.sum() < 2:
        return None, 0, []
    x = med[1:][have].astype(np.float64)
    for k in range(max_zones, 1, -1):
        centers = _kmeans_1d(x, k)
        if np.min(np.diff(centers)) < min_gap:
            continue
        zone = np.argmin(np.abs(med[1:, None] - centers[None, :]), axis=1) + 1
        zone[~have] = 0
        sizes = np.bincount(zone[have], minlength=k + 1)[1:]
        if sizes.min() < min_plots:
            continue
        return np.concatenate([[0], zone]).astype(np.int32), k, [float(c) for c in centers]
    return None, 0, []


def zone_outlines(zone_of_plot, labels, k, gt, width, height, raster_wkt, plot_outlines=None):
    """One (multi)polygon per zone, in image coordinates, as WKT: the union of its plots' outlines when the
    plots come from a file, else the plots traced on the sample grid."""
    out = []
    for z in range(1, k + 1):
        members = [p for p in range(1, len(zone_of_plot)) if zone_of_plot[p] == z]
        if plot_outlines:
            geom = ogr.Geometry(ogr.wkbMultiPolygon)
            for p in members:
                g = ogr.CreateGeometryFromWkt(plot_outlines[p - 1])
                if g is None:
                    continue
                if g.GetGeometryType() in (ogr.wkbPolygon, ogr.wkbPolygon25D):
                    geom.AddGeometry(g)
                else:
                    for i in range(g.GetGeometryCount()):
                        geom.AddGeometry(g.GetGeometryRef(i))
            out.append(geom.ExportToWkt())
            continue
        s_rows, s_cols = labels.shape
        mask = np.isin(labels, members).astype(np.uint8)
        mem = gdal.GetDriverByName("MEM").Create("", s_cols, s_rows, 1, gdal.GDT_Byte)
        mem.SetGeoTransform((gt[0], gt[1] * width / float(s_cols), gt[2], gt[3], gt[4], gt[5] * height / float(s_rows)))
        band = mem.GetRasterBand(1)
        band.WriteArray(mask)
        vec = ogr.GetDriverByName("Memory").CreateDataSource("z")
        lay = vec.CreateLayer("z", None, ogr.wkbPolygon)
        lay.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
        gdal.Polygonize(band, band, lay, 0, [])
        geom = ogr.Geometry(ogr.wkbMultiPolygon)
        for f in lay:
            g = f.GetGeometryRef()
            if g is not None:
                geom.AddGeometry(g.Clone())
        out.append(geom.ExportToWkt())
    return out


def plot_offsets(layer, valid, labels, count, split, low, high, min_pixels=80):
    """local_offsets with plots instead of tiles: the same safeguards, one shift per plot (index 0 = none)."""
    out = np.zeros(count + 1, np.float32)
    for p in range(1, count + 1):
        values = layer[(labels == p) & valid]
        values = values[np.isfinite(values)]
        if values.size < min_pixels:
            continue
        clear_soil = float((values < low).mean())
        if clear_soil < 0.05 or clear_soil > 0.95:
            continue
        local = otsu(values)
        out[p] = (min(max(local, low), high) - split) if np.isfinite(local) else 0.0
    return out


def rgb_brightness(bands):
    return (bands["red"] + bands["green"] + bands["blue"]) / 3.0


def ground_by_plot(bright, valid, labels, count):
    """Ground brightness of every plot (index 0: the whole field)."""
    field = float(np.nanpercentile(bright[valid], GROUND_PERCENTILE)) if valid.any() else 1.0
    out = np.full(count + 1, field, np.float32)
    for p in range(1, count + 1):
        values = bright[(labels == p) & valid]
        values = values[np.isfinite(values)]
        if values.size >= 80:
            out[p] = float(np.percentile(values, GROUND_PERCENTILE))
    out[out <= 0] = field if field > 0 else 1.0
    return out


def ground_by_tile(bright, valid, grid_h, grid_w, min_pixels=80):
    """Ground brightness on the tile grid (smoothed; tiles with too few pixels take their neighbours')."""
    rows, cols = bright.shape
    field = float(np.nanpercentile(bright[valid], GROUND_PERCENTILE)) if valid.any() else 1.0
    out = np.full((grid_h, grid_w), np.nan, np.float32)
    ys = np.linspace(0, rows, grid_h + 1).astype(int)
    xs = np.linspace(0, cols, grid_w + 1).astype(int)
    for gy in range(grid_h):
        for gx in range(grid_w):
            values = bright[ys[gy]: ys[gy + 1], xs[gx]: xs[gx + 1]][valid[ys[gy]: ys[gy + 1], xs[gx]: xs[gx + 1]]]
            values = values[np.isfinite(values)]
            if values.size >= min_pixels:
                out[gy, gx] = float(np.percentile(values, GROUND_PERCENTILE))
    out = _smooth_grid2d(out)
    out[~np.isfinite(out) | (out <= 0)] = field if field > 0 else 1.0
    return out


def darkness(bright, ground):
    """The RGB darkness layer: 1 - brightness / ground brightness (0 = as bright as the ground)."""
    with np.errstate(all="ignore"):
        return (1.0 - bright / np.maximum(ground, 1e-6)).astype(np.float32)


def local_offsets(layer, valid, split, low, high, grid_h, grid_w, min_pixels=80):
    """How far the soil-plant split of each part of the field sits from the whole-field split.

    Plots differ: where plants are pale or small, both soil and plants sit lower on the index
    than in a vigorous plot, and thresholds fitted to the whole field cut through the pale
    plants. For each tile this fits Otsu to the tile's own pixels and returns the difference
    from the whole-field Otsu split. The engine subtracts that difference from the layer, so
    all four thresholds move up or down together.

    Safeguards: a tile is only refitted when it holds both clear soil (values below `low`)
    and something else, each at least 5 % of its pixels; a tile of bare soil or closed canopy
    keeps the field's thresholds (offset 0), because a local split would cut that single
    class in two. The local split may only move inside the band low..high (the 'mixed' class
    of the whole-field multi-Otsu), so soil-level values can never become plant. Tiles with
    too few pixels take the value of their neighbours.
    """
    rows, cols = layer.shape
    out = np.full((grid_h, grid_w), np.nan, np.float32)
    ys = np.linspace(0, rows, grid_h + 1).astype(int)
    xs = np.linspace(0, cols, grid_w + 1).astype(int)
    for gy in range(grid_h):
        for gx in range(grid_w):
            block = layer[ys[gy]: ys[gy + 1], xs[gx]: xs[gx + 1]]
            values = block[valid[ys[gy]: ys[gy + 1], xs[gx]: xs[gx + 1]]]
            values = values[np.isfinite(values)]
            if values.size < min_pixels:
                continue
            clear_soil = float((values < low).mean())
            if clear_soil < 0.05 or clear_soil > 0.95:
                out[gy, gx] = 0.0
                continue
            local = otsu(values)
            out[gy, gx] = (min(max(local, low), high) - split) if np.isfinite(local) else 0.0
    return _smooth_grid2d(out)


def display_channels(bands):
    """What to show on the map for an image with these bands: (description, three band names).

    True colour when red, green and blue are all there. If one of them is missing but NIR,
    red and green exist, the standard false-colour picture (NIR shown as red, red as green,
    green as blue), in which plants are red and soil is grey-blue. Otherwise one band in
    grey, taking the band in which plants stand out most from soil: NIR, then red edge,
    then whatever there is.
    """
    bands = list(bands)
    if all(name in bands for name in ("red", "green", "blue")):
        return "true colour", ("red", "green", "blue")
    if all(name in bands for name in ("nir", "red", "green")):
        return "false colour (NIR, red, green)", ("nir", "red", "green")
    single = next((name for name in ("nir", "re", "red", "green", "blue") if name in bands), bands[0])
    label = {"nir": "NIR", "re": "red edge"}.get(single, single)
    return "{} band in grey".format(label), (single, single, single)


# ---- plot boundaries ------------------------------------------------------------------------
# Any polygon file GDAL reads: Shapefile (pick the .shp or any of its side files), a zipped
# Shapefile or GeoPackage, GeoPackage, GeoJSON, KML/KMZ, GML, FlatGeobuf, SpatiaLite, MapInfo.
PLOT_FILE_FILTER = (
    "Plot boundaries (*.shp *.zip *.gpkg *.geojson *.json *.kml *.kmz *.gml *.fgb *.sqlite *.tab "
    "*.dbf *.shx *.prj *.cpg);;All files (*)"
)
SHAPEFILE_SIDE_FILES = (".dbf", ".shx", ".prj", ".cpg", ".sbn", ".sbx", ".qix", ".qmd", ".shp.xml")
VECTOR_IN_ARCHIVE = (".shp", ".gpkg", ".geojson", ".json", ".kml", ".gml", ".fgb", ".sqlite", ".tab")
POLYGON_TYPES = {ogr.wkbPolygon, ogr.wkbMultiPolygon, ogr.wkbCurvePolygon, ogr.wkbMultiSurface}
STAT_NAMES = ("pixel_count", "mean", "median", "sd", "cv_pct", "min", "p10", "q25", "q75", "p90", "max")


def _is_polygon_type(geom_type):
    return ogr.GT_Flatten(geom_type) in POLYGON_TYPES


def _plot_datasource_path(path):
    """The path GDAL should open for a plot file the user picked, and a note when it was changed."""
    path = os.path.abspath(os.path.expanduser(path or ""))
    lower = path.lower()
    for side in SHAPEFILE_SIDE_FILES:
        if lower.endswith(side):
            shp = path[: -len(side)] + ".shp"
            if not os.path.isfile(shp):
                shp = path[: -len(side)] + ".SHP"
            if os.path.isfile(shp):
                return shp, "using {} (the Shapefile that {} belongs to)".format(
                    os.path.basename(shp), os.path.basename(path)
                )
            raise ValueError(
                "{} is part of a Shapefile, but {} is not beside it. A Shapefile needs its .shp, .shx and .dbf "
                "files in the same folder.".format(
                    os.path.basename(path), os.path.basename(path[: -len(side)] + ".shp")
                )
            )
    if lower.endswith(".zip"):
        root = "/vsizip/" + path
        listed = gdal.ReadDirRecursive(root) or []
        inside = [
            name
            for name in listed
            if name.lower().endswith(VECTOR_IN_ARCHIVE)
            and "__macosx" not in name.lower()
            and not os.path.basename(name).startswith("._")
        ]
        if not inside:
            raise ValueError(
                "No plot file found inside {} (looked for .shp, .gpkg, .geojson, .kml and similar).".format(
                    os.path.basename(path)
                )
            )
        inside.sort(
            key=lambda name: (
                (
                    VECTOR_IN_ARCHIVE.index(os.path.splitext(name.lower())[1])
                    if os.path.splitext(name.lower())[1] in VECTOR_IN_ARCHIVE
                    else 99
                ),
                name.count("/"),
                name,
            )
        )
        note = "using {} inside the zip file".format(inside[0])
        if len(inside) > 1:
            note += " ({} other vector files ignored)".format(len(inside) - 1)
        return root + "/" + inside[0], note
    return path, ""


def open_plot_file(path, layer_name=None):
    """Open a plot boundary file and pick its polygon layer.

    Returns (datasource, layer, info). info has: source (what GDAL opened), uri (for QGIS), layer,
    layers (all polygon layers), features (polygon features), fields, crs_wkt, crs_name, note.
    Raises ValueError with a plain message when the file cannot be used.
    """
    if not path:
        raise ValueError("Choose a plot boundary file.")
    if not (os.path.exists(path) or path.startswith("/vsi")):
        raise ValueError("Plot file not found: {}".format(path))
    source, note = _plot_datasource_path(path)
    datasource = ogr.Open(source)
    if datasource is None:
        raise ValueError("GDAL cannot read {} as a vector file.".format(os.path.basename(path)))
    polygon_layers = []
    for index in range(datasource.GetLayerCount()):
        layer = datasource.GetLayer(index)
        count = 0
        layer.ResetReading()
        for feature in layer:
            geometry = feature.GetGeometryRef()
            if geometry is not None and not geometry.IsEmpty() and _is_polygon_type(geometry.GetGeometryType()):
                count += 1
        layer.ResetReading()
        if count:
            polygon_layers.append((layer.GetName(), count))
    if not polygon_layers:
        kinds = sorted(
            {ogr.GeometryTypeToName(datasource.GetLayer(i).GetGeomType()) for i in range(datasource.GetLayerCount())}
        )
        raise ValueError(
            "{} has no polygons (found: {}). Plot statistics need plot polygons, not points or lines.".format(
                os.path.basename(path), ", ".join(kinds) or "no features"
            )
        )
    names = [name for name, _ in polygon_layers]
    chosen = layer_name if layer_name in names else names[0]
    layer = datasource.GetLayerByName(chosen)
    definition = layer.GetLayerDefn()
    fields = [definition.GetFieldDefn(i).GetName() for i in range(definition.GetFieldCount())]
    srs = layer.GetSpatialRef()
    crs_name = ""
    if srs is not None:
        code = srs.GetAuthorityCode(None)
        crs_name = "{}{}".format(srs.GetName() or "", " (EPSG:{})".format(code) if code else "")
    uri = source if datasource.GetLayerCount() == 1 else "{}|layername={}".format(source, chosen)
    info = {
        "source": source,
        "uri": uri,
        "layer": chosen,
        "layers": names,
        "features": dict(polygon_layers)[chosen],
        "fields": fields,
        "crs_wkt": srs.ExportToWkt() if srs is not None else "",
        "crs_name": crs_name,
        "note": note,
    }
    return datasource, layer, info


def guess_plot_id_field(fields):
    """The attribute most likely to hold plot IDs (plot_id, plot, id, name ...), or ''."""
    lower = {name.lower(): name for name in fields}
    for wanted in (
        "plot_id",
        "plotid",
        "plot",
        "plot_no",
        "plot_num",
        "plotnumber",
        "plot_name",
        "id",
        "name",
        "label",
        "fid_plot",
    ):
        if wanted in lower:
            return lower[wanted]
    for name in fields:
        if "plot" in name.lower():
            return name
    return ""


def _plot_transform(layer, raster_wkt):
    """Coordinate transformation from the plot layer to the image, or None when they already match."""
    srs = layer.GetSpatialRef()
    if srs is None or not raster_wkt:
        return None
    target = osr.SpatialReference()
    target.ImportFromWkt(raster_wkt)
    source = srs.Clone()
    if hasattr(source, "SetAxisMappingStrategy"):
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if source.IsSame(target):
        return None
    try:
        return osr.CoordinateTransformation(source, target)
    except (RuntimeError, TypeError, ValueError):
        # e.g. a Pix4D export whose CRS is an unnamed local ('engineering') system with UTM numbers: no
        # transformation exists, so the coordinates are taken as they are (they usually match)
        return None


def _plot_geometry(feature, transform):
    """A feature's polygon, flat (2-D), straight-edged and in image coordinates; None if it is not a polygon."""
    geometry = feature.GetGeometryRef()
    if geometry is None or geometry.IsEmpty() or not _is_polygon_type(geometry.GetGeometryType()):
        return None
    geometry = geometry.Clone()
    if geometry.HasCurveGeometry():
        geometry = geometry.GetLinearGeometry()
    geometry.FlattenTo2D()
    if transform is not None:
        geometry.Transform(transform)
    return geometry


def plots_over_image(path, image_path, layer_name=None):
    """How many plot polygons overlap the image: (overlapping, total, note)."""
    image = safe_gdal_open(image_path)
    datasource, layer, info = open_plot_file(path, layer_name)
    if image is None:
        return None, info["features"], "the image could not be read"
    gt = image.GetGeoTransform()
    w, h = image.RasterXSize, image.RasterYSize
    xs = [gt[0], gt[0] + w * gt[1] + h * gt[2]]
    ys = [gt[3], gt[3] + w * gt[4] + h * gt[5]]
    box = (min(xs), max(xs), min(ys), max(ys))
    raster_wkt = image.GetProjection()
    note = ""
    if layer.GetSpatialRef() is None:
        note = (
            "the plot file has no coordinate system (for a Shapefile: no .prj file), so it is assumed to match the"
            " image"
        )
    transform = _plot_transform(layer, raster_wkt)
    over = 0
    layer.ResetReading()
    for feature in layer:
        try:
            geometry = _plot_geometry(feature, transform)
        except Exception:
            geometry = None
        if geometry is None:
            continue
        e = geometry.GetEnvelope()
        if e[0] < box[1] and e[1] > box[0] and e[2] < box[3] and e[3] > box[2]:
            over += 1
    return over, info["features"], note


def _pixel_m(dataset):
    """4.15.0: pixel size in metres for zone borders and rows. Also for images whose coordinate system has no name but
    plain metre-sized numbers (Pix4D's engineering CRS); None for degrees or when unclear."""
    area = _pixel_area_m2(dataset)
    if area:
        return math.sqrt(area)
    gt = dataset.GetGeoTransform()
    wkt = dataset.GetProjection()
    if wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        if srs.IsGeographic():
            return None
    size = abs(gt[1])
    return size if 0.001 <= size <= 5.0 else None


def _pixel_area_m2(dataset):
    """Area of one pixel in square metres, or None when the image is not in a projected (metric) CRS."""
    wkt = dataset.GetProjection()
    if not wkt:
        return None
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt)
    if not srs.IsProjected():
        return None
    gt = dataset.GetGeoTransform()
    return abs(gt[1] * gt[5] - gt[2] * gt[4]) * srs.GetLinearUnits() ** 2


# Batch (4.2): many images in one go. Each image is run exactly as on its own (same vote, suggested
# threshold, What PPE found, warning, confident labels); the user then reviews them one by one with
# the normal slider and writes every mask at its own threshold.
BATCH_IMAGE_EXT = (".tif", ".tiff", ".vrt", ".img", ".jp2")
BATCH_SKIP_DIRS = ("logs", "ppe_batch", "ppe_work")


def list_batch_images(folder):
    """The images in a folder: every raster file directly in it (one stacked image each) and every
    sub-folder holding at least two recognised band files (a band folder). Sorted by name."""
    items = []
    if not folder or not os.path.isdir(folder):
        return items
    for name in sorted(os.listdir(folder), key=str.lower):
        path = os.path.join(folder, name)
        if name.startswith(".") or name.lower().startswith(BATCH_SKIP_DIRS):
            continue
        if os.path.isfile(path) and name.lower().endswith(BATCH_IMAGE_EXT):
            items.append({"name": os.path.splitext(name)[0], "source_mode": "stacked", "stacked_path": path})
        elif os.path.isdir(path):
            try:
                scan = scan_band_folder(path)
            except Exception:
                _LOG.debug("PPE: ignored error", exc_info=True)
                continue
            if sum(1 for f in scan["files"] if f.get("use")) >= 2:
                items.append({"name": name, "source_mode": "folder", "folder_path": path})
    seen = {}
    for item in items:  # two files with the same name stem get distinct output folders
        k = item["name"].lower()
        seen[k] = seen.get(k, 0) + 1
        if seen[k] > 1:
            item["name"] = "{}_{}".format(item["name"], seen[k])
    return items


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def canopy_at(curve_path, threshold):
    """Plant cover (percent) at a threshold, from the run's threshold curve."""
    try:
        with open(curve_path, newline="", encoding="utf-8-sig") as f:
            pts = sorted((float(r["plant_thresh"]), float(r["canopy_pct"])) for r in csv.DictReader(f))
    except (OSError, KeyError, ValueError):
        return None
    if not pts:
        return None
    t = [a for a, _b in pts]
    c = [b for _a, b in pts]
    return float(np.interp(float(threshold), t, c))


def load_batch_result(path):
    """A run result saved by a batch, as the panel gets it from a run of its own."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


DISPLAY_ZERO_BORDER = 0.02  # zeros in at least 2 percent of the image: an outside border, drawn see-through


class Cancelled(RuntimeError):
    pass


def _bigger_gdal_cache(fn):
    """4.3: while PPE runs, GDAL may keep up to 1 GB (never more than a quarter of the computer's
    memory) of decompressed image blocks, so each block of a compressed image is decoded once
    instead of once per pass. The previous setting is restored afterwards (QGIS shares it)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        old = None
        try:
            old = gdal.GetCacheMax()
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 4 << 30
            want = int(min(1 << 30, ram // 4))
            if want > old:
                gdal.SetCacheMax(want)
        except Exception:
            old = None
        try:
            return fn(*args, **kwargs)
        finally:
            if old is not None:
                try:
                    gdal.SetCacheMax(old)
                except Exception:
                    _LOG.debug("PPE: ignored error", exc_info=True)

    return wrapper


class NativePPEEngine:
    def __init__(self, progress=None, log=None, import_ready=None, cancelled=None):
        self.progress_cb = progress or (lambda p, m: None)
        self.log_cb = log or (lambda m: None)
        self.import_cb = import_ready or (lambda r: None)
        self.cancelled = cancelled or (lambda: False)
        self.sources = {}
        self.template = None
        self.hsi_proxy_info = []
        logical_cpus = max(1, os.cpu_count() or 1)
        self.thread_count = max(1, min(16, logical_cpus - 1 if logical_cpus > 2 else logical_cpus))

    def progress(self, percent, message):
        if self.cancelled():
            raise Cancelled("PPE processing was cancelled.")
        self.progress_cb(int(percent), message)
        self.log_cb(message)

    def _resolve(self, cfg, sample_n=500):
        """Find the bands, then read the fitting sample once."""
        self._map_bands(cfg)
        self._read_sample(sample_n)

    def _map_bands(self, cfg):
        """Work out which file and band holds blue, green, red, red edge and NIR. Reads no pixels
        except for hyperspectral cubes, where candidate bands are compared on a small sample."""
        self.thread_count = max(1, min(16, int(cfg.get("threads", self.thread_count) or self.thread_count)))
        self.log_cb("Automatic processing threads: {} logical workers.".format(self.thread_count))
        mode = cfg["source_mode"]
        detection = "user band assignments"
        if mode == "bands":
            paths = dict(cfg["bands"])
        elif mode == "folder" and cfg.get("folder_bands"):
            paths = {band: path for band, path in cfg["folder_bands"].items() if path}
            detection = "band files ticked in the folder"
            self.log_cb(
                "Band files ticked by the user: {}".format(
                    ", ".join("{}={}".format(b, os.path.basename(p)) for b, p in paths.items())
                )
            )
        elif mode == "folder":
            files = [
                os.path.join(cfg["folder_path"], p)
                for p in sorted(os.listdir(cfg["folder_path"]))
                if p.lower().endswith((".tif", ".tiff"))
            ]
            paths = {}
            ignored = []
            for path in files:
                name = infer_band(path)
                if name is None:
                    try:
                        ds = safe_gdal_open(path)
                    except Exception:
                        ds = None
                    if ds is not None and ds.RasterCount == 1:
                        explicit = named_band_map(ds)
                        name = next(iter(explicit), None)
                        if name is None:
                            wavelength = dataset_wavelengths(ds, cfg)[0]
                            name = self._slot_for_wavelength(wavelength) if wavelength is not None else None
                if name is None:
                    ignored.append(os.path.basename(path))
                    continue
                if name in paths:
                    raise ValueError(
                        "Folder contains more than one candidate for the {} band: {} and {}".format(
                            name, os.path.basename(paths[name]), os.path.basename(path)
                        )
                    )
                paths[name] = path
            detection = "TIFF filename and embedded metadata"
            if ignored:
                self.log_cb("Ignored unrelated/unrecognized TIFF files: {}".format(", ".join(ignored)))
        else:
            path = cfg["stacked_path"]
            ds = safe_gdal_open(path)
            if ds is None:
                raise ValueError("QGIS/GDAL could not open the stacked raster.")
            kind = cfg.get("ortho_type", "auto")
            is_hsi = kind == "hsi" or (kind == "auto" and ds.RasterCount > 15)
            explicit = named_band_map(ds)
            if is_hsi:
                wavelengths = dataset_wavelengths(ds, cfg)
                if sum(x is not None for x in wavelengths) != ds.RasterCount:
                    raise ValueError(
                        "Hyperspectral bands have incomplete wavelength metadata. Re-select the cube and provide"
                        " minimum, maximum, and interval values."
                    )
                mapping = self._wavelength_proxy_map(ds, wavelengths)
                paths = {name: (path, index) for name, index in mapping.items()}
                detection = "correlation-aware HSI spectral proxies"
            elif len(explicit) >= min(3, ds.RasterCount):
                paths = {name: (path, index) for name, index in explicit.items()}
                detection = "embedded color interpretation/band descriptions"
            elif kind == "rgb" or (kind == "auto" and ds.RasterCount == 3):
                key = cfg.get("rgb_order", "rgb")
                order = THREE_BAND_ORDERS.get(key, THREE_BAND_ORDERS["rgb"])
                paths = {name: (path, i + 1) for i, name in enumerate(order) if i < ds.RasterCount}
                detection = "unnamed 3-band file read as {} (band order chosen in the panel)".format(
                    ", ".join(BAND_LABELS[n] for n in order)
                )
            elif kind == "ms" and ds.RasterCount == 5:
                order = CANONICAL
                paths = {name: (path, i + 1) for i, name in enumerate(order)}
                detection = "standard blue/green/red/red-edge/NIR order"
            else:
                wavelengths = dataset_wavelengths(ds, cfg)
                if sum(x is not None for x in wavelengths) >= 3:
                    mapping = self._wavelength_proxy_map(ds, wavelengths)
                    paths = {name: (path, index) for name, index in mapping.items()}
                    detection = "embedded/configured wavelengths"
                elif ds.RasterCount == 5:
                    order = CANONICAL
                    paths = {name: (path, i + 1) for i, name in enumerate(order)}
                    detection = "standard blue/green/red/red-edge/NIR order"
                elif ds.RasterCount > 15:
                    raise ValueError(
                        "Hyperspectral bands have no usable wavelengths. Re-select the cube and supply minimum,"
                        " maximum, and interval."
                    )
                else:
                    raise ValueError(
                        "This unnamed {}-band stack has no color, name, or wavelength metadata, so its bands cannot be"
                        " identified safely. Use named individual/folder TIFFs or add band descriptions; automatic"
                        " guessing could produce a wrong mask.".format(ds.RasterCount)
                    )
        if len(paths) < 1:
            raise ValueError("No recognizable raster bands were found.")
        self.sources = {k: v if isinstance(v, tuple) else (v, 1) for k, v in paths.items() if k in CANONICAL}
        first = next(iter(self.sources.values()))
        self.template = safe_gdal_open(first[0])
        self.width = self.template.RasterXSize
        self.height = self.template.RasterYSize
        for name, (path, band) in self.sources.items():
            ds = safe_gdal_open(path)
            if ds is None or band > ds.RasterCount:
                raise ValueError("Could not open {} band: {}".format(name, path))
            if ds.RasterXSize != self.width or ds.RasterYSize != self.height:
                raise ValueError("Band rasters must have matching rows and columns. Align them in QGIS first.")
            if (
                not np.allclose(ds.GetGeoTransform(), self.template.GetGeoTransform(), rtol=0, atol=1e-9)
                or not same_crs(ds.GetProjection(), self.template.GetProjection())
            ):
                raise ValueError(
                    "Band rasters must share the same CRS, extent, and pixel grid. Align them in QGIS first."
                )
        self.datasets = {k: safe_gdal_open(v[0]) for k, v in self.sources.items()}
        self.detection_method = detection
        self.log_cb("Band detection: {}.".format(detection))
        self.log_cb(
            "Resolved mapping: {}".format(
                ", ".join(
                    "{}=band {} ({})".format(name, band, os.path.basename(path))
                    for name, (path, band) in self.sources.items()
                )
            )
        )

    def _read_sample(self, sample_n):
        self.scale = 1.0
        # Every thinned read decompresses the whole file, so the fitting sample is read here
        # once and reused for scale detection, the display stretch and threshold fitting.
        values = self._sample_bands(sample_n)
        finite = [x[np.isfinite(x)] for x in values.values() if np.any(np.isfinite(x))]
        if not finite:
            raise ValueError("The selected imagery contains no readable numeric pixels.")
        mx = float(np.nanpercentile(np.concatenate(finite), 99))
        if mx > 10000:
            self.scale = 65535.0 if mx > 20000 else max(10000.0, float(mx / 0.95))
            self.log_cb(
                "High/uncalibrated DN imagery detected (99th percentile {:.1f}); scaled by {:.1f}.".format(
                    mx, self.scale
                )
            )
        elif mx > 255:
            self.scale = 10000.0
        elif mx > 2:
            self.scale = 255.0
        else:
            self.scale = 1.0
        self._sample_cache = {k: v / self.scale for k, v in values.items()}

    def preview(self, cfg):
        """First step of the workflow: identify the bands and say how to show the image, so the
        user sees it on the map as soon as it is chosen. Nothing is written except, for separate
        band files, small VRT files that QGIS needs to draw them together.

        Returns the same keys the run reports for its display, plus `display_stretch`: the
        low and high value for each of the three display channels, in the units of the file
        (see display_stretch: one shared stretch for true colour; the same rule the run uses later).
        """
        self._map_bands(cfg)
        bands = list(self.sources)
        mode, channels = display_channels(bands)
        # The stretch comes from a grid of small full-resolution windows. A thinned read of
        # the whole image would have to decompress every tile of a compressed file and can take
        # many seconds; these windows touch only a few tiles, so the image appears at once.
        # A 10 x 10 grid of 32-pixel windows: spread widely enough to catch bare ground at the field
        # edges (6 x 6 larger windows missed it on Kritis and drew the image too bright and green).
        size = int(max(8, min(32, self.width // 10, self.height // 10)))
        cache = {}
        xs = np.linspace(0, self.width - size, 10).astype(int)
        ys = np.linspace(0, self.height - size, 10).astype(int)
        for name in channels:
            if name not in cache:
                path, band = self.sources[name]
                rb = self.datasets[name].GetRasterBand(band)
                nodata = rb.GetNoDataValue()
                parts = []
                for y0 in ys:
                    for x0 in xs:
                        block = rb.ReadAsArray(int(x0), int(y0), size, size)
                        if block is None:
                            continue
                        block = block.astype(np.float32)
                        if nodata is not None and np.isfinite(nodata):
                            block[block == nodata] = np.nan
                        parts.append(block[np.isfinite(block) & (block > 0)])
                cache[name] = np.concatenate(parts) if parts else np.array([], np.float32)
        # the same stretch rule as the display image the run writes (one stretch for true colour)
        stretch = (
            display_stretch(channels, cache) if all(cache[n].size >= 50 for n in cache) else None
        )  # else QGIS works out its own
        preview_dir = os.path.join(cfg.get("work_dir") or os.path.dirname(self.sources[channels[0]][0]), "ppe_preview")
        os.makedirs(preview_dir, exist_ok=True)
        available = [name for name, meta in VI_META.items() if all(x in bands for x in meta[0])]
        self.log_cb("Shown on the map as {}.".format(mode))
        return {
            "action": "preview",
            "rgb_path": "",
            "display_mode": mode,
            "display_stretch": stretch,
            "rgb_sources": [self.sources[name][0] for name in channels],
            "rgb_source_bands": [self.sources[name][1] for name in channels],
            "rgb_bands": list(dict.fromkeys(channels)),
            "true_rgb": mode == "true colour",
            "source_bands": bands,
            "available_vis": available,
            "band_detection": self.detection_method,
            "hsi_proxies": self.hsi_proxy_info,
            "run_dir": preview_dir,
            "width": self.width,
            "height": self.height,
            "preview_key": cfg.get("preview_key", ""),
        }

    @staticmethod
    def _slot_for_wavelength(wavelength):
        matches = [
            (name, abs(wavelength - (lo + hi) / 2)) for name, (lo, hi) in HSI_WINDOWS.items() if lo <= wavelength <= hi
        ]
        return min(matches, key=lambda item: item[1])[0] if matches else None

    def _wavelength_proxy_map(self, ds, wavelengths):
        """Choose high-spread, mutually decorrelated bands in PPE's five MS windows."""
        mapping, selected_samples, info = {}, [], []
        ratio = ds.RasterXSize / max(1, ds.RasterYSize)
        bx = max(1, min(ds.RasterXSize, int(math.sqrt(8000 * ratio))))
        by = max(1, min(ds.RasterYSize, int(8000 / bx)))
        candidates_by_window = {}
        for name, (lo, hi) in HSI_WINDOWS.items():
            candidates = [
                i for i, wavelength in enumerate(wavelengths, 1) if wavelength is not None and lo <= wavelength <= hi
            ]
            if not candidates:
                if name in ("blue", "re"):
                    self.log_cb(
                        "HSI sensor range does not cover the {} window ({:.0f}–{:.0f} nm); continuing with available"
                        " spectral windows.".format(name, lo, hi)
                    )
                    continue
                raise ValueError(
                    "The HSI wavelength range does not contain a {} proxy band ({:.0f}–{:.0f} nm).".format(name, lo, hi)
                )
            scored = []
            for index in candidates:
                values = ds.GetRasterBand(index).ReadAsArray(buf_xsize=bx, buf_ysize=by).astype(float)
                nodata = ds.GetRasterBand(index).GetNoDataValue()
                if nodata is not None:
                    values[values == nodata] = np.nan
                spread = np.nanpercentile(values, 75) - np.nanpercentile(values, 25)
                scored.append(
                    {
                        "spread": float(spread),
                        "center": abs(wavelengths[index - 1] - (lo + hi) / 2),
                        "index": index,
                        "values": values.ravel(),
                    }
                )
            candidates_by_window[name] = sorted(scored, key=lambda x: (-x["spread"], x["center"]))
        for name in CANONICAL:
            if name not in candidates_by_window:
                continue
            ranked = candidates_by_window[name]
            for candidate in ranked:
                correlations = []
                for previous in selected_samples:
                    valid = np.isfinite(candidate["values"]) & np.isfinite(previous)
                    if (
                        valid.sum() < 20
                        or np.nanstd(candidate["values"][valid]) == 0
                        or np.nanstd(previous[valid]) == 0
                    ):
                        correlations.append(1.0)
                    else:
                        correlations.append(abs(float(np.corrcoef(candidate["values"][valid], previous[valid])[0, 1])))
                candidate["max_correlation"] = max(correlations) if correlations else 0.0
            acceptable = [candidate for candidate in ranked if candidate["max_correlation"] <= 0.85]
            chosen = (
                acceptable[0]
                if acceptable
                else min(ranked, key=lambda x: (x["max_correlation"], -x["spread"], x["center"]))
            )
            mapping[name] = chosen["index"]
            selected_samples.append(chosen["values"])
            entry = {
                "name": name,
                "band": chosen["index"],
                "wavelength": float(wavelengths[chosen["index"] - 1]),
                "iqr": chosen["spread"],
                "max_correlation": chosen["max_correlation"],
                "decorrelated": bool(acceptable),
            }
            info.append(entry)
            self.log_cb(
                "HSI proxy {}: band {} at {:.2f} nm · IQR {:.4g} · max |r| {:.3f}{}.".format(
                    name,
                    entry["band"],
                    entry["wavelength"],
                    entry["iqr"],
                    entry["max_correlation"],
                    "" if acceptable else " (least-correlated fallback)",
                )
            )
        self.hsi_proxy_info = info
        return mapping

    def _read_band(self, name, x=0, y=0, w=None, h=None, bx=None, by=None):
        w, h = w or self.width, h or self.height
        # A GDAL dataset must not be read from two threads at once: worker threads open their own.
        local = getattr(self, "_thread_local", None)
        if local is not None and threading.current_thread() is not threading.main_thread():
            if not hasattr(local, "datasets"):
                local.datasets = {}
            if name not in local.datasets:
                local.datasets[name] = safe_gdal_open(self.sources[name][0])
            ds = local.datasets[name]
        else:
            ds = self.datasets[name]
        band = ds.GetRasterBand(self.sources[name][1])
        if bx and by and (x, y, w, h) == (0, 0, self.width, self.height) and _strip_thinning(ds):
            a = _thinned_read(self.sources[name][0], [self.sources[name][1]], bx, by, self.thread_count)[0].astype(
                np.float32, copy=False
            )
        else:
            a = band.ReadAsArray(x, y, w, h, buf_xsize=bx, buf_ysize=by).astype(np.float32, copy=False)
        nd = band.GetNoDataValue()
        if nd is not None:
            a[a == nd] = np.nan
        a /= self.scale  # in place: one copy of the block, not two (same values)
        return a

    def _read_bands(self, names, x=0, y=0, w=None, h=None, bx=None, by=None):
        """Several bands at once (4.3). Bands stored in one file are read in a single call, so a
        pixel-interleaved, compressed image is decompressed once instead of once per band (it was the
        slowest step of a run). Same values as _read_band for each band."""
        w, h = w or self.width, h or self.height
        out = {}
        groups = {}
        for name in names:
            groups.setdefault(self.sources[name][0], []).append(name)
        local = getattr(self, "_thread_local", None)
        in_worker = local is not None and threading.current_thread() is not threading.main_thread()
        for path, group in groups.items():
            if len(group) == 1:
                out[group[0]] = self._read_band(group[0], x, y, w, h, bx, by)
                continue
            if in_worker:
                if not hasattr(local, "paths"):
                    local.paths = {}
                if path not in local.paths:
                    local.paths[path] = safe_gdal_open(path)
                ds = local.paths[path]
            else:
                ds = self.datasets[group[0]]
            idx = [self.sources[n][1] for n in group]
            if bx and by and (x, y, w, h) == (0, 0, self.width, self.height) and _strip_thinning(ds):
                a = _thinned_read(path, idx, bx, by, self.thread_count).astype(np.float32, copy=False)
            else:
                a = ds.ReadAsArray(x, y, w, h, buf_xsize=bx, buf_ysize=by, band_list=idx).astype(np.float32, copy=False)
            if a.ndim == 2:
                a = a[None]
            for k, n in enumerate(group):
                v = a[k]
                nd = ds.GetRasterBand(idx[k]).GetNoDataValue()
                if nd is not None:
                    v[v == nd] = np.nan
                v /= self.scale
                out[n] = v
        return out

    def _sample_bands(self, n):
        """The fitting sample. 4.15.0: kept in memory for the last image read (same files, same size, same time
        stamp), so a rerun of the same image (Make zones, a changed option) does not read and unpack it again."""
        try:
            key = (
                tuple(
                    sorted(
                        (name, os.path.abspath(p), b, os.path.getmtime(p), os.path.getsize(p))
                        for name, (p, b) in self.sources.items()
                    )
                ),
                self.width,
                self.height,
                int(n),
            )
        except (OSError, TypeError, ValueError):
            key = None
        cached = _SAMPLE_CACHE.get("key")
        if key is not None and cached == key:
            return {k: v.copy() for k, v in _SAMPLE_CACHE["values"].items()}
        values = self._read_sample_bands(n)
        if key is not None:
            _SAMPLE_CACHE.clear()
            _SAMPLE_CACHE.update(key=key, values={k: v.copy() for k, v in values.items()})
        return values

    def _read_sample_bands(self, n):
        ratio = self.width / max(1, self.height)
        bx = min(self.width, max(1, int(math.sqrt(n * ratio))))
        by = min(self.height, max(1, int(n / bx)))
        if len({p for p, _b in self.sources.values()}) < len(self.sources):
            return self._read_bands(list(self.sources), bx=bx, by=by)  # one file holds several bands: read once
        if len(self.sources) < 2 or self.thread_count < 2:
            return {name: self._read_band(name, bx=bx, by=by) for name in self.sources}
        # Each band is decompressed in its own thread (with its own GDAL dataset).
        from concurrent.futures import ThreadPoolExecutor

        self._thread_local = threading.local()
        try:
            with ThreadPoolExecutor(max_workers=min(self.thread_count, len(self.sources))) as pool:
                futures = {name: pool.submit(self._read_band, name, 0, 0, None, None, bx, by) for name in self.sources}
                return {name: f.result() for name, f in futures.items()}
        finally:
            self._thread_local = None

    def _valid(self, bands):
        valid = np.logical_and.reduce([np.isfinite(v) for v in bands.values()])
        ref = bands.get("nir", bands.get("red", next(iter(bands.values()))))
        valid &= (ref >= 0.0001) & (ref <= 1.5)
        alt = bands.get("red") if "nir" in bands else bands.get("green")
        if alt is not None:
            valid &= ~((ref > 0.85) & (np.abs(ref - alt) < 0.03))
        return valid

    def _create_output(self, path, dtype, nodata):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        opts = FAST_TIFF
        out = gdal.GetDriverByName("GTiff").Create(path, self.width, self.height, 1, dtype, options=opts)
        out.SetGeoTransform(self.template.GetGeoTransform())
        out.SetProjection(self.template.GetProjection())
        out.GetRasterBand(1).SetNoDataValue(nodata)
        return out

    @staticmethod
    def _display_stretches(channel_names, sampled):
        """Display stretch of each channel from the fitting sample (see display_stretch)."""
        return display_stretch(channel_names, sampled)

    BLOCK_MEMORY_MAX = 1.0e9  # bytes of row blocks in memory at once, at most (QGIS keeps the rest)

    def _block_budget(self):
        return min(0.25 * physical_memory_bytes(), float(os.environ.get("PPE_BLOCK_MEMORY", self.BLOCK_MEMORY_MAX)))

    def _block_rows(self):
        """Rows per block: 512, or fewer for a wide image or many threads, so that every worker
        thread (plus one waiting block) fits in the memory budget. Same results for any block size."""
        per_row = float(self.width) * 4.0 * (len(self.sources) + 12)
        rows = int(self._block_budget() // max(per_row * (min(self.thread_count, 8) + 1), 1.0))
        return int(max(64, min(512, rows)))

    def _block_workers(self, block_rows, n_blocks):
        """How many row blocks to process at once: no more than the CPU threads PPE may use, and
        few enough that the blocks in memory stay within a quarter of the computer's RAM, so a
        small laptop runs safely (just with fewer workers) and QGIS keeps room to draw."""
        per_block = (
            float(block_rows) * self.width * 4.0 * (len(self.sources) + 12)
        )  # bands + votes, indices, guards (measured ~10)
        budget = self._block_budget()
        by_memory = int(budget // max(per_block, 1.0)) - 1  # one more block waits in the queue
        return max(1, min(self.thread_count, n_blocks, by_memory, 8))

    def _display_key(self, channel_names, stretches, zero_is_outside):
        """What the display image is made from: the files (with size and time stamp), channels and stretch."""
        try:
            files = sorted(
                (name, os.path.abspath(p), b, os.path.getmtime(p), os.path.getsize(p))
                for name, (p, b) in self.sources.items()
            )
        except (OSError, TypeError, ValueError):
            return None
        return json.loads(
            json.dumps(
                {
                    "files": files,
                    "channels": list(channel_names),
                    "stretches": [[round(float(lo), 9), round(float(hi), 9)] for lo, hi in stretches],
                    "zero_is_outside": bool(zero_is_outside),
                    "size": [self.width, self.height],
                    "scale": float(getattr(self, "scale", 1.0)),
                }
            )
        )

    def _reuse_display(self, path, reuse_from, key):
        """4.15.0: a rerun of the same image (Make zones, another option) takes the display image of the run before
        (a hard link, or a copy) instead of writing it again: it depends on the image only."""
        if not reuse_from or key is None:
            return False
        old = os.path.join(reuse_from, os.path.basename(path))
        try:
            with open(old + ".json", encoding="utf-8") as f:
                if json.load(f) != key:
                    return False
            if not os.path.isfile(old) or os.path.abspath(old) == os.path.abspath(path):
                return False
            for suffix in ("", ".ovr"):
                if os.path.isfile(old + suffix):
                    try:
                        os.link(old + suffix, path + suffix)
                    except OSError:
                        shutil.copyfile(old + suffix, path + suffix)
            with open(path + ".json", "w", encoding="utf-8") as f:
                json.dump(key, f)
            return True
        except (OSError, ValueError):
            for suffix in ("", ".ovr", ".json"):
                try:
                    os.remove(path + suffix)
                except OSError:
                    pass
            return False

    def _display_writer(self, path, channel_names, sampled, reuse_from=None):
        """The display image of _write_rgb_display, written block by block during the vote pass,
        so the bands are read once for both instead of twice."""
        stretches = self._display_stretches(channel_names, sampled)
        # 0 is the display's "outside the image". A value of 0 inside a camera photo is real deep shadow:
        # unless zeros cover a border-sized share of the image, they are drawn black (1), not see-through.
        zero_is_outside = True
        try:
            ov = [np.asarray(sampled[n]) for n in channel_names]  # the fitting sample: no extra read of the image
            zero_is_outside = (
                float(np.logical_and.reduce([np.isfinite(o) & (o <= 0) for o in ov]).mean()) >= DISPLAY_ZERO_BORDER
            )
        except Exception:
            _LOG.debug("PPE: ignored error", exc_info=True)
        key = self._display_key(channel_names, stretches, zero_is_outside)
        if self._reuse_display(path, reuse_from, key):
            self.log_cb("Display image: taken from the run before (same image), not written again.")

            class Reused:
                reused = True

                def convert(self, raw):
                    return None

                def write(self, planes, y):
                    pass

                def close(self):
                    pass

            return Reused()
        opts = FAST_TIFF
        out = gdal.GetDriverByName("GTiff").Create(path, self.width, self.height, 3, gdal.GDT_Byte, options=opts)
        out.SetGeoTransform(self.template.GetGeoTransform())
        out.SetProjection(self.template.GetProjection())
        for index in range(1, 4):
            band = out.GetRasterBand(index)
            band.SetNoDataValue(0)
            band.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[index - 1])

        class Writer:
            reused = False

            def convert(self, raw):
                planes = []
                for name, (lo, hi) in zip(channel_names, stretches):
                    values = raw[name]
                    valid = np.isfinite(values) & ((values > 0) | (not zero_is_outside))
                    scaled = (values - lo) * 254.0 / max(hi - lo, 1e-6) + 1.0
                    planes.append(np.where(valid, np.clip(scaled, 1, 255), 0).astype(np.uint8))
                return planes

            def write(self, planes, y):
                for index, plane in enumerate(planes, 1):
                    out.GetRasterBand(index).WriteArray(plane, 0, y)

            def close(self):
                nonlocal out
                out.FlushCache()
                out = None
                if key is not None:
                    try:
                        with open(path + ".json", "w", encoding="utf-8") as f:
                            json.dump(key, f)
                    except OSError:
                        _LOG.debug("PPE: ignored error", exc_info=True)

        return Writer()

    def _write_rgb_display(self, path, channel_names, sampled):
        """Write a reliable, full-resolution, display-ready RGB GeoTIFF."""
        opts = FAST_TIFF
        out = gdal.GetDriverByName("GTiff").Create(path, self.width, self.height, 3, gdal.GDT_Byte, options=opts)
        out.SetGeoTransform(self.template.GetGeoTransform())
        out.SetProjection(self.template.GetProjection())
        stretches = []
        for name in channel_names:
            values = sampled[name]
            values = values[np.isfinite(values) & (values > 0)]
            lo, hi = np.percentile(values, (0.2, 99.0)) if values.size else (0, 1)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = 0, 1
            stretches.append((float(lo), float(hi)))
        for y in range(0, self.height, 512):
            h = min(512, self.height - y)
            cache = self._read_bands(sorted(set(channel_names)), y=y, h=h)
            for index, (name, stretch) in enumerate(zip(channel_names, stretches), 1):
                lo, hi = stretch
                values = cache[name]
                # Scale valid pixels to [1, 255] to prevent dark green leaves from being crushed to 0 (pitch black)
                # and cleanly reserve byte 0 for NoData / transparent collar.
                valid = np.isfinite(values) & (values > 0)
                scaled = (values - lo) * 254.0 / max(hi - lo, 1e-6) + 1.0
                byte = np.where(valid, np.clip(scaled, 1, 255), 0).astype(np.uint8)
                band = out.GetRasterBand(index)
                band.WriteArray(byte, 0, y)
                band.SetNoDataValue(0)
                band.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[index - 1])
        out.FlushCache()
        out = None
        return path

    def find_weeds(self, cfg):
        """4.11.2: the weeds of What PPE found for a finished run, as a job of its own (see run with
        weeds="background"). The run's findings are copied and the weed codes written into the copy, so a mask
        being finalized meanwhile keeps reading an unchanged file. cfg: run_dir, vote_path, findings_path,
        threshold, row_spacing_cm (optional). Returns weeds, findings_path, findings_hist, run_dir."""
        from .plant_count import mark_weeds

        started = time.time()
        run_dir = cfg["run_dir"]
        for path, how in ((cfg.get("vote_path"), "AVERAGE"), (cfg.get("rgb_path"), "AVERAGE")):
            if path and os.path.isfile(path):  # separate .ovr files: the images stay open in QGIS meanwhile
                build_overviews(path, how, external=True)
        if not cfg.get("weeds", True):
            self.progress(100, "Done")
            return {"weeds": None, "run_dir": run_dir, "overviews": True}
        new_path = os.path.join(run_dir, "ppe_findings_with_weeds.tif")
        k = 1
        while os.path.exists(new_path):
            k += 1
            new_path = os.path.join(run_dir, "ppe_findings_with_weeds_{}.tif".format(k))
        gdal.GetDriverByName("GTiff").CreateCopy(
            new_path,
            safe_gdal_open(cfg["findings_path"]),
            options=FAST_TIFF,
        )
        self.progress(10, "Looking for weeds between and inside the crop rows")
        weeds = mark_weeds(
            cfg["vote_path"],
            new_path,
            float(cfg["threshold"]),
            run_dir,
            progress=lambda p, m="": self.progress(10 + int(0.8 * p), m),
            keep_dir=os.path.join(run_dir, "ppe_weeds"),
            cfg={"row_spacing_cm": cfg["row_spacing_cm"]} if cfg.get("row_spacing_cm") else None,
        )
        self.progress(92, "Updating What PPE found")
        hist = findings_histograms(new_path, cfg["vote_path"])
        summary = os.path.join(run_dir, "run_summary.json")
        try:
            with open(summary, encoding="utf-8") as handle:
                record = json.load(handle)
            record.update(weeds=weeds, findings_path=new_path, pale_plant_path=new_path, findings_hist=hist)
            with open(summary, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, default=str)
        except (OSError, ValueError):
            pass
        self.log_cb(
            "Weeds ({:.1f} s): {}.".format(time.time() - started, weeds.get("note", "none found"))
            + (" Review them on the What PPE found card." if weeds.get("between") or weeds.get("in_row") else "")
        )
        self.progress(100, "Weeds found")
        return {"weeds": weeds, "findings_path": new_path, "findings_hist": hist, "run_dir": run_dir}

    @_bigger_gdal_cache
    def run(self, cfg):
        started = time.time()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(cfg["work_dir"], "ppe_" + stamp)
        os.makedirs(run_dir, exist_ok=True)
        self.progress(3, "Validating and opening imagery")
        self._resolve(cfg, sample_n=max(4000, int(cfg.get("sample_size", 100000)) * 3))
        bands = list(self.sources)
        available = [name for name, meta in VI_META.items() if all(x in bands for x in meta[0])]
        self.log_cb("Detected bands: {}".format(", ".join(bands)))
        self.log_cb("Available vegetation indices ({}): {}".format(len(available), ", ".join(available)))
        display_mode, channels = display_channels(bands)
        rgb = display_mode == "true colour"
        rgb_sources = [self.sources[x][0] for x in channels]
        rgb_source_bands = [self.sources[x][1] for x in channels]
        self.progress(7, "Preparing the display image ({})".format(display_mode))
        display_sample = self._sample_cache
        display_path = rgb_path = os.path.join(run_dir, "ppe_rgb_display.tif")
        imported = {
            "rgb_path": rgb_path,
            "rgb_sources": rgb_sources,
            "rgb_source_bands": rgb_source_bands,
            "rgb_bands": list(dict.fromkeys(channels)),
            "true_rgb": rgb,
            "display_mode": display_mode,
            "source_bands": bands,
            "available_vis": available,
            "band_detection": self.detection_method,
            "hsi_proxies": self.hsi_proxy_info,
            "run_dir": run_dir,
        }
        # The display file is written during the vote pass; until then QGIS draws the source bands
        # with the same stretch (in the units of the files).
        early_stretch = [
            (lo * self.scale, hi * self.scale) for lo, hi in self._display_stretches(channels, display_sample)
        ]
        self.import_cb(dict(imported, rgb_path="", display_stretch=early_stretch))
        self.progress(12, "Sampling the full field and calculating possible vegetation indices")
        sample_2d = self._sample_cache
        valid_2d = self._valid(sample_2d)
        # 4.14.0: plot boundaries from a file (Run tab). PPE then fits inside the plots only, plot by plot,
        # exactly as for an image cut into plots; pixels outside the plots keep the field's thresholds.
        file_labels, file_count, file_outlines = None, 0, []
        if cfg.get("plot_path"):
            gt0 = self.template.GetGeoTransform()
            s_rows0, s_cols0 = valid_2d.shape
            file_labels, file_count, file_outlines = plot_labels_from_file(
                cfg["plot_path"],
                cfg.get("plot_layer"),
                self.template.GetProjection(),
                gt0,
                self.width,
                self.height,
                s_rows0,
                s_cols0,
            )
            if file_labels is not None and (valid_2d & (file_labels > 0)).sum() >= 500:
                valid_2d = valid_2d & (file_labels > 0)
                self.log_cb("Plot boundaries: {} plots from {}.".format(file_count, os.path.basename(cfg["plot_path"])))
            else:
                self.log_cb("Plot boundaries: the plot file does not overlap the image, so it is not used.")
                file_labels, file_count = None, 0
        guard = self._fit_bright_guard(sample_2d, valid_2d) if cfg.get("bright_guard", False) else None
        if cfg.get("bright_guard", False) and guard is None:
            self.log_cb("Bright-soil safeguard skipped: RGB and a supported vegetation index are required.")
        shadow_guard = self._fit_shadow_guard(sample_2d, valid_2d) if cfg.get("shadow_guard", True) else None
        sample = {k: v[valid_2d] for k, v in sample_2d.items()}
        algae_guard = None
        if cfg.get("biofilm_guard", True):
            algae_guard = self._fit_algae_guard(sample)
        area_m2 = _pixel_area_m2(self.template)
        clean = {}
        for name in available:
            if name in NON_VOTING:
                continue
            x = np.asarray(compute_vi(name, sample), dtype=np.float32)
            x[~np.isfinite(x)] = np.nan
            clean[name] = x
        if not clean:
            raise ValueError("The available band combination cannot produce a usable PPE candidate layer.")

        # 4.13.0: images cut into plots get one fit per plot; RGB images also vote with how much darker a
        # pixel is than the ground nearby (thin or grey plants on bright soil are darker, not greener).
        tile = max(64, int(cfg.get("tile_pixels", 512)))
        grid_w = max(2, min(48, int(round(self.width / float(tile)))))
        grid_h = max(2, min(48, int(round(self.height / float(tile)))))
        plot_mode = str(cfg.get("fit_by_plot", "auto")).lower().strip()
        plot_labels, plot_count = None, 0
        rgb_only = "nir" not in bands and all(b in sample_2d for b in ("red", "green", "blue"))
        # auto: camera (RGB) images only. With NIR the plot-by-plot fit changed little (hand labels: IH
        # +0.9, Tifton -0.3 points), so multispectral images keep the tile grid; "on" forces it.
        forced_plots = plot_mode in ("on", "true", "yes", "1")
        if forced_plots or (plot_mode == "auto" and rgb_only):
            plot_labels, plot_count = detect_plots(valid_2d, force=forced_plots)
        area_kind = "plots" if plot_labels is not None else ""
        bare_zone = 0
        # 4.14.0: zonal thresholds, only when the user asks for them on the Review tab (cfg "zones" = how many).
        # Left on for every image they hurt (PhenoBench IoU 84.5 -> 65.4), so they are the user's choice.
        try:
            zone_n = int(cfg.get("zones") or 0)
        except (TypeError, ValueError):
            zone_n = 0
        zone_n = max(0, min(12, zone_n))
        if file_labels is not None:  # 4.14.0: the user's plot boundaries win
            plot_labels, plot_count, area_kind = file_labels, file_count, "plot file"
        elif plot_labels is None and zone_n >= 2 and all(b in sample_2d for b in ("red", "green", "blue")):
            # 4.14.0: a whole field: PPE finds the areas that look different itself (zones)
            gt0 = self.template.GetGeoTransform()
            pix_m = abs(gt0[1]) * self.width / float(max(1, valid_2d.shape[1]))
            with np.errstate(all="ignore"):
                gli_2d = np.asarray(compute_vi("gli", sample_2d), dtype=np.float32)
            # Experimental, off unless cfg find_plots = on (4.14.2: Anish preferred the area zones): look for
            # plots first (straight alleys of bare soil between them) and fit them one by one
            zl = None
            if str(cfg.get("find_plots", "off")).lower() in ("on", "true", "yes", "1"):
                gl, gk = detect_plot_grid(gli_2d, rgb_brightness(sample_2d), valid_2d, pix_m)
                if gl is not None:
                    plot_labels, plot_count, area_kind = gl, gk, "plot grid"
            if plot_labels is None:
                # 4.15.1: the number the user picks is the number on the map, bare ground included (it counts as
                # one of them), so 3 zones = 2 crop zones + bare ground when the field has bare ground
                bright_2d = rgb_brightness(sample_2d)
                zl, zk, has_bare = detect_zones(gli_2d, bright_2d, valid_2d, pix_m, max_zones=zone_n)
                if zl is not None and has_bare:
                    zl2, zk2, bare2 = detect_zones(gli_2d, bright_2d, valid_2d, pix_m, max_zones=zone_n - 1)
                    if zl2 is not None and bare2:
                        zl, zk = zl2, zk2
            if zl is not None:
                plot_labels, plot_count, area_kind = zl, zk + (1 if has_bare else 0), "zones"
                bare_zone = zk + 1 if has_bare else 0
        dark_mode = str(cfg.get("rgb_darkness", "auto")).lower().strip()
        # auto: only in images cut into plots, and only in the plots where greenness finds no plants
        # (pale plots of thin or grey plants); "on": everywhere (for tests).
        use_ldark = rgb_only and (
            dark_mode in ("on", "true", "yes", "1") or (dark_mode == "auto" and plot_labels is not None)
        )
        pale_lut = None
        ground_lut = ground_columns = None
        if use_ldark:
            # Darkness only means plant where the ground is brighter than the plants (pale soil, thin grey
            # plants). On dark soil it would mark soil: then it is not used (on the PhenoBench RGB test
            # images, with dark soil, it lowered IoU from 84.5 to 47.0).
            ref = next((n for n in ("gli", "ngrdi", "vari") if n in clean), None)
            bright_s = rgb_brightness(sample)
            soil_brighter = False
            if ref is not None:
                xr = clean[ref]
                split_r = otsu(xr[np.isfinite(xr)])
                if np.isfinite(split_r):
                    soil_b = np.nanmedian(bright_s[xr < split_r]) if (xr < split_r).any() else np.nan
                    plant_b = np.nanmedian(bright_s[xr >= split_r]) if (xr >= split_r).any() else np.nan
                    soil_brighter = bool(np.isfinite(soil_b) and np.isfinite(plant_b) and soil_b >= 1.1 * plant_b)
            if not soil_brighter:
                use_ldark = False
                self.log_cb("Darker-than-ground layer not used: the ground is not clearly brighter than the plants.")
            elif plot_labels is not None and dark_mode == "auto":
                # the plots where greenness finds (almost) no plant: under 5 % of their pixels above the split
                xr2 = np.full(valid_2d.shape, np.nan, np.float32)
                xr2[valid_2d] = xr
                green_2d = valid_2d & np.isfinite(xr2) & (xr2 >= split_r)
                pale_lut = np.zeros(plot_count + 1, bool)
                for p in range(1, plot_count + 1):
                    here = valid_2d & (plot_labels == p)
                    if here.sum() >= 80:
                        pale_lut[p] = float(green_2d[here].mean()) < 0.05 and p != bare_zone
                if not pale_lut.any():
                    use_ldark = False
                    pale_lut = None
                    self.log_cb("Darker-than-ground layer not used: greenness finds plants in every plot.")
                else:
                    self.log_cb(
                        "Darker-than-ground layer used in the {} of {} {} where greenness finds no plants (pale"
                        " or thin plants on bright ground); the others keep the greenness votes.".format(
                            int(pale_lut.sum()), plot_count, "zones" if area_kind == "zones" else "plots"
                        )
                    )
        if use_ldark:
            bright_2d = rgb_brightness(sample_2d)
            if plot_labels is not None:
                ground_lut = ground_by_plot(bright_2d, valid_2d, plot_labels, plot_count)
                ground_2d = ground_lut[plot_labels]
            else:
                rows_s, cols_s = bright_2d.shape
                ground_grid = ground_by_tile(bright_2d, valid_2d, grid_h, grid_w)
                ground_columns = _interp_columns(ground_grid, self.width, grid_w)
                ground_2d = _interp_rows(_interp_columns(ground_grid, cols_s, grid_w), 0, rows_s, grid_h, rows_s)
            x = darkness(bright_2d, ground_2d)[valid_2d]
            x[~np.isfinite(x)] = np.nan
            clean[LDARK] = x
        if plot_labels is not None:
            self.log_cb(
                (
                    "The image is cut into {} plots: thresholds and ground brightness are fitted plot by plot."
                    if area_kind == "plots"
                    else (
                        "{} plots from the plot file: thresholds and ground brightness are fitted plot by plot."
                        if area_kind == "plot file"
                        else (
                            "PPE found {} plots from the alleys between them: thresholds and ground brightness are"
                            " fitted plot by plot."
                            if area_kind == "plot grid"
                            else (
                                "The field has {} kinds of areas that look different (bare ground told apart by its"
                                " smooth texture): thresholds and ground brightness are fitted zone by zone."
                                if area_kind == "zones"
                                else "The field has {} kinds of areas that look different (from closed canopy to small"
                                " plants"
                                " or bare ground): thresholds and ground brightness are fitted zone by zone."
                            )
                        )
                    )
                ).format(plot_count)
            )

        # Step 1 of the framework: rank by spread, keep the best layer of each spectral group,
        # and let the highest-spread groups vote.
        spreads = {name: unit_free_spread(x) for name, x in clean.items()}
        leaders = []
        for group, members in VI_GROUPS.items():
            have = [n for n in members if n in clean]
            if have:
                best = max(have, key=lambda n: (spreads[n], -members.index(n)))
                leaders.append((spreads[best], best, group))
        if LDARK in clean:  # its own group: brightness against the ground, not colour
            leaders.append((spreads[LDARK], LDARK, "darkness"))
        leaders.sort(key=lambda item: (-item[0], item[1]))
        max_layers = max(1, int(cfg.get("max_layers", MAX_LAYERS)))
        chosen = [name for _spread, name, _group in leaders[:max_layers]]
        forced = [str(n).lower().strip() for n in cfg.get("layers") or []]
        if forced:
            # "layers" lets a script name the voting layers itself; the panel never sets it.
            missing = [n for n in forced if n not in clean]
            if missing:
                raise ValueError("These layers cannot vote with the bands in this image: {}".format(", ".join(missing)))
            chosen = forced
            max_layers = len(forced)
        if len(chosen) < max_layers:
            # Fewer spectral groups than layers (an RGB image has one): add the next
            # highest-spread indices unless they are a near copy of a layer already chosen.
            for name in sorted(clean, key=lambda n: (-spreads[n], n)):
                if len(chosen) >= max_layers:
                    break
                if name not in chosen and all(self._correlation(clean[name], clean[c]) <= 0.95 for c in chosen):
                    chosen.append(name)
        self.log_cb(
            "Spread ranking (best index of each spectral group): {}".format(
                ", ".join("{} {:.3f}".format(name, spread) for spread, name, _g in leaders)
            )
        )
        self.progress(30, "Highest-spread layers selected: {}".format(", ".join(chosen)))
        split_sep = separability(clean[chosen[0]])
        weak_split = ""
        if np.isfinite(split_sep) and split_sep < WEAK_SPLIT:
            weak_split = (
                "Plants and ground do not separate clearly in this image (separation {:.2f} on a 0 to 1 scale; under"
                " {:.2f} is weak). This happens when plants are very few or tiny, or with RGB-only images. Check the"
                " mask closely; a higher threshold or the What PPE found card may help."
            ).format(split_sep, WEAK_SPLIT)
            self.log_cb("Warning: " + weak_split)
        else:
            self.log_cb(
                "Plant and ground separation: {:.2f} (0 to 1; under {:.2f} would be weak).".format(
                    split_sep, WEAK_SPLIT
                )
            )

        # Thresholds are fitted to the whole field and then follow local conditions (see local_offsets).
        adaptive = str(cfg.get("adaptation_mode", "adaptive")).lower().strip() not in ("global", "off", "none", "false")
        self.log_cb(
            (
                "Thresholds: fitted to the whole field, then shifted {} ({} {}).".format(
                    *(
                        ("zone by zone", plot_count, "zones")
                        if area_kind == "zones"
                        else ("plot by plot", plot_count, "plots")
                    )
                )
                if plot_labels is not None
                else "Thresholds: fitted to the whole field, then shifted locally on a {} x {} grid.".format(
                    grid_w, grid_h
                )
            )
            if adaptive
            else "Thresholds: one set for the whole field."
        )
        plot_shift = {}
        # 4.14.0: plots that look alike are grouped into 2 or 3 zones; each zone gets its own threshold slider
        zones_out = []
        if area_kind == "zones":
            n_crop = plot_count - (1 if bare_zone else 0)
            names = _zone_names(n_crop, "area")
            if bare_zone:  # 4.14.2: bare ground is a zone too (own slider, own colour): no place is left zoneless
                names = tuple(names) + ("zone {}: bare ground".format(n_crop + 1),)
            wkts = zone_outlines(
                np.arange(plot_count + 1),
                plot_labels,
                plot_count,
                self.template.GetGeoTransform(),
                self.width,
                self.height,
                self.template.GetProjection(),
            )
            for z in range(plot_count):
                zones_out.append(
                    {"name": names[z], "wkt": wkts[z], "plots": 0, "bare": bool(bare_zone and z == n_crop)}
                )
            self.log_cb(
                "Zones: {}; each zone gets its own threshold slider on the Review tab.".format(
                    ", ".join(z["name"] for z in zones_out)
                )
            )
        elif plot_labels is not None and zone_n >= 2 and plot_count >= 2:
            ref_name = next(
                (n for n in ("gli", "ndvi") if n in VI_META and all(b in sample_2d for b in VI_META[n][0])), None
            )
            ref_name = ref_name or next((n for n in chosen if n != LDARK), None)
            if ref_name:
                with np.errstate(all="ignore"):
                    ref_2d = np.asarray(compute_vi(ref_name, sample_2d), dtype=np.float32)
                zone_of_plot, n_zones, centers = group_plots(
                    ref_2d, plot_labels, plot_count, valid_2d, max_zones=min(zone_n, plot_count)
                )
                if zone_of_plot is not None:
                    names = _zone_names(n_zones, "plots")
                    wkts = zone_outlines(
                        zone_of_plot,
                        plot_labels,
                        n_zones,
                        self.template.GetGeoTransform(),
                        self.width,
                        self.height,
                        self.template.GetProjection(),
                        file_outlines if area_kind == "plot file" else None,
                    )
                    for z in range(n_zones):
                        zones_out.append(
                            {
                                "name": names[z],
                                "wkt": wkts[z],
                                "plots": int((zone_of_plot == z + 1).sum()),
                                "median_" + ref_name: centers[z],
                            }
                        )
                    self.log_cb(
                        "Zones: the {} plots fall into {} groups ({}); each zone gets its own threshold slider on the"
                        " Review tab.".format(
                            plot_count, n_zones, ", ".join("{} {}".format(z["plots"], z["name"]) for z in zones_out)
                        )
                    )

        # Step 2: four thresholds on every chosen layer.
        half_mixture = bool(cfg.get("half_mixture", False))
        models = []
        layer_details = []
        offsets = {}
        for name in chosen:
            x = clean[name][np.isfinite(clean[name])]
            polarity = VI_META.get(name, (None, 1))[1]
            o = otsu(x)
            c = cdf_threshold(x)
            k = kmeans_threshold(x, o)
            mo = multi_otsu(x) if polarity == 1 else None
            if not isinstance(c, tuple) and not np.isfinite(c):
                c = o
            methods = [("otsu", o), ("cdf", c), ("kmeans", k if np.isfinite(k) else o)]
            if mo:
                methods.append(("multiotsu", (mo[0], mo[1])))
            if half_mixture:
                # optional fifth method, off unless asked for (see half_mix_threshold)
                hmix = half_mix_threshold(name, sample, clean[name])
                methods.append(("halfmix", hmix if np.isfinite(hmix) else o))
            models.append((name, polarity, methods))
            shift_range = [0.0, 0.0]
            if adaptive and np.isfinite(o) and name != LDARK:  # darkness is already measured locally
                if mo and mo[0] < o < mo[1]:
                    low, high = mo[0], mo[1]
                else:
                    reach = 0.25 * float(np.percentile(x, 99) - np.percentile(x, 1))
                    low, high = o - reach, o + reach
                layer_2d = np.asarray(compute_vi(name, sample_2d), dtype=np.float32)
                if plot_labels is not None:
                    plot_shift[name] = plot_offsets(layer_2d, valid_2d, plot_labels, plot_count, o, low, high)
                    shift_range = [float(plot_shift[name].min()), float(plot_shift[name].max())]
                else:
                    offsets[name] = local_offsets(layer_2d, valid_2d, o, low, high, grid_h, grid_w)
                    shift_range = [float(offsets[name].min()), float(offsets[name].max())]
            layer_details.append(
                {
                    "layer": name,
                    "spread": spreads[name],
                    "methods": [m[0] for m in methods],
                    "thresholds": {m[0]: list(m[1]) if isinstance(m[1], tuple) else m[1] for m in methods},
                    "local_shift_range": shift_range,
                }
            )
            self.log_cb(
                "{}: spread {:.3f}; Otsu {:.4g}; CDF {}; k-means {:.4g}; multi-Otsu {}; local shift {:+.3f}"
                " to {:+.3f}".format(
                    LDARK_LABEL if name == LDARK else name,
                    spreads[name],
                    o,
                    "{:.4g} / {:.4g}".format(*c) if isinstance(c, tuple) else "{:.4g}".format(c),
                    methods[2][1],
                    "{:.4g} / {:.4g}".format(mo[0], mo[1]) if mo else "not used",
                    shift_range[0],
                    shift_range[1],
                )
            )

        # What PPE found: every reference is measured on this image, from the sample pixels the
        # voters agree on (the sample vote below, with the thresholds just fitted).
        total_s = np.zeros(next(iter(clean.values())).shape, np.float32)
        n_s = 0
        for name, polarity, methods in models:
            x = clean[name]
            for method, param in methods:
                vote = (
                    np.where(x > param[1], 1.0, np.where(x > param[0], 0.5, 0.0))
                    if isinstance(param, tuple)
                    else (x >= param)
                ).astype(np.float32)
                total_s += (1.0 - vote) if polarity < 0 else vote
                n_s += 1
        finding_fit = fit_findings(sample, math.sqrt(area_m2) if area_m2 else None, total_s / max(1, n_s))
        for what, why in finding_fit["not_checked"].items():
            self.log_cb("What PPE found: {} not checked ({}).".format(what, why))
        if finding_fit.get("note"):
            self.log_cb("What PPE found: " + finding_fit["note"] + ".")
        lv = finding_fit.get("levels") or {}
        if finding_fit["checks"]:
            self.log_cb(
                "What PPE found, this image's references: green leaves NDVI {}, green/red {}, brightness {}; sunlit"
                " ground NIR {}; leaf-side NDVI cut-offs x {:.2f} (plant from {:.2f}, canopy from {:.2f})."
                " Checks: {}.".format(
                    "{:.2f}".format(lv["leaf_ndvi"]) if "leaf_ndvi" in lv else "n/a",
                    "{:.2f}".format(lv["leaf_green_red"]) if "leaf_green_red" in lv else "n/a",
                    (
                        "{:.4f}".format(finding_fit["leaf_bright"])
                        if finding_fit.get("leaf_bright") is not None
                        else "n/a"
                    ),
                    "{:.3f}".format(finding_fit["soil_nir"]) if finding_fit.get("soil_nir") is not None else "n/a",
                    level_cut(lv, "leaf", 1.0),
                    finding_fit["ndvi_plant"],
                    finding_fit["ndvi_canopy"],
                    ", ".join(finding_fit["checks"]),
                )
            )
        pale_fit = finding_fit.get("pale")
        findings_not_checked = finding_fit["not_checked"]
        findings_note = finding_fit.get("note", "")
        if not finding_fit["checks"]:
            finding_fit = None

        # Colour guard (camera images with no NIR band): a pixel can only stay plant if it is
        # greener than the soil's own colour. Grey, white and black objects (vehicles, tarps,
        # residue, deep shade) can pass a visible index on brightness alone.
        colour_guard = None
        if cfg.get("colour_guard", True) and "nir" not in bands and all(b in sample for b in ("red", "green", "blue")):
            colour_guard = self._fit_colour_guard(sample, clean, models)
            if colour_guard and plot_labels is not None:
                # 4.13.0: each plot's own soil colour (pale pink soil in one plot, green-tinted gaps in the
                # next); a plot with too little soil keeps the field's soil colour.
                name0, pol0, methods0 = models[0]
                split0 = methods0[0][1]
                x0 = np.full(valid_2d.shape, np.nan, np.float32)
                x0[valid_2d] = clean[name0]
                soil_2d = valid_2d & np.isfinite(x0) & ((x0 < split0) if pol0 > 0 else (x0 > split0))
                lut = np.tile(np.asarray(colour_guard["soil"], np.float32), (plot_count + 1, 1))
                for p in range(1, plot_count + 1):
                    here = soil_2d & (plot_labels == p)
                    if here.sum() >= 80:
                        ref = [float(np.median(sample_2d[c][here])) for c in ("red", "green", "blue")]
                        if min(ref) > 0:
                            lut[p] = ref
                colour_guard["soil_by_plot"] = lut
                self.log_cb(
                    "Colour guard: soil colour R {:.3g} G {:.3g} B {:.3g}; plant pixels must be greener than"
                    " soil.".format(*colour_guard["soil"])
                )
                if colour_guard["plant_excess"] < WEAK_GREEN:
                    self.log_cb(
                        "WARNING: plants and soil have almost the same colour in this image (excess green {:.3f}). It"
                        " may hold little or no green vegetation, so check the mask before using it.".format(
                            colour_guard["plant_excess"]
                        )
                    )

        one_class, referee, low_end, high_end = single_class_check(sample)
        if one_class:
            self.log_cb(
                "WARNING: this image looks like all {} ({} runs only from {:.2f} to {:.2f}). Automatic thresholds"
                " always split an image in two, so check the mask before using it.".format(
                    "bare soil" if one_class == "soil" else "canopy", referee.upper(), low_end, high_end
                )
            )
        n_masks = sum(len(x[2]) for x in models)
        vote_path = os.path.join(run_dir, "vote_fraction.tif")
        out = self._create_output(vote_path, gdal.GDT_Float32, NODATA)
        rejection_path = os.path.join(run_dir, "bright_neutral_rejection.tif") if guard else ""
        rejection_out = self._create_output(rejection_path, gdal.GDT_Byte, 255) if guard else None
        shadow_rejection_path = os.path.join(run_dir, "shadow_rejection.tif") if shadow_guard else ""
        shadow_rejection_out = self._create_output(shadow_rejection_path, gdal.GDT_Byte, 255) if shadow_guard else None
        biofilm_rejection_path = os.path.join(run_dir, "biofilm_rejection.tif") if algae_guard else ""
        biofilm_rejection_out = self._create_output(biofilm_rejection_path, gdal.GDT_Byte, 255) if algae_guard else None
        # What PPE found (4.1). A pale pixel is a plant part (tassel, flower, head) only inside closed
        # canopy; beside soil it is a leaf edge with a little soil in the pixel (IH corn at V6). Shaded
        # leaves keep more NIR than bare soil in full sun; dark pixels that do not are unclear.
        findings_path = os.path.join(run_dir, "ppe_findings.tif")  # always: it also holds the sparse spots (code 6)
        findings_out = self._create_output(findings_path, gdal.GDT_Byte, 255)
        pale_path = findings_path  # code 1 = plant parts (the 3.9/4.0 pale-plant layer)
        rejected_count = shadow_rejected_count = biofilm_rejected_count = colour_rejected_count = valid_count = 0
        block_rows = self._block_rows()
        labels_path = os.path.join(run_dir, "ppe_confident_labels.tif")
        labels_out = self._create_output(labels_path, gdal.GDT_Byte, 255) if cfg.get("confident_labels", True) else None
        labels_n = np.zeros(3, np.int64)

        # Step 3: every layer x method result is one equal vote.
        columns = {name: _interp_columns(offsets[name], self.width, grid_w) for name in offsets}
        display = self._display_writer(display_path, channels, display_sample, cfg.get("reuse_from"))

        halo_r = max(finding_fit["soil_radius_px"], finding_fit["canopy_radius_px"]) if finding_fit else 0
        halo_bands = bool(finding_fit) and "nir" in self.sources and "red" in self.sources

        if plot_labels is not None:  # full-resolution pixel -> its cell on the sample grid -> its plot
            s_rows, s_cols = plot_labels.shape
            plot_cols = np.minimum((np.arange(self.width) * s_cols) // max(1, self.width), s_cols - 1)

        def block_votes(y):
            h = min(block_rows, self.height - y)
            if halo_bands:
                # The block and the rows around it that the findings need are read in one go (the same values;
                # a compressed, pixel-interleaved file is unpacked once per block instead of up to five times).
                top0 = max(0, y - halo_r)
                bottom0 = min(self.height, y + h + halo_r)
                wide = self._read_bands(list(self.sources), y=top0, h=bottom0 - top0)
                raw = {k: v[y - top0: y - top0 + h] for k, v in wide.items()}
            else:
                raw = self._read_bands(list(self.sources), y=y, h=h)
            ok = self._valid(raw)
            total = np.zeros((h, self.width), np.float32)
            wsum = 0.0
            rgb = display.convert(raw)
            if plot_labels is not None:
                plot_rows = np.minimum((np.arange(y, y + h) * s_rows) // max(1, self.height), s_rows - 1)
                plot_block = plot_labels[plot_rows][:, plot_cols]
            if pale_lut is not None:
                pale_block = pale_lut[plot_block]
            for name, polarity, methods in sorted(models, key=lambda m: m[0] == LDARK):
                stand_in = None
                if name == LDARK and pale_lut is not None:
                    # Outside the pale plots darkness repeats the other layers' vote (their result is unchanged);
                    # inside them greenness has nothing to see, so the darkness vote stands for all layers.
                    stand_in = total / max(wsum, 1e-12)
                    pale_scale = (wsum + len(methods)) / float(len(methods))
                    total[pale_block] = 0.0
                if name == LDARK:
                    ground = (
                        ground_lut[plot_block]
                        if ground_lut is not None
                        else _interp_rows(ground_columns, y, h, grid_h, self.height)
                    )
                    x = darkness(rgb_brightness(raw), ground)
                else:
                    x = raw[name] if name in raw else compute_vi(name, raw)
                if name in plot_shift:
                    x = x - plot_shift[name][plot_block]
                elif name in columns:
                    x = x - _interp_rows(columns[name], y, h, grid_h, self.height)
                for method, param in methods:
                    # Votes are 0, 0.5 or 1, added in float32 without float64 temporaries (same sums, exactly).
                    if isinstance(param, tuple) and param[1] >= param[0]:
                        vote = np.add(x > param[0], x > param[1], dtype=np.float32)
                        vote *= 0.5
                    elif isinstance(param, tuple):
                        vote = np.where(x > param[1], 1.0, np.where(x > param[0], 0.5, 0.0)).astype(np.float32)
                    else:
                        vote = (x >= param).astype(np.float32)
                    if polarity < 0:
                        np.subtract(1.0, vote, out=vote)
                    if stand_in is not None:
                        vote = np.where(pale_block, vote * pale_scale, stand_in).astype(np.float32)
                    total += vote
                    wsum += 1.0
                    del vote
                del x
            total /= max(wsum, 1e-12)
            result = total
            masks = {}
            if guard:
                masks["bright"] = self._bright_guard_mask(raw, guard) & ok
            if shadow_guard:
                masks["shadow"] = self._shadow_guard_mask(raw, shadow_guard) & ok
            if colour_guard:
                masks["colour"] = (
                    self._colour_guard_mask(
                        raw, dict(colour_guard, soil=[colour_guard["soil_by_plot"][plot_block, i] for i in range(3)])
                    )
                    if "soil_by_plot" in colour_guard
                    else self._colour_guard_mask(raw, colour_guard)
                ) & ok
            if algae_guard:
                masks["algae"] = self._algae_guard_mask(raw, algae_guard) & ok
            counts = {}
            for key in ("bright", "shadow", "colour", "algae"):
                if key in masks:
                    counts[key] = int((masks[key] & (result >= 0.45)).sum())
                    result[masks[key]] = 0.0
            nvalid = int(ok.sum())
            findings = None
            if not finding_fit:
                findings = np.where(ok, 0, 255).astype(np.uint8)
            else:
                r = max(finding_fit["soil_radius_px"], finding_fit["canopy_radius_px"])
                top = max(0, y - r)
                bottom = min(self.height, y + h + r)
                ndvi_h = None
                if "nir" in self.sources and "red" in self.sources:
                    nir_h = wide["nir"][top - top0: bottom - top0]  # read with the block (see above)
                    red_h = wide["red"][top - top0: bottom - top0]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ndvi_h = (nir_h - red_h) / (nir_h + red_h)
                findings = classify_findings(raw, ok, finding_fit, ndvi_h, y - top, result)
            result[~ok] = NODATA
            return y, h, result, ok, masks, counts, nvalid, rgb, findings

        from concurrent.futures import ThreadPoolExecutor

        self._thread_local = threading.local()
        starts = list(range(0, self.height, block_rows))
        workers = self._block_workers(block_rows, len(starts))
        self.log_cb(
            "Full-resolution pass: {} blocks of {} rows on {} worker thread(s).".format(
                len(starts), block_rows, workers
            )
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            nxt = 0

            def submit():
                nonlocal nxt
                if nxt < len(starts):
                    pending.append(pool.submit(block_votes, starts[nxt]))
                    nxt += 1

            for _ in range(workers + 1):
                submit()
            while pending:
                y, h, result, ok, masks, counts, nvalid, rgb, findings = pending.pop(0).result()
                submit()
                if findings is not None:
                    findings_out.GetRasterBand(1).WriteArray(findings, 0, y)
                display.write(rgb, y)
                rejected_count += counts.get("bright", 0)
                shadow_rejected_count += counts.get("shadow", 0)
                colour_rejected_count += counts.get("colour", 0)
                biofilm_rejected_count += counts.get("algae", 0)
                for key, target in (
                    ("bright", rejection_out),
                    ("shadow", shadow_rejection_out),
                    ("algae", biofilm_rejection_out),
                ):
                    if key in masks and target is not None:
                        target.GetRasterBand(1).WriteArray(
                            np.where(ok, masks[key].astype(np.uint8), 255).astype(np.uint8), 0, y
                        )
                valid_count += nvalid
                out.GetRasterBand(1).WriteArray(result, 0, y)
                if labels_out is not None:  # 4.15.0: written in the same pass (no second read of the vote)
                    lab, lab_n = confident_block(result)
                    labels_out.GetRasterBand(1).WriteArray(lab, 0, y)
                    labels_n += lab_n
                self.progress(
                    40 + int(45 * (y + h) / self.height),
                    "Combining {} full-resolution layer×method votes".format(n_masks),
                )
        display.close()
        self._thread_local = None
        out.FlushCache()
        out = None
        if rejection_out is not None:
            rejection_out.FlushCache()
            rejection_out = None
        if shadow_rejection_out is not None:
            shadow_rejection_out.FlushCache()
            shadow_rejection_out = None
        if biofilm_rejection_out is not None:
            biofilm_rejection_out.FlushCache()
            biofilm_rejection_out = None
        if findings_out is not None:
            findings_out.FlushCache()
            findings_out = None
        if labels_out is not None:
            labels_out.FlushCache()
            labels_out = None
        rejected_pct = 100.0 * rejected_count / max(1, valid_count) if guard else 0.0
        shadow_rejected_pct = 100.0 * shadow_rejected_count / max(1, valid_count) if shadow_guard else 0.0
        biofilm_rejected_pct = 100.0 * biofilm_rejected_count / max(1, valid_count) if algae_guard else 0.0
        if guard:
            self.log_cb("Bright-soil guard changed {:.2f}% of valid pixels from plant to soil.".format(rejected_pct))
        if shadow_guard:
            self.log_cb("Shadow guard changed {:.2f}% of valid pixels from plant to soil.".format(shadow_rejected_pct))
        colour_rejected_pct = 100.0 * colour_rejected_count / max(1, valid_count) if colour_guard else 0.0
        if colour_guard:
            self.log_cb("Colour guard changed {:.2f}% of valid pixels from plant to soil.".format(colour_rejected_pct))
        if algae_guard:
            self.log_cb("Algae guard changed {:.2f}% of valid pixels from plant to soil.".format(biofilm_rejected_pct))
        curve_path = os.path.join(run_dir, "threshold_curve.csv")
        self._write_curve(vote_path, curve_path)
        # Suggested starting threshold, from the votes on the same sample grid as the fitting sample.
        suggestion = None
        no_suggestion_reason = "too few pixels that are clearly all plant and all soil"
        if "nir" not in sample_2d:
            # Without NIR, plant and soil differ too little in colour for a reliable plant share per pixel
            # (tested on camera RGB fields: the estimate swung from far too much to far too little plant).
            no_suggestion_reason = "it needs a NIR band; camera (RGB) images start at the standard 0.50"
        elif cfg.get("suggest_threshold", True):
            rows, cols = next(iter(sample_2d.values())).shape
            vds = safe_gdal_open(vote_path)
            sample_votes = vds.GetRasterBand(1).ReadAsArray(buf_xsize=cols, buf_ysize=rows).astype(np.float64)
            vds = None
            sample_votes[(sample_votes == NODATA) | (sample_votes < 0) | (sample_votes > 1)] = np.nan
            suggestion = suggest_threshold(sample_votes, sample_2d, valid_2d, grid_h, grid_w)
        if suggestion:
            self.log_cb(
                "Suggested threshold {:.2f} (good range {:.2f}-{:.2f}): best match to pixels that are at least half"
                " plant.".format(suggestion["threshold"], suggestion["low"], suggestion["high"])
            )
        else:
            self.log_cb("No threshold suggestion ({}); starting at 0.50.".format(no_suggestion_reason))
        start_threshold = suggestion["threshold"] if suggestion else 0.5
        sparse_spots = {}
        if cfg.get("sparse_spots", True) and area_m2:
            sparse_spots = mark_sparse_spots(
                vote_path, findings_path, start_threshold, round(SPARSE_BLOCK_M / math.sqrt(area_m2))
            )
            if sparse_spots.get("whole_field_thin"):
                self.log_cb(
                    "Faint plants in sparse spots: not marked. {:.0f}% of the {:.0f} m squares have under {:.0f}% plant"
                    " at {:.2f}, so the whole field is thin, not a few spots: move the slider instead.".format(
                        sparse_spots["squares_pct"], SPARSE_BLOCK_M, SPARSE_COVER_MAX, start_threshold
                    )
                )
            else:
                self.log_cb(
                    "Faint plants in sparse spots: {:.1f}% of the {:.0f} m squares have under {:.0f}% plant at {:.2f};"
                    " {:,} pixels there reach {:.2f} ({:.2f}% of the image). They can be added to the mask.".format(
                        sparse_spots["squares_pct"],
                        SPARSE_BLOCK_M,
                        SPARSE_COVER_MAX,
                        start_threshold,
                        sparse_spots["pixels"],
                        sparse_spots["lower_threshold"],
                        sparse_spots["pixels_pct"],
                    )
                )
        weeds = {}
        if cfg.get("weeds", True) == "background" and area_m2:
            # 4.11.2: the plugin finds the weeds in a second job after the run (find_weeds), so the mask, the
            # card and the slider are ready without waiting for it; the weed kinds join the card when it ends.
            weeds = {"pending": True, "threshold": float(start_threshold)}
        elif cfg.get("weeds", True) and area_m2:
            self.progress(92, "Looking for weeds between and inside the crop rows")
            try:
                from .plant_count import mark_weeds

                weeds = mark_weeds(
                    vote_path,
                    findings_path,
                    start_threshold,
                    run_dir,
                    keep_dir=os.path.join(run_dir, "ppe_weeds"),
                    cfg={"row_spacing_cm": cfg["row_spacing_cm"]} if cfg.get("row_spacing_cm") else None,
                )
                self.log_cb(
                    "Weeds: {}.".format(weeds.get("note", "none found"))
                    + (
                        " Review them on the What PPE found card."
                        if weeds.get("between") or weeds.get("in_row")
                        else ""
                    )
                )
            except Exception as error:  # weeds are extra information: a failure must not stop the run
                weeds = {"note": "weeds not checked ({})".format(error)}
                self.log_cb("Weeds: not checked ({}).".format(error))
        labels = {}
        if cfg.get("confident_labels", True):
            labels = confident_summary(labels_path, labels_n)
            self.log_cb(
                "Confident labels for model training (ppe_confident_labels.tif): plant {:.1f}%, soil {:.1f}%, not"
                " labelled {:.1f}% (1 plant, 0 soil, 255 not labelled).".format(
                    labels["plant_pct"], labels["soil_pct"], labels["unlabelled_pct"]
                )
            )
        findings_hist = findings_histograms(findings_path, vote_path)
        pale_pct, pale_lost_pct = self._log_findings(findings_hist if finding_fit else None)
        result = dict(
            imported,
            vote_path=vote_path,
            curve_path=curve_path,
            threshold=start_threshold,
            suggestion=suggestion or {},
            suggestion_note="" if suggestion else no_suggestion_reason,
            selected_layers=chosen,
            chosen_layers=chosen,
            layer_details=layer_details,
            n_voters=n_masks,
            n_method_masks=n_masks,
            canopy_regime="classic",
            adaptation_mode="adaptive" if adaptive else "global",
            plots_fitted=plot_count,
            plot_source=area_kind,
            zones=zones_out,
            rgb_darkness=bool(LDARK in chosen),
            half_mixture=half_mixture,
            spread_ranking=[{"layer": name, "group": group, "spread": spread} for spread, name, group in leaders],
            mixed_class_vote=0.5,
            bright_guard=bool(guard),
            bright_rejection_path=rejection_path,
            bright_rejected_pct=rejected_pct,
            shadow_guard=bool(shadow_guard),
            shadow_rejection_path=shadow_rejection_path,
            shadow_rejected_pct=shadow_rejected_pct,
            biofilm_guard=bool(algae_guard),
            algae_guard_fit=algae_guard or {},
            biofilm_rejection_path=biofilm_rejection_path,
            biofilm_rejected_pct=biofilm_rejected_pct,
            colour_guard=bool(colour_guard),
            colour_rejected_pct=colour_rejected_pct,
            weak_green_warning=bool(colour_guard and colour_guard["plant_excess"] < WEAK_GREEN),
            single_class="",
            one_class_warning=one_class or "",
            pale_plant_path=pale_path,
            pale_plant_pct=pale_pct,
            pale_plant_lost_pct=pale_lost_pct,
            pale_plant_fit=pale_fit or {},
            findings_path=findings_path,
            findings_hist=findings_hist,
            findings_judged=bool(finding_fit),
            sparse_spots=sparse_spots,
            weeds=weeds,
            findings_fit={k: v for k, v in (finding_fit or {}).items() if k != "pale"},
            findings_not_checked=dict(findings_not_checked),
            findings_note=findings_note,
            split_separability=split_sep,
            weak_split_warning=weak_split,
            confident_labels=labels,
            confident_labels_path=labels.get("path", ""),
            ppe_version="native-" + PLUGIN_VERSION,
            processing_threads=self.thread_count,
            output_dir=cfg["output_dir"],
            timings={"total": time.time() - started},
        )
        with open(os.path.join(run_dir, "run_summary.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        self.progress(100, "Plant vote raster and threshold curve are ready")
        return result

    @staticmethod
    def _correlation(a, b):
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() < 3 or np.std(a[good]) == 0 or np.std(b[good]) == 0:
            return 0.0
        value = np.corrcoef(a[good], b[good])[0, 1]
        return abs(float(value)) if np.isfinite(value) else 0.0

    @staticmethod
    def _fit_colour_guard(sample, clean, models):
        """Soil colour for the colour guard, taken from the pixels the first voting layer's
        Otsu split calls soil."""
        if not models:
            return None
        name, polarity, methods = models[0]
        split = methods[0][1]
        x = clean[name]
        if not np.isfinite(split):
            return None
        soil_side = (x < split) if polarity > 0 else (x > split)
        r, g, b = sample["red"], sample["green"], sample["blue"]
        good = np.isfinite(x) & np.isfinite(r) & np.isfinite(g) & np.isfinite(b)
        soil = good & soil_side
        plant = good & ~soil_side
        if soil.sum() < 100 or plant.sum() < 100:
            return None
        ref = [float(np.median(v[soil])) for v in (r, g, b)]
        if min(ref) <= 0:
            return None
        guard = {"soil": ref}
        guard["plant_excess"] = float(np.median(NativePPEEngine._balanced_excess_green(sample, guard)[plant]))
        return guard

    @staticmethod
    def _balanced_excess_green(bands, guard):
        r = bands["red"] / guard["soil"][0]
        g = bands["green"] / guard["soil"][1]
        b = bands["blue"] / guard["soil"][2]
        return (2 * g - r - b) / np.maximum(r + g + b, 1e-6)

    @staticmethod
    def _colour_guard_mask(bands, guard):
        with np.errstate(all="ignore"):
            return ~(NativePPEEngine._balanced_excess_green(bands, guard) > 0)

    def _fit_bright_guard(self, bands, valid):
        if not all(name in bands for name in ("red", "green", "blue")) or not np.any(valid):
            return None
        red, green, blue = bands["red"], bands["green"], bands["blue"]
        brightness = (red + green + blue) / 3.0
        chroma = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
        evidence_names = [
            name for name in ("ndvi", "ndre") if name in VI_META and all(b in bands for b in VI_META[name][0])
        ]
        if not evidence_names:
            evidence_names = [name for name in ("ngrdi", "exg") if all(b in bands for b in VI_META[name][0])]
        evidence = {}
        for name in evidence_names:
            values = compute_vi(name, bands)
            threshold = otsu(values[valid])
            if np.isfinite(threshold):
                evidence[name] = threshold
        if not evidence:
            return None
        fitted = {
            "brightness": float(np.nanpercentile(brightness[valid], 90)),
            "chroma": float(np.nanpercentile(chroma[valid], 25)),
            "evidence": evidence,
        }
        self.log_cb(
            "Bright-soil safeguard: brightness ≥ {:.4g}, RGB chroma ≤ {:.4g}, and no {} support.".format(
                fitted["brightness"], fitted["chroma"], "/".join(evidence)
            )
        )
        return fitted

    @staticmethod
    def _bright_guard_mask(bands, guard):
        red, green, blue = bands["red"], bands["green"], bands["blue"]
        brightness = (red + green + blue) / 3.0
        chroma = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
        vegetation = np.zeros(brightness.shape, dtype=bool)
        for name, threshold in guard["evidence"].items():
            vegetation |= compute_vi(name, bands) >= threshold
        return (brightness >= guard["brightness"]) & (chroma <= guard["chroma"]) & ~vegetation

    def _fit_shadow_guard(self, bands, valid):
        """Fit adaptive threshold for unilluminated shadows and black sensor pixels."""
        if not np.any(valid):
            return None
        if all(name in bands for name in ("red", "green", "blue")):
            brightness = (bands["red"] + bands["green"] + bands["blue"]) / 3.0
        elif "red" in bands:
            brightness = bands["red"]
        else:
            brightness = next(iter(bands.values()))

        b_valid = brightness[valid]
        b_valid = b_valid[np.isfinite(b_valid)]
        if not b_valid.size:
            return None
        b_thresh = float(np.nanpercentile(b_valid, 15))

        has_nir = "nir" in bands and "red" in bands
        nirv_floor = None
        if has_nir:
            nir = bands["nir"]
            red = bands["red"]
            denom = np.maximum(nir + red, 1e-6)
            ndvi = (nir - red) / denom
            nirv = (nir * ndvi)[valid]
            nirv = nirv[np.isfinite(nirv)]
            if nirv.size >= 10:
                o_nirv = otsu(nirv)
                if np.isfinite(o_nirv) and o_nirv > 0:
                    nirv_floor = float(0.60 * o_nirv)
            if nirv_floor is None and nirv.size > 0:
                p50 = float(np.nanpercentile(nirv, 50))
                if p50 > 0:
                    nirv_floor = float(0.50 * p50)

        # A leaf in shade keeps a leaf's NDVI (a ratio is unchanged when all bands dim together);
        # a dark gap or shaded soil does not. So a dark pixel whose NDVI reaches the plant class
        # of the field (upper multi-Otsu cut) is kept as a leaf. Without this, a closed canopy
        # (Kritis, 8 Aug 2025) lost a quarter of its shaded leaves.
        ndvi_keep = None
        if has_nir:
            nd = ((bands["nir"] - bands["red"]) / np.maximum(bands["nir"] + bands["red"], 1e-6))[valid]
            nd = nd[np.isfinite(nd)]
            if nd.size >= 100:
                cuts = multi_otsu(nd)
                split = otsu(nd)
                if cuts and np.isfinite(split):
                    ndvi_keep = float(max(cuts[1], split))
        # With a red-edge band the shaded leaf must also show a leaf's red-edge contrast
        # (NDRE at least its Otsu split), which dark soil and gaps do not.
        ndre_keep = None
        if ndvi_keep is not None and "re" in bands:
            ne = ((bands["nir"] - bands["re"]) / np.maximum(bands["nir"] + bands["re"], 1e-6))[valid]
            ne = ne[np.isfinite(ne)]
            if ne.size >= 100:
                split = otsu(ne)
                ndre_keep = float(split) if np.isfinite(split) else None
        fitted = {
            "b_thresh": b_thresh,
            "has_nir": has_nir,
            "nirv_floor": nirv_floor,
            "ndvi_keep": ndvi_keep,
            "ndre_keep": ndre_keep,
        }
        if nirv_floor is not None:
            self.log_cb(
                "Shadow guard: dark means brightness < {:.5g}; a dark pixel is kept as plant if NIRv ≥"
                " {:.5g}{}.".format(
                    b_thresh,
                    nirv_floor,
                    " or NDVI ≥ {:.3f} (a shaded leaf)".format(ndvi_keep) if ndvi_keep is not None else "",
                )
            )
        else:
            self.log_cb(
                "Shadow & black-pixel safeguard: brightness < {:.5g}, requiring visible greenness.".format(b_thresh)
            )
        return fitted

    @staticmethod
    def _shadow_guard_mask(bands, guard):
        """Identify dark shadow and black pixels that lack vegetation characteristics."""
        if all(name in bands for name in ("red", "green", "blue")):
            red, green, blue = bands["red"], bands["green"], bands["blue"]
            brightness = (red + green + blue) / 3.0
            gr = green / np.maximum(red, 1e-6)
            exg = 2.0 * green - red - blue
        elif "red" in bands:
            red = bands["red"]
            brightness = red
            green = red
            gr = np.ones_like(red)
            exg = np.zeros_like(red)
        else:
            brightness = next(iter(bands.values()))
            red = green = brightness
            gr = np.ones_like(brightness)
            exg = np.zeros_like(brightness)

        is_dark = brightness < guard["b_thresh"]

        if guard.get("has_nir") and "nir" in bands and "red" in bands and guard.get("nirv_floor") is not None:
            nir = bands["nir"]
            denom = np.maximum(nir + red, 1e-6)
            ndvi = (nir - red) / denom
            nirv = nir * ndvi
            # Living vegetation in shade reflects NIR skylight (NIRv >= floor) or exhibits greenness with moderate NIRv
            is_veg = (nirv >= guard["nirv_floor"]) | ((gr >= 1.6) & (nirv >= 0.5 * guard["nirv_floor"]))
            if guard.get("ndvi_keep") is not None:
                leaf_in_shade = ndvi >= guard["ndvi_keep"]
                if guard.get("ndre_keep") is not None and "re" in bands:
                    ndre = (nir - bands["re"]) / np.maximum(nir + bands["re"], 1e-6)
                    leaf_in_shade &= ndre >= guard["ndre_keep"]
                is_veg |= leaf_in_shade
        else:
            # RGB-only: require clear green excess or green/red contrast
            is_veg = (gr >= 1.25) | (exg > 0)

        return is_dark & ~is_veg

    def _fit_algae_guard(self, sample):
        """Fit the algae guard: how much red-edge contrast do bare soil and plants have here?

        Algae, moss and biofilm on wet soil are green and absorb red light, so NDVI and the
        visible greenness indices can take them for plants. What they lack is the steep rise
        from the red-edge band to the NIR band that a leaf has: their NDRE stays close to bare
        soil. The guard measures the bare-soil level (median NDRE of the 5 % of pixels with the
        lowest NDVI) and the plant level (median NDRE of the pixels above the NDVI Otsu split),
        and later rejects plant candidates that show less than a quarter of the plant's rise.

        A quarter, not more: plants that are pale or short of nitrogen also have a weak
        red-edge rise. On the IH test field (6 June 2023) a floor at one third removed real
        plants in the sparse plots, while on the Tifton field (22 May 2024) algae sits below
        one quarter. It needs red, red-edge and NIR bands; without them it is skipped, because
        greenness or texture alone cannot tell algae from a small or shaded leaf.
        """
        if not all(name in sample for name in ("red", "re", "nir")):
            self.log_cb("Algae guard skipped: it needs red, red-edge and NIR bands.")
            return None
        ndvi = compute_vi("ndvi", sample)
        ndre = compute_vi("ndre", sample)
        good = np.isfinite(ndvi) & np.isfinite(ndre)
        if good.sum() < 400:
            return None
        ndvi = ndvi[good]
        ndre = ndre[good]
        split = otsu(ndvi)
        if not np.isfinite(split):
            return None
        soil = ndre[ndvi <= np.percentile(ndvi, 5)]
        plant = ndre[ndvi >= split]
        if soil.size < 20 or plant.size < 50:
            return None
        soil_mid = float(np.median(soil))
        plant_mid = float(np.median(plant))
        if not soil_mid < plant_mid:
            self.log_cb("Algae guard skipped: red-edge contrast does not separate soil from plants in this image.")
            return None
        floor = soil_mid + ALGAE_GUARD_SHARE * (plant_mid - soil_mid)
        self.log_cb(
            "Algae guard: a plant must have NDRE above {:.3f} (bare soil is typically {:.3f}, plants {:.3f}).".format(
                floor, soil_mid, plant_mid
            )
        )
        return {"ndre_floor": floor, "soil_ndre_median": soil_mid, "plant_ndre_median": plant_mid}

    @staticmethod
    def _algae_guard_mask(bands, guard):
        """Pixels whose red-edge contrast is no higher than bare soil's."""
        return compute_vi("ndre", bands) < guard["ndre_floor"]

    def _write_curve(self, vote_path, curve_path):
        ds = safe_gdal_open(vote_path)
        ratio = self.width / max(1, self.height)
        bx = min(self.width, max(1, int(math.sqrt(300000 * ratio))))
        by = min(self.height, max(1, int(300000 / bx)))
        x = ds.GetRasterBand(1).ReadAsArray(buf_xsize=bx, buf_ysize=by).astype(float)
        x = x[(x != NODATA) & np.isfinite(x)]
        with open(curve_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(("plant_thresh", "canopy_pct"))
            for t in np.arange(0.15, 0.951, 0.01):
                w.writerow((round(float(t), 2), float(100 * np.mean(x >= max(0, t - 0.05)))))

    @_bigger_gdal_cache
    def batch_run(self, cfg):
        """Run PPE on every image of cfg['batch_folder'] (see list_batch_images), one after another.
        Each image gets its own folder under cfg['output_dir']; one image failing does not stop the rest.
        Writes ppe_batch.json (updated after every image) and returns it."""
        items = cfg.get("batch_items") or list_batch_images(cfg.get("batch_folder"))
        if not items:
            raise ValueError("No images found in the folder: it needs raster files (.tif) or band folders.")
        root = cfg["output_dir"]
        os.makedirs(root, exist_ok=True)
        work_root = cfg.get("work_dir") or os.path.join(root, "ppe_work")
        manifest_path = os.path.join(root, "ppe_batch.json")
        started = time.time()
        common = {
            k: v
            for k, v in cfg.items()
            if k
            not in (
                "action",
                "batch_items",
                "batch_folder",
                "output_dir",
                "work_dir",
                "source_mode",
                "stacked_path",
                "folder_path",
                "band_files",
            )
        }
        manifest = {
            "batch_folder": cfg.get("batch_folder", ""),
            "output_dir": root,
            "created": datetime.now().isoformat(timespec="seconds"),
            "ppe_version": "native-" + PLUGIN_VERSION,
            "items": [],
        }
        outer = self.progress_cb
        n = len(items)
        self.log_cb("Batch: {} image(s) in {}.".format(n, cfg.get("batch_folder", "the list")))
        # 4.12.0: the weeds of each image are found on a helper thread while the next image runs.
        from concurrent.futures import ThreadPoolExecutor

        weed_pool = ThreadPoolExecutor(max_workers=1) if cfg.get("weeds", True) else None
        weed_jobs = []

        def weeds_for(r, result_path):
            helper = NativePPEEngine(log=lambda m: None)
            w = helper.find_weeds(
                {
                    "run_dir": os.path.dirname(r["vote_path"]),
                    "vote_path": r["vote_path"],
                    "findings_path": r["findings_path"],
                    "rgb_path": "",
                    "threshold": (r.get("weeds") or {}).get("threshold", r.get("threshold", 0.5)),
                    "row_spacing_cm": cfg.get("row_spacing_cm"),
                }
            )
            r.update(
                weeds=w["weeds"],
                findings_path=w["findings_path"],
                pale_plant_path=w["findings_path"],
                findings_hist=w["findings_hist"],
            )
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(_jsonable(r), f)
            return {k: w["weeds"].get(k) for k in ("between", "in_row", "rows_found")}

        for i, item in enumerate(items):
            if self.cancelled():
                raise Cancelled("Batch cancelled after {} of {} images; those are kept in ppe_batch.json.".format(i, n))
            name = item["name"]
            out_dir = os.path.join(root, name)
            entry = {
                "name": name,
                "source_mode": item["source_mode"],
                "source": item.get("stacked_path") or item.get("folder_path"),
                "output_dir": out_dir,
                "status": "running",
            }
            self.progress_cb = lambda p, m, i=i, name=name: outer(
                int(100 * (i + p / 100.0) / n), "{} ({}/{}): {}".format(name, i + 1, n, m)
            )
            t0 = time.time()
            try:
                r = self.run(
                    dict(
                        common,
                        **{k: v for k, v in item.items() if k != "name"},
                        output_dir=out_dir,
                        work_dir=os.path.join(work_root, name),
                        weeds="background" if weed_pool else False,
                    )
                )
                os.makedirs(out_dir, exist_ok=True)
                result_path = os.path.join(out_dir, "ppe_batch_result.json")
                with open(result_path, "w", encoding="utf-8") as f:
                    json.dump(_jsonable(r), f)
                t = float(r.get("threshold", 0.5))
                entry.update(
                    status="done",
                    result_path=result_path,
                    threshold=t,
                    suggested_threshold=t if r.get("suggestion") else None,
                    canopy_pct=canopy_at(r.get("curve_path"), t),
                    split_separability=r.get("split_separability"),
                    weak_split=bool(r.get("weak_split_warning")),
                    warnings=[
                        w
                        for w in (
                            "plants and ground do not separate clearly" if r.get("weak_split_warning") else "",
                            "looks like bare soil only" if r.get("one_class_warning") == "soil" else "",
                            "looks like closed canopy only" if r.get("one_class_warning") == "plant" else "",
                            "plants barely greener than soil" if r.get("weak_green_warning") else "",
                        )
                        if w
                    ],
                    layers=r.get("chosen_layers"),
                    seconds=time.time() - t0,
                )
                if weed_pool and (r.get("weeds") or {}).get("pending"):
                    weed_jobs.append((name, entry, weed_pool.submit(weeds_for, r, result_path)))
                self.log_cb(
                    "Batch {}/{}: {} done in {:.0f} s (threshold {:.2f}{}).".format(
                        i + 1,
                        n,
                        name,
                        entry["seconds"],
                        t,
                        "; check it: " + ", ".join(entry["warnings"]) if entry["warnings"] else "",
                    )
                )
            except Cancelled:
                if weed_pool:
                    weed_pool.shutdown(wait=True, cancel_futures=True)
                raise
            except Exception as exc:
                entry.update(
                    status="failed",
                    error="{}: {}".format(type(exc).__name__, str(exc).strip() or "no details"),
                    seconds=time.time() - t0,
                )
                self.log_cb(
                    "Batch {}/{}: {} failed ({}); going on with the next image.".format(i + 1, n, name, entry["error"])
                )
            manifest["items"].append(entry)
            manifest["seconds"] = time.time() - started
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(_jsonable(manifest), f, indent=1)
        if weed_pool:
            outer(99, "Finishing the weeds of the last images")
            for name, entry, job in weed_jobs:
                try:
                    entry["weeds"] = job.result()
                except Exception as exc:  # weeds are extra information: the image stays done
                    self.log_cb("Batch: weeds of {} not checked ({}).".format(name, exc))
            weed_pool.shutdown(wait=True)
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(_jsonable(manifest), f, indent=1)
        self.progress_cb = outer
        done = sum(1 for e in manifest["items"] if e["status"] == "done")
        self.log_cb(
            "Batch finished: {} of {} images done in {:.0f} s; {} to check first.".format(
                done, n, time.time() - started, sum(1 for e in manifest["items"] if e.get("warnings"))
            )
        )
        manifest["manifest_path"] = manifest_path
        return manifest

    def batch_finalize(self, cfg):
        """Write the mask of every finished image of a batch at its own threshold (cfg['choices']:
        name -> {threshold, clip_codes, add_codes}; default: the image's suggested or starting threshold).
        Writes ppe_batch_summary.csv next to ppe_batch.json and returns the rows."""
        manifest_path = cfg["manifest_path"]
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        choices = cfg.get("choices") or {}
        rows = []
        items = [e for e in manifest["items"] if e.get("status") == "done"]
        if not items:
            raise ValueError("No finished images in this batch to finalize.")
        outer = self.progress_cb
        n = len(items)
        for i, e in enumerate(items):
            if self.cancelled():
                raise Cancelled("Finalizing cancelled after {} of {} images.".format(i, n))
            r = load_batch_result(e["result_path"])
            c = choices.get(e["name"]) or {}
            t = float(c.get("threshold", e.get("threshold", 0.5)))
            self.progress_cb = lambda p, m, i=i, name=e["name"]: outer(
                int(100 * (i + p / 100.0) / n), "{} ({}/{}): {}".format(name, i + 1, n, m)
            )
            a = self.apply(
                {
                    "vote_path": r["vote_path"],
                    "threshold": t,
                    "output_dir": e["output_dir"],
                    "findings_path": r.get("findings_path"),
                    "clip_codes": c.get("clip_codes") or [],
                    "add_codes": c.get("add_codes") or [],
                    "chosen_layers": r.get("chosen_layers"),
                    "source_mode": e["source_mode"],
                    "stacked_path": e["source"] if e["source_mode"] == "stacked" else "",
                    "folder_path": e["source"] if e["source_mode"] == "folder" else "",
                    "threads": cfg.get("threads"),
                }
            )
            rows.append(
                {
                    "image": e["name"],
                    "threshold": round(t, 3),
                    "reviewed": bool(c.get("reviewed")),
                    "canopy_pct": round(a["canopy_pct"], 3),
                    "left_out": "; ".join(a.get("left_out") or {}),
                    "added_pixels": a.get("added_pixels", 0),
                    "check": "; ".join(e.get("warnings") or []),
                    "separation": e.get("split_separability"),
                    "mask_path": a["mask_path"],
                    "confident_labels": r.get("confident_labels_path", ""),
                }
            )
            self.log_cb(
                "Finalized {} ({}/{}): threshold {:.2f}, plant {:.1f}%.".format(e["name"], i + 1, n, t, a["canopy_pct"])
            )
        self.progress_cb = outer
        summary = os.path.join(os.path.dirname(manifest_path), "ppe_batch_summary.csv")
        with open(summary, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.log_cb("Batch summary: {}".format(summary))
        return {"summary_csv": summary, "rows": rows, "manifest_path": manifest_path, "batch_finalized": True}

    @_bigger_gdal_cache
    def apply(self, cfg):
        """Write the plant mask. With crop areas (cfg zone_path + zone_thresholds: index 0 for the rest
        of the image, then one per crop) each area gets its own threshold; the vote is unchanged."""
        self.thread_count = max(1, min(16, int(cfg.get("threads", self.thread_count) or self.thread_count)))
        vote_path = cfg["vote_path"]
        ds = safe_gdal_open(vote_path)
        self.template = ds
        self.width = ds.RasterXSize
        self.height = ds.RasterYSize
        threshold = float(cfg["threshold"])
        out_dir = cfg["output_dir"]
        os.makedirs(out_dir, exist_ok=True)
        zone_path = cfg.get("zone_path") or ""
        zone_t = [float(t) for t in cfg.get("zone_thresholds") or []]
        zones = safe_gdal_open(zone_path) if zone_path and len(zone_t) > 1 else None
        if zones is not None and (zones.RasterXSize != self.width or zones.RasterYSize != self.height):
            zones = None
        if zones is not None:
            zone_t[0] = threshold
        cut = np.maximum(0, np.array(zone_t if zones is not None else [threshold], dtype=float) - 0.05)
        clip = sorted({int(c) for c in cfg.get("clip_codes") or [] if int(c) in FINDING_NAMES})
        add = sorted(
            {int(c) for c in cfg.get("add_codes") or [] if int(c) in FINDING_NAMES and int(c) not in clip}
        )  # 4.6.5: any kind; leaving out wins
        # Each choice of left-out findings gets its own file, so QGIS can never show an older copy of the mask.
        mask_path = os.path.join(
            out_dir,
            ("ppe_plant_mask_by_crop" if zones is not None else "ppe_plant_mask_{:.2f}".format(threshold))
            + ("_without_" + "_".join(FINDING_FILE_NAMES[k] for k in clip) if clip else "")
            + ("_with_" + "_".join(FINDING_FILE_NAMES[k] for k in add) if add else "")
            + ".tif",
        )
        out = self._create_output(mask_path, gdal.GDT_Byte, 255)
        n = len(cut)
        count = np.zeros(n, np.int64)
        valid_count = np.zeros(n, np.int64)
        findings = (
            safe_gdal_open(cfg["findings_path"])
            if (clip or add) and cfg.get("findings_path") and os.path.isfile(cfg["findings_path"])
            else None
        )
        if findings is not None and (findings.RasterXSize != self.width or findings.RasterYSize != self.height):
            findings = None
        if (clip or add) and findings is None:
            raise ValueError(
                "The findings layer of this run is missing, so nothing can be left out of or added to the mask. Run PPE"
                " again."
            )
        added = 0
        added_by = np.zeros(max(FINDING_CODES) + 1, np.int64)
        removed = np.zeros(max(FINDING_CODES) + 1, np.int64)
        # 4.15.0: smooth zone borders and row-aware zones (Review tab); both need zones and a metre-sized pixel
        bare = [bool(b) for b in (cfg.get("zone_bare") or [])]
        crop_lut = np.array([False] + [not (bare[k - 1] if k - 1 < len(bare) else False) for k in range(1, n)], bool)
        pix_m = _pixel_m(ds) if zones is not None else None
        try:
            blend_m = float(cfg.get("zone_blend_m") or 0.0)
        except (TypeError, ValueError):
            blend_m = 0.0
        blend_r = int(round(blend_m / 2.0 / pix_m)) if (pix_m and blend_m > 0 and n > 2) else 0
        blend_grid = None
        if zones is not None and blend_r and len({round(float(c), 6) for c, k in zip(cut, crop_lut) if k}) > 1:
            # the blended thresholds on a grid of about 10 cm (a 1.5 m blend needs no finer), used at full resolution
            f = max(1, int(round(0.10 / pix_m)))
            gx, gy = max(1, self.width // f), max(1, self.height // f)
            zc = zones.GetRasterBand(1).ReadAsArray(buf_xsize=gx, buf_ysize=gy).astype(np.intp)
            zc = np.clip(np.where(zc == 255, 0, zc), 0, n - 1)
            rc = max(1, int(round(blend_r * gx / float(self.width))))
            blend_grid = blend_cuts(zc, cut, crop_lut, rc)
            mixed_grid = np.abs(blend_grid - cut[zc]) > 1e-12
            cols_g = np.minimum((np.arange(self.width) * gx) // self.width, gx - 1)
        rows_model = None
        if zones is not None and cfg.get("follow_rows") and cfg.get("rows_path") and os.path.isfile(cfg["rows_path"]):
            with open(cfg["rows_path"], encoding="utf-8") as f:
                rows_model = json.load(f)
        row_lut = np.array([False] + [True] * (n - 1), bool)  # every zone; outside the zones nothing changes
        for y in range(0, self.height, 512):
            h = min(512, self.height - y)
            x = ds.GetRasterBand(1).ReadAsArray(0, y, self.width, h)
            valid = (x != NODATA) & np.isfinite(x)
            z = (
                zones.GetRasterBand(1).ReadAsArray(0, y, self.width, h).astype(np.intp)
                if zones is not None
                else np.zeros(x.shape, np.intp)
            )
            z = np.clip(z, 0, n - 1)
            cut_px = cut[z]
            if blend_grid is not None:
                rows_g = np.minimum((np.arange(y, y + h) * gy) // self.height, gy - 1)
                near = mixed_grid[rows_g][:, cols_g] & crop_lut[z]  # near a border between crop zones
                cut_px = np.where(near, blend_grid[rows_g][:, cols_g], cut_px)
            if rows_model is not None:
                bonus = row_bonus(rows_model, y, h, self.width, zones=z)
                x = np.where(valid & row_lut[z], np.clip(x + bonus, 0.0, 1.0), x)
            plant = valid & (x >= cut_px)
            if findings is not None:
                f = findings.GetRasterBand(1).ReadAsArray(0, y, self.width, h)
                if add:
                    extra = valid & ~plant & np.isin(f, add)
                    added += int(extra.sum())
                    plant |= extra
                    added_by += np.bincount(
                        np.clip(f[extra].astype(np.intp), 0, added_by.size - 1), minlength=added_by.size
                    )[: added_by.size]
                out_of_mask = plant & np.isin(f, clip)
                removed += np.bincount(
                    np.clip(f[out_of_mask].astype(np.intp), 0, removed.size - 1), minlength=removed.size
                )[: removed.size]
                plant &= ~out_of_mask
            m = np.where(valid, plant.astype(np.uint8), 255).astype(np.uint8)
            out.GetRasterBand(1).WriteArray(m, 0, y)
            count += np.bincount(z[plant], minlength=n)[:n]
            valid_count += np.bincount(z[valid], minlength=n)[:n]
            self.progress(int(100 * (y + h) / self.height), "Writing native-resolution plant mask")
        out.FlushCache()
        out = None
        build_overviews(mask_path, "NEAREST")  # the finalized mask draws fast at every zoom
        result = {
            "mask_path": mask_path,
            "mask_qgis_path": mask_path,
            "threshold": threshold,
            "canopy_pct": 100 * count.sum() / max(1, valid_count.sum()),
            "clip_codes": clip,
            "left_out": {FINDING_NAMES[k]: int(removed[k]) for k in clip},
            "left_out_pct": 100.0 * removed.sum() / max(1, valid_count.sum()),
            "left_out_pixels": int(removed.sum()),
            "canopy_before_clip_pct": 100 * (count.sum() + removed.sum() - added) / max(1, valid_count.sum()),
            "add_codes": add,
            "added_pixels": added,
            "added": {FINDING_NAMES[k]: int(added_by[k]) for k in add},
        }
        if add:
            self.log_cb(
                "Added to the mask: {} ({:,} pixels).".format(
                    ", ".join("{} {:,}".format(FINDING_NAMES[k], int(added_by[k])) for k in add), added
                )
            )
        if clip:
            self.log_cb(
                "Left out of the mask: "
                + ", ".join("{} ({:,} pixels)".format(FINDING_NAMES[k], int(removed[k])) for k in clip)
                + "."
            )
        if zones is not None:
            names = list(cfg.get("zone_names") or [])
            result["zone_path"] = zone_path
            result["zone_thresholds"] = zone_t
            result["crops"] = [
                {
                    "crop": names[k - 1] if k - 1 < len(names) else "crop {}".format(k),
                    "threshold": zone_t[k],
                    "pixels": int(valid_count[k]),
                    "canopy_pct": 100 * count[k] / valid_count[k] if valid_count[k] else None,
                }
                for k in range(1, n)
            ]
            result["rest_canopy_pct"] = 100 * count[0] / valid_count[0] if valid_count[0] else None
            result["zone_blend_m"] = blend_m if blend_r else 0.0
            result["follow_rows"] = rows_model is not None
        record = self.write_run_record(cfg, result, out_dir)
        if record:
            result["run_record"] = record
        return result

    def _log_findings(self, hist):
        """Write the findings into the log; return (plant parts as percent of the plant at 0.30,
        percent of the plant parts that drop out of the mask at 0.60)."""
        if hist is None:
            return 0.0, 0.0
        shares = finding_shares(hist, 0.30)
        self.log_cb(
            "What PPE found (percent of the plant at 0.30): "
            + "; ".join("{} {:.2f}%".format(FINDING_NAMES[k], shares[k]) for k in FINDING_CODES if k not in ADD_CODES)
            + ". Information only; the mask is not changed unless you leave them out."
        )
        h = np.asarray(hist[1])
        levels = h.size - 1
        low = h[int(np.ceil(0.25 * levels - 1e-9)):].sum()
        high = h[int(np.ceil(0.55 * levels - 1e-9)):].sum()
        return float(shares[1]), float(100.0 * (low - high) / low) if low else 0.0

    def prepare_crop_areas(self, cfg):
        """Turn the crop outlines into (1) a crop-area raster on the image grid (0 = outside every
        outline, 1..n = the crops in the order listed; where outlines overlap the crop listed first
        wins), (2) a preview raster holding vote + 10 x crop number, so that one colour ramp can show a
        different threshold in every area, and (3) for every area a canopy-by-threshold curve from all
        of its pixels. The vote itself is not changed."""
        vote = safe_gdal_open(cfg["vote_path"])
        if vote is None:
            raise ValueError("The vote raster is missing; run PPE again.")
        self.template = vote
        self.width = vote.RasterXSize
        self.height = vote.RasterYSize
        areas = [a for a in cfg.get("crop_areas") or [] if a.get("wkt")]
        if not areas:
            raise ValueError("Draw at least one crop area first.")
        out_dir = cfg.get("output_dir") or os.path.dirname(cfg["vote_path"])
        os.makedirs(out_dir, exist_ok=True)
        zone_path = os.path.join(out_dir, "ppe_crop_areas.tif")
        preview_path = os.path.join(out_dir, "ppe_vote_by_crop.tif")
        self.progress(5, "Drawing the crop areas on the image grid")
        zones = self._create_output(zone_path, gdal.GDT_Byte, 255)
        zones.GetRasterBand(1).Fill(0)
        zones.GetRasterBand(1).SetNoDataValue(255)
        srs = osr.SpatialReference()
        wkt = vote.GetProjection()
        if wkt:
            srs.ImportFromWkt(wkt)
        memory = ogr.GetDriverByName("Memory").CreateDataSource("")
        layer = memory.CreateLayer("crops", srs=srs if wkt else None, geom_type=ogr.wkbMultiPolygon)
        layer.CreateField(ogr.FieldDefn("zone", ogr.OFTInteger))
        for k in range(len(areas), 0, -1):  # last first, so the crop listed first wins overlaps
            geometry = ogr.CreateGeometryFromWkt(areas[k - 1]["wkt"])
            if geometry is None or geometry.IsEmpty():
                continue
            feature = ogr.Feature(layer.GetLayerDefn())
            feature.SetField("zone", k)
            feature.SetGeometry(geometry)
            layer.CreateFeature(feature)
        gdal.RasterizeLayer(zones, [1], layer, options=["ATTRIBUTE=zone"])
        zones.FlushCache()
        n = len(areas) + 1
        bare_lut = np.array([False] + [bool(a.get("bare")) for a in areas], bool)
        rows_model, rows_path = None, ""
        pix_m = _pixel_m(vote)
        if cfg.get("follow_rows") and pix_m:
            self.progress(8, "Finding the crop rows")
            # every zone, bare ground too (pale plots can fall in it): where no rows show (roads, alleys, closed
            # canopy) the change fades to nothing by itself
            row_lut = np.array([False] + [True] * (n - 1), bool)
            rows_model = self._fit_rows_on(vote, zones, row_lut, pix_m)
            if rows_model:
                rows_model["crop_lut"] = row_lut.tolist()
                rows_path = os.path.join(out_dir, "ppe_rows.json")
                rows_model["profiles_path"] = os.path.join(out_dir, "ppe_row_profiles.npy")
                np.save(rows_model["profiles_path"], rows_model["_profiles"])
                with open(rows_path, "w", encoding="utf-8") as f:
                    json.dump({k: v for k, v in rows_model.items() if not k.startswith("_")}, f)
                self.log_cb(
                    "Crop rows: {:.0f} cm apart at {:.1f}°, clear in {:.0f} % of the crop zones; faint pixels on the"
                    " rows count a little more, pixels between rows a little less.".format(
                        100 * rows_model["spacing_m"], rows_model["angle_deg"] % 180, 100 * rows_model["rows_share"]
                    )
                )
            else:
                self.log_cb("Crop rows: no clear rows found, so the zones work as before.")
        preview = self._create_output(preview_path, gdal.GDT_Float32, NODATA)
        levels = 1200  # votes are multiples of 1/24 (1/30 with half-mixture)
        hist = np.zeros((n, levels + 1), np.int64)
        pale_ds = (
            safe_gdal_open(cfg["pale_path"]) if cfg.get("pale_path") and os.path.isfile(cfg["pale_path"]) else None
        )
        pale_n = np.zeros(n, np.int64)
        plant_n = np.zeros(n, np.int64)
        for y in range(0, self.height, 512):
            h = min(512, self.height - y)
            v = vote.GetRasterBand(1).ReadAsArray(0, y, self.width, h)
            z = zones.GetRasterBand(1).ReadAsArray(0, y, self.width, h).astype(np.intp)
            valid = (v != NODATA) & np.isfinite(v) & (v >= 0) & (v <= 1)
            z = np.where(z == 255, 0, z)
            z = np.clip(z, 0, n - 1)
            if rows_model:
                v = np.where(
                    valid & (z > 0), np.clip(v + row_bonus(rows_model, y, h, self.width, zones=z), 0.0, 1.0), v
                ).astype(np.float32)
            preview.GetRasterBand(1).WriteArray(np.where(valid, v + 10.0 * z, NODATA).astype(np.float32), 0, y)
            q = np.rint(v[valid] * levels).astype(np.intp)
            hist += np.bincount(z[valid] * (levels + 1) + q, minlength=n * (levels + 1)).reshape(n, levels + 1)
            if pale_ds is not None:
                plant = valid & (v >= 0.25)
                p = pale_ds.GetRasterBand(1).ReadAsArray(0, y, self.width, h) == 1
                plant_n += np.bincount(z[plant], minlength=n)
                pale_n += np.bincount(z[plant & p], minlength=n)
            self.progress(10 + int(85 * (y + h) / self.height), "Preparing the crop preview")
        preview.FlushCache()
        preview = None
        zones = None
        values = np.arange(levels + 1) / levels
        thresholds = np.round(np.arange(0.15, 0.951, 0.01), 2)
        curves = []
        for k in range(n):
            total = hist[k].sum()
            above = [int(hist[k][values >= max(0, t - 0.05) - 1e-9].sum()) for t in thresholds]
            curves.append([(float(t), (100.0 * a / total if total else None)) for t, a in zip(thresholds, above)])
        names = [a.get("name") or "crop {}".format(i + 1) for i, a in enumerate(areas)]
        self.progress(100, "Crop areas ready")
        try:
            reference = float(cfg.get("threshold", 0.5))
        except (TypeError, ValueError):
            reference = 0.5
        return {
            "zone_suggested": [None] + zone_suggestions(curves[1:], reference),
            "row_fit": (
                {k: rows_model[k] for k in ("spacing_m", "angle_deg", "rows_share")} if rows_model else None
            ),
            "rows_path": rows_path,
            "zone_bare": bare_lut.tolist(),
            "pixel_m": pix_m,
            "zone_path": zone_path,
            "preview_path": preview_path,
            "zone_names": names,
            "zone_pixels": [int(hist[k].sum()) for k in range(n)],
            "zone_curves": curves,
            "zone_pale_pct": (
                [(float(100.0 * pale_n[k] / plant_n[k]) if plant_n[k] else None) for k in range(n)]
                if pale_ds is not None
                else None
            ),
        }

    def _fit_rows_on(self, vote, zones, crop_lut, pix_m):
        """fit_rows on the vote read at about 6 cm (averaged), within the crop zones."""
        f = max(1, int(round(0.06 / pix_m)))
        bx, by = max(1, self.width // f), max(1, self.height // f)
        v = vote.GetRasterBand(1).ReadAsArray(
            buf_xsize=bx, buf_ysize=by, resample_alg=gdal.GRIORA_Average
        ).astype(np.float64)
        v[(v == NODATA) | ~np.isfinite(v) | (v < 0) | (v > 1)] = np.nan
        z = zones.GetRasterBand(1).ReadAsArray(buf_xsize=bx, buf_ysize=by).astype(np.intp)
        z = np.clip(np.where(z == 255, 0, z), 0, crop_lut.size - 1)
        model = fit_rows(v, crop_lut[z], pix_m * self.width / float(bx))
        if model:
            model["_profiles"] = row_profiles(model, np.where(crop_lut[z], v, np.nan))
            model["fx"], model["fy"] = self.width / float(bx), self.height / float(by)  # full pixels per model pixel
        return model

    def write_run_record(self, cfg, result, out_dir):
        """Save what was run and chosen as ppe_run_record.json (the start of a data catalogue)."""
        try:
            record = {
                "plugin_version": PLUGIN_VERSION,
                "written": datetime.now().isoformat(timespec="seconds"),
                "source_mode": cfg.get("source_mode"),
                "source": cfg.get("stacked_path") or cfg.get("folder_path") or cfg.get("bands"),
                "field_info": cfg.get("field_info") or {},
                "suggestion": cfg.get("suggestion") or {},
                "final_threshold": result.get("threshold"),
                "canopy_pct": result.get("canopy_pct"),
                "crops": result.get("crops") or [],
                "rest_of_image_canopy_pct": result.get("rest_canopy_pct"),
                "chosen_layers": cfg.get("chosen_layers") or [],
                "mask_path": result.get("mask_path"),
                "pale_plant_pct": cfg.get("pale_plant_pct"),
                "pale_plant_path": cfg.get("pale_path") or "",
                "findings_at_threshold_pct": cfg.get("findings_shares") or {},
                "left_out_of_mask": list(result.get("left_out") or {}),
                "added_to_mask": list(result.get("added") or {}) if result.get("added_pixels") else [],
                "left_out_pct": result.get("left_out_pct"),
            }
            if self.template is not None:
                gt = self.template.GetGeoTransform()
                record["image"] = {
                    "width": self.width,
                    "height": self.height,
                    "pixel_size": [gt[1], abs(gt[5])],
                    "crs": (
                        osr.SpatialReference(wkt=self.template.GetProjection()).GetName()
                        if self.template.GetProjection()
                        else ""
                    ),
                }
            path = os.path.join(out_dir, "ppe_run_record.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, default=str)
            return path
        except Exception as err:
            self.log_cb("The run record could not be written: {}".format(err))
            return ""

    @staticmethod
    def _safe_filename(value):
        value = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value).strip()).strip("_").lower()
        return value or "band"

    def _check_mask_grid(self, mask):
        """The finalized mask on the source image's pixel grid (see aligned_mask); kept by this name for callers."""
        return self._align_mask(mask)

    def _align_mask(self, mask):
        """Return the finalized mask on the source image's pixel grid.

        4.16.1: the mask used to be refused whenever its CRS text differed from the image's. The text often
        differs although the CRS is the same: when the image keeps its CRS in a .aux.xml file, or has a local
        (engineering) or ESRI-style CRS, GDAL writes it into the mask's GeoTIFF keys and reads it back worded
        differently. Now a mask with the same size and pixel grid (to a thousandth of a pixel) is used as it is,
        whatever the CRS wording; a mask on a different grid is resampled onto the image's grid (nearest
        neighbour) when the two overlap. Only a mask that does not overlap the image is refused."""
        info = grid_match(mask, self.template)
        if info["crs_note"]:
            self.log_cb("Mask check: " + info["crs_note"])
        if info["same_grid"]:
            return mask
        self.log_cb("Mask check: " + info["grid_note"])
        if not info["overlaps"]:
            raise ValueError(
                "The finalized mask does not cover this image (it was probably made for another image). Run PPE "
                "on this image and finalize again, or choose the image the mask was made for on tab 1."
            )
        aligned = align_to_grid(mask, self.template, "/vsimem/ppe_aligned_mask_{}.vrt".format(id(self)))
        if aligned is None:
            raise ValueError("Finalized mask CRS or pixel grid does not match the source imagery.")
        self.log_cb(
            "The mask was resampled onto the image's pixel grid ({} x {} pixels, nearest neighbour) for this "
            "export.".format(self.width, self.height)
        )
        return aligned

    def export_plant_only(self, cfg):
        """Export original bands and/or all computable VIs with non-plant set to NoData."""
        started = time.time()
        self.progress(2, "Validating source imagery and finalized mask")
        self._resolve(cfg)
        mask = safe_gdal_open(cfg.get("mask_path", ""))
        if mask is None:
            raise ValueError("The finalized plant mask is missing or unreadable.")
        mask = self._align_mask(mask)
        export_root = os.path.abspath(os.path.expanduser(cfg["export_dir"]))
        os.makedirs(export_root, exist_ok=True)
        action = cfg.get("action", "export_all")
        do_bands = action in ("export_bands", "export_all")
        do_vis = action in ("export_vis", "export_all")
        outputs = {}
        raw_entries = []
        raw_metadata = {}
        if do_bands:
            raw_dir = os.path.join(export_root, "plant_only_bands")
            os.makedirs(raw_dir, exist_ok=True)
            if cfg.get("source_mode") == "stacked":
                source_path = cfg["stacked_path"]
                source = safe_gdal_open(source_path)
                canonical = {
                    band: name
                    for name, (path, band) in self.sources.items()
                    if os.path.abspath(path) == os.path.abspath(source_path)
                }
                wavelengths = (
                    dataset_wavelengths(source, cfg)
                    if cfg.get("ortho_type") == "hsi" or source.RasterCount > 15
                    else [None] * source.RasterCount
                )
                for index in range(1, source.RasterCount + 1):
                    description = source.GetRasterBand(index).GetDescription()
                    wavelength = wavelengths[index - 1] if index <= len(wavelengths) else None
                    if wavelength is not None:
                        name = "band_{:03d}_{:g}nm".format(index, wavelength)
                    else:
                        name = canonical.get(index) or description or "band_{:03d}".format(index)
                    raw_entries.append((self._safe_filename(name), source, index))
            else:
                for name, (path, index) in self.sources.items():
                    raw_entries.append((name, self.datasets[name], index))
            used = set()
            normalized = []
            for name, source, index in raw_entries:
                base = name
                suffix = 2
                while name in used:
                    name = "{}_{}".format(base, suffix)
                    suffix += 1
                used.add(name)
                path = os.path.join(raw_dir, "{}_plant_only.tif".format(name))
                out = self._create_output(path, gdal.GDT_Float32, NODATA)
                out.GetRasterBand(1).SetDescription(name)
                normalized.append((name, source, index, out, path))
                raw_metadata[name] = {
                    "source_band": index,
                    "source_description": source.GetRasterBand(index).GetDescription() or None,
                    "wavelength_nm": (
                        wavelengths[index - 1]
                        if cfg.get("source_mode") == "stacked" and index <= len(wavelengths)
                        else None
                    ),
                }
            raw_entries = normalized
        vi_entries = []
        if do_vis:
            vi_dir = os.path.join(export_root, "plant_only_vis")
            os.makedirs(vi_dir, exist_ok=True)
            available = [name for name, meta in VI_META.items() if all(band in self.sources for band in meta[0])]
            for name in available:
                path = os.path.join(vi_dir, "{}_plant_only.tif".format(name))
                out = self._create_output(path, gdal.GDT_Float32, NODATA)
                out.GetRasterBand(1).SetDescription(name)
                vi_entries.append((name, out, path))
        total_products = len(raw_entries) + len(vi_entries)
        if total_products == 0:
            raise ValueError("No requested plant-only products can be exported from the detected bands.")
        for y in range(0, self.height, 256):
            h = min(256, self.height - y)
            labels = mask.GetRasterBand(1).ReadAsArray(0, y, self.width, h)
            plant = labels == 1
            if do_bands:
                for _name, source, index, out, _path in raw_entries:
                    values = source.GetRasterBand(index).ReadAsArray(0, y, self.width, h).astype(np.float32)
                    source_nodata = source.GetRasterBand(index).GetNoDataValue()
                    good = plant & np.isfinite(values)
                    if source_nodata is not None:
                        good &= values != source_nodata
                    out.GetRasterBand(1).WriteArray(np.where(good, values, NODATA).astype(np.float32), 0, y)
            if do_vis:
                bands = self._read_bands(list(self.sources), y=y, h=h)
                valid = self._valid(bands)
                keep = plant & valid
                for name, out, _path in vi_entries:
                    values = compute_vi(name, bands)
                    out.GetRasterBand(1).WriteArray(
                        np.where(keep & np.isfinite(values), values, NODATA).astype(np.float32), 0, y
                    )
            self.progress(
                5 + int(92 * (y + h) / self.height), "Exporting {} plant-only GeoTIFFs".format(total_products)
            )
        for name, _source, _index, out, path in raw_entries:
            out.FlushCache()
            outputs["band:" + name] = path
        for name, out, path in vi_entries:
            out.FlushCache()
            outputs["vi:" + name] = path
        raw_entries = []
        vi_entries = []
        manifest = {
            "export_dir": export_root,
            "mask_path": cfg["mask_path"],
            "soil_encoding": "NoData ({})".format(NODATA),
            "raw_band_metadata": raw_metadata,
            "products": outputs,
            "export_count": len(outputs),
            "elapsed_seconds": time.time() - started,
        }
        manifest_path = os.path.join(export_root, "ppe_plant_only_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        manifest["manifest_path"] = manifest_path
        self.progress(100, "Plant-only GeoTIFF export complete")
        return manifest

    @staticmethod
    def _summary(values):
        """Statistics of the plant pixels of one plot (percentiles as R's default, type 7)."""
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out = {name: None for name in STAT_NAMES}
            out["pixel_count"] = 0
            return out
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        p = np.percentile(values, [0, 10, 25, 50, 75, 90, 100])
        return {
            "pixel_count": int(values.size),
            "mean": mean,
            "median": float(p[3]),
            "sd": sd,
            "cv_pct": 100.0 * sd / abs(mean) if abs(mean) > 1e-12 else None,
            "min": float(p[0]),
            "p10": float(p[1]),
            "q25": float(p[2]),
            "q75": float(p[4]),
            "p90": float(p[5]),
            "max": float(p[6]),
        }

    def _aoi_window(self, geometry):
        envelope = geometry.GetEnvelope()  # min x, max x, min y, max y
        inverse = gdal.InvGeoTransform(self.template.GetGeoTransform())
        corners = [
            gdal.ApplyGeoTransform(inverse, x, y)
            for x in (envelope[0], envelope[1])
            for y in (envelope[2], envelope[3])
        ]
        x0 = max(0, int(math.floor(min(point[0] for point in corners))))
        x1 = min(self.width, int(math.ceil(max(point[0] for point in corners))))
        y0 = max(0, int(math.floor(min(point[1] for point in corners))))
        y1 = min(self.height, int(math.ceil(max(point[1] for point in corners))))
        return x0, y0, max(0, x1 - x0), max(0, y1 - y0)

    def _rasterize_aoi(self, geometry, x, y, width, height):
        memory = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
        gt = self.template.GetGeoTransform()
        origin = gdal.ApplyGeoTransform(gt, x, y)
        memory.SetGeoTransform((origin[0], gt[1], gt[2], origin[1], gt[4], gt[5]))
        memory.SetProjection(self.template.GetProjection())
        wkt = self.template.GetProjection()
        spatial_ref = None
        if wkt:
            spatial_ref = osr.SpatialReference()
            spatial_ref.ImportFromWkt(wkt)
        vector = ogr.GetDriverByName("Memory").CreateDataSource("")
        layer = vector.CreateLayer("aoi", srs=spatial_ref, geom_type=geometry.GetGeometryType())
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetGeometry(geometry)
        layer.CreateFeature(feature)
        gdal.RasterizeLayer(memory, [1], layer, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
        return memory.GetRasterBand(1).ReadAsArray().astype(bool)

    def mask_other_image(self, cfg):
        """4.17.0: put the finalized mask on another image of the same field (e.g. a multispectral or thermal
        flight) and write that image's bands with soil set to NoData.

        The mask is resampled onto the other image's grid (reprojected when the CRS differs): nearest neighbour
        when the other image is as fine or finer; when it is coarser, a pixel counts as plant when at least
        cfg plant_share (default 0.5) of it is plant, and ppe_plant_fraction.tif holds that share (0-1) for
        every pixel, which suits thermal images. Writes into cfg export_dir/<other image name>_plant_only/."""
        started = time.time()
        self.progress(2, "Opening the other image and the finalized mask")
        other_path = cfg.get("other_path", "")
        other = safe_gdal_open(other_path)
        mask = safe_gdal_open(cfg.get("mask_path", ""))
        if mask is None:
            raise ValueError("The finalized plant mask is missing or unreadable.")
        info = grid_match(mask, other)
        if info["crs_note"]:
            self.log_cb("Mask vs other image: " + info["crs_note"])
        if not info["overlaps"]:
            raise ValueError("The finalized mask does not cover the other image: choose an image of the same field.")
        gt_m, gt_o = mask.GetGeoTransform(), other.GetGeoTransform()
        coarser = abs(gt_o[1]) > abs(gt_m[1]) * 1.5
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(other_path))[0]) or "image"
        out_dir = os.path.join(os.path.abspath(os.path.expanduser(cfg["export_dir"])), name + "_plant_only")
        os.makedirs(out_dir, exist_ok=True)
        w, h = other.RasterXSize, other.RasterYSize
        xs = [gt_o[0], gt_o[0] + gt_o[1] * w]
        ys = [gt_o[3], gt_o[3] + gt_o[5] * h]
        warp = dict(outputBounds=(min(xs), min(ys), max(xs), max(ys)), width=w, height=h, srcNodata=255,
                    dstNodata=-1, outputType=gdal.GDT_Float32, multithread=True)
        src_wkt, dst_wkt = mask.GetProjection(), other.GetProjection()
        if src_wkt and dst_wkt and not same_crs(src_wkt, dst_wkt):
            warp.update(srcSRS=src_wkt, dstSRS=dst_wkt)
        elif dst_wkt or src_wkt:
            warp.update(srcSRS=dst_wkt or src_wkt, dstSRS=dst_wkt or src_wkt)
        self.progress(10, "Putting the mask on the other image's pixels")
        share = float(cfg.get("plant_share", 0.5))
        fraction_path = ""
        tmp = "/vsimem/ppe_other_mask_{}.tif".format(id(self))
        if coarser:
            fraction_path = os.path.join(out_dir, "ppe_plant_fraction.tif")
            frac = gdal.Warp(fraction_path, mask, format="GTiff", resampleAlg="average",
                             creationOptions=FAST_TIFF, **warp)
            frac.GetRasterBand(1).SetDescription("plant fraction (0-1)")
            frac = None
            src = safe_gdal_open(fraction_path)
        else:
            src = gdal.Warp(tmp, mask, format="GTiff", resampleAlg="near", **warp)
        if src is None:
            raise ValueError("The mask could not be put on the other image's grid.")
        mask_out = os.path.join(out_dir, "ppe_plant_mask.tif")
        driver = gdal.GetDriverByName("GTiff")
        m_ds = driver.Create(mask_out, w, h, 1, gdal.GDT_Byte, options=FAST_TIFF)
        m_ds.SetGeoTransform(gt_o)
        m_ds.SetProjection(dst_wkt)
        m_ds.GetRasterBand(1).SetNoDataValue(255)
        bands = []
        for b in range(1, other.RasterCount + 1):
            band = other.GetRasterBand(b)
            label = band.GetDescription() or "band_{:02d}".format(b)
            path = os.path.join(out_dir, "{}_plant_only.tif".format(self._safe_filename(label)))
            ds = driver.Create(path, w, h, 1, gdal.GDT_Float32, options=FAST_TIFF)
            ds.SetGeoTransform(gt_o)
            ds.SetProjection(dst_wkt)
            ds.GetRasterBand(1).SetNoDataValue(NODATA)
            ds.GetRasterBand(1).SetDescription(label)
            bands.append((band, ds, path))
        plant_px = valid_px = 0
        step = 256
        for y in range(0, h, step):
            n = min(step, h - y)
            v = src.GetRasterBand(1).ReadAsArray(0, y, w, n).astype(np.float32)
            valid = v >= 0
            plant = valid & ((v >= share) if coarser else (v == 1))
            m_ds.GetRasterBand(1).WriteArray(np.where(valid, plant.astype(np.uint8), 255).astype(np.uint8), 0, y)
            plant_px += int(plant.sum())
            valid_px += int(valid.sum())
            for band, ds, _p in bands:
                values = band.ReadAsArray(0, y, w, n).astype(np.float32)
                nd = band.GetNoDataValue()
                good = plant & np.isfinite(values)
                if nd is not None:
                    good &= values != nd
                ds.GetRasterBand(1).WriteArray(np.where(good, values, NODATA).astype(np.float32), 0, y)
            self.progress(10 + int(85 * min(h, y + n) / h), "Writing plant-only bands of the other image")
        for _b, ds, _p in bands:
            ds.FlushCache()
        m_ds = None
        bands_out = [p for _b, _d, p in bands]
        bands = None
        src = None
        if not coarser:
            gdal.Unlink(tmp)
        result = {
            "other_path": other_path,
            "export_dir": out_dir,
            "mask_path": mask_out,
            "fraction_path": fraction_path,
            "bands": bands_out,
            "plant_pct": 100.0 * plant_px / valid_px if valid_px else 0.0,
            "resampled": "plant where at least {:.0%} of the pixel is plant".format(share) if coarser else "nearest",
            "elapsed_seconds": time.time() - started,
        }
        with open(os.path.join(out_dir, "ppe_other_image.json"), "w", encoding="utf-8") as handle:
            json.dump(dict(result, source_mask=cfg.get("mask_path")), handle, indent=2)
        self.log_cb(
            "Mask on {}: {} bands written, {:.1f} % plant ({}), in {}.".format(
                os.path.basename(other_path), len(bands_out), result["plant_pct"], result["resampled"], out_dir
            )
        )
        self.progress(100, "Plant-only bands of the other image written")
        return result

    def export_aoi_statistics(self, cfg):
        """Canopy cover and statistics of the plant pixels in each plot polygon, without resampling.

        Writes two CSV files into the export folder:
          ppe_plot_canopy.csv      one row per plot: plot pixels, plant pixels, canopy %, areas;
          ppe_plot_statistics.csv  one row per plot and variable (band or index): the plot's canopy
                                   columns, then pixel count, mean, median, SD, CV %, min, P10,
                                   Q25, Q75, P90 and max of the plant pixels.
        A pixel belongs to a plot when the polygon touches it.
        """
        started = time.time()
        self.progress(2, "Opening imagery, plant mask, and plot boundaries")
        self._resolve(cfg)
        mask = safe_gdal_open(cfg.get("mask_path", ""))
        if mask is None:
            raise ValueError("The finalized plant mask is missing or unreadable.")
        mask = self._align_mask(mask)
        vector, layer, info = open_plot_file(cfg.get("aoi_path", ""), cfg.get("aoi_layer") or None)
        if info["note"]:
            self.log_cb("Plot file: {}.".format(info["note"]))
        self.log_cb(
            "Plot layer '{}': {} polygons; CRS {}.".format(info["layer"], info["features"], info["crs_name"] or "none")
        )
        transform = _plot_transform(layer, self.template.GetProjection())
        if layer.GetSpatialRef() is None:
            self.log_cb("The plot file has no coordinate system; its coordinates are assumed to match the image.")
        pixel_area = _pixel_area_m2(self.template)
        zone_names = list(cfg.get("zone_names") or [])
        zone_t = list(cfg.get("zone_thresholds") or [])
        zones = safe_gdal_open(cfg.get("zone_path") or "") if zone_names else None
        if zones is not None and (zones.RasterXSize != self.width or zones.RasterYSize != self.height):
            zones = None
        pale = safe_gdal_open(cfg["pale_path"]) if cfg.get("pale_path") and os.path.isfile(cfg["pale_path"]) else None
        if pale is not None and (pale.RasterXSize != self.width or pale.RasterYSize != self.height):
            pale = None
        field_info = cfg.get("field_info") or {}
        info_columns = {
            key: field_info.get(key, "")
            for key in ("growth_stage", "planting_date", "flight_date", "irrigation", "weeds")
        }
        is_hsi = cfg.get("ortho_type") == "hsi" or (
            cfg.get("source_mode") == "stacked" and gdal.Open(cfg["stacked_path"]).RasterCount > 15
        )
        raw = []
        if cfg.get("source_mode") == "stacked":
            source = gdal.Open(cfg["stacked_path"])
            wavelengths = dataset_wavelengths(source, cfg) if is_hsi else [None] * source.RasterCount
            canonical = {
                band: name
                for name, (path, band) in self.sources.items()
                if os.path.abspath(path) == os.path.abspath(cfg["stacked_path"])
            }
            for index in range(1, source.RasterCount + 1):
                wavelength = wavelengths[index - 1] if index <= len(wavelengths) else None
                name = (
                    "band_{:03d}_{:g}nm".format(index, wavelength)
                    if wavelength is not None
                    else canonical.get(index)
                    or source.GetRasterBand(index).GetDescription()
                    or "band_{:03d}".format(index)
                )
                raw.append((self._safe_filename(name), source, index, wavelength))
        else:
            for name, (path, index) in self.sources.items():
                raw.append((name, self.datasets[name], index, None))
        vis = (
            [] if is_hsi else [name for name, meta in VI_META.items() if all(band in self.sources for band in meta[0])]
        )
        id_field = cfg.get("aoi_id_field") or ""
        rows = []
        canopy_rows = []
        total = max(1, info["features"])
        plots = 0
        outside = 0
        position = 0
        layer.ResetReading()
        for feature in layer:
            geometry = _plot_geometry(feature, transform)
            if geometry is None:
                continue
            position += 1
            plot_id = (
                feature.GetField(id_field) if id_field and feature.GetFieldIndex(id_field) >= 0 else feature.GetFID()
            )
            if isinstance(plot_id, float) and plot_id.is_integer():
                plot_id = int(plot_id)  # KML and GeoJSON often store 401 as 401.0
            base = {
                "plot_id": plot_id,
                "feature_id": feature.GetFID(),
                "crop": "",
                "threshold": cfg.get("threshold") if cfg.get("threshold") is not None else "",
                "plot_pixels": 0,
                "plant_pixels": 0,
                "canopy_pct": None,
                "plot_area_m2": None,
                "plant_area_m2": None,
            }
            x, y, width, height = self._aoi_window(geometry)
            if width < 1 or height < 1:
                outside += 1
                canopy_rows.append(base)
                self.log_cb("Plot {} lies outside the image.".format(plot_id))
                continue
            inside = self._rasterize_aoi(geometry, x, y, width, height)
            m = mask.GetRasterBand(1).ReadAsArray(x, y, width, height)
            valid = inside & ((m == 0) | (m == 1))
            keep = valid & (m == 1)
            if zones is not None:  # the crop area holding most of the plot
                z = zones.GetRasterBand(1).ReadAsArray(x, y, width, height)[inside]
                z = z[(z > 0) & (z <= len(zone_names))]
                if z.size:
                    k = int(np.bincount(z).argmax())
                    base["crop"] = zone_names[k - 1]
                    if k < len(zone_t):
                        base["threshold"] = zone_t[k]
            n_valid = int(valid.sum())
            n_plant = int(keep.sum())
            if pale is not None:  # what PPE found in the plot, whatever the threshold
                f = pale.GetRasterBand(1).ReadAsArray(x, y, width, height)
                for code, column in FINDING_COLUMNS.items():
                    base[column] = 100.0 * int(((f == code) & valid).sum()) / n_valid if n_valid else None
            base["left_out_of_mask"] = "; ".join(cfg.get("left_out") or [])
            base["added_to_mask"] = "; ".join(cfg.get("added") or [])
            base.update(
                plot_pixels=n_valid,
                plant_pixels=n_plant,
                canopy_pct=(100.0 * n_plant / n_valid if n_valid else None),
                plot_area_m2=(n_valid * pixel_area if pixel_area else None),
                plant_area_m2=(n_plant * pixel_area if pixel_area else None),
            )
            canopy_rows.append(base)
            plots += 1
            for name, source, index, wavelength in raw:
                values = source.GetRasterBand(index).ReadAsArray(x, y, width, height).astype(float)
                nodata = source.GetRasterBand(index).GetNoDataValue()
                good = keep & np.isfinite(values)
                if nodata is not None:
                    good &= values != nodata
                rows.append(
                    dict(
                        base,
                        variable=name,
                        variable_type="raw_band",
                        source_band=index,
                        wavelength_nm=wavelength,
                        **self._summary(values[good]),
                    )
                )
            if vis:
                bands = self._read_bands(list(self.sources), x=x, y=y, w=width, h=height)
                vi_keep = keep & self._valid(bands)
                for name in vis:
                    values = compute_vi(name, bands)
                    rows.append(
                        dict(
                            base,
                            variable=name,
                            variable_type="vegetation_index",
                            source_band=None,
                            wavelength_nm=None,
                            **self._summary(values[vi_keep & np.isfinite(values)]),
                        )
                    )
            self.progress(5 + int(90 * position / total), "Plot statistics: plot {} of {}".format(position, total))
        if not plots:
            raise ValueError(
                "None of the {} plots overlap the image. Check that the plot file belongs to this field and has the "
                "right coordinate system (for a Shapefile, its .prj file).".format(position)
            )
        export_root = os.path.abspath(os.path.expanduser(cfg["export_dir"]))
        os.makedirs(export_root, exist_ok=True)
        for row in canopy_rows:
            row.update(info_columns)
        canopy_fields = (
            (
                "plot_id",
                "feature_id",
                "crop",
                "threshold",
                "plot_pixels",
                "plant_pixels",
                "canopy_pct",
                "plot_area_m2",
                "plant_area_m2",
            )
            + (tuple(FINDING_COLUMNS.values()) if pale is not None else ())
            + ("left_out_of_mask", "added_to_mask")
            + tuple(info_columns)
        )
        canopy_path = os.path.join(export_root, "ppe_plot_canopy.csv")
        with open(canopy_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=canopy_fields)
            writer.writeheader()
            writer.writerows(canopy_rows)
        path = os.path.join(export_root, "ppe_plot_statistics.csv")
        fields = canopy_fields[:9] + ("variable", "variable_type", "source_band", "wavelength_nm") + STAT_NAMES
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        record = cfg.get("run_record") or ""
        if record and os.path.isfile(record):
            import shutil

            shutil.copyfile(record, os.path.join(export_root, "ppe_run_record.json"))
        if outside:
            self.log_cb(
                "{} of {} plots lie outside the image; they are listed in ppe_plot_canopy.csv with 0 pixels.".format(
                    outside, position
                )
            )
        self.progress(100, "Plot statistics export complete")
        return {
            "aoi_csv": path,
            "canopy_csv": canopy_path,
            "export_dir": export_root,
            "plot_count": plots,
            "plots_outside": outside,
            "row_count": len(rows),
            "elapsed_seconds": time.time() - started,
        }
