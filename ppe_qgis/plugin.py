"""Main QGIS plugin controller."""

import logging
import os
import threading

from contextlib import contextmanager

from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.core import Qgis, QgsProject

from .dock import PPEDockWidget
from .layer_utils import (
    set_preview_source,
    arrange_layers,
    set_layer_visible,
    load_result_layers,
    load_import_layer,
    read_curve,
    remove_previous_layers,
    replace_applied_mask,
    style_vote_threshold,
    style_zoned_preview,
    replace_preview_layer,
    validate_aligned,
    show_pale_plant,
    zoom_to_layer,
    ROLE_KEY,
)
from . import diagnostics
from .errors import friendly
from .process_runner import describe_error, PPEPreviewRunner, PPEProcessRunner
from .native_engine import clean_old_runs, load_batch_result

_LOG = logging.getLogger(__name__)


class PPEPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dock = None
        self.runner = PPEProcessRunner(iface.mainWindow())
        self.weed_runner = PPEProcessRunner(iface.mainWindow())  # 4.11.2: weeds after a run, in the background
        self._weeds_queued = None
        self.previewer = PPEPreviewRunner(iface.mainWindow())
        self.layers = {}
        self._removing = False  # True while PPE itself removes its layers
        self._project_hooked = False
        self._image_removed = False
        self.current_action = "run"
        self.preview_timer = QTimer(iface.mainWindow())
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(45)
        self.preview_timer.timeout.connect(self._refresh_preview)

    def initGui(self):  # noqa: N802 - QGIS plugin API
        icon_path = os.path.join(os.path.dirname(__file__), "icons", "ppe.svg")
        self.action = QAction(QIcon(icon_path), "Plant Pixel Extractor", self.iface.mainWindow())
        self.action.setObjectName("PPEOpenAction")
        self.action.setToolTip("Open Plant Pixel Extractor")
        self.action.triggered.connect(self.run)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToRasterMenu("Plant Pixel Extractor", self.action)
        diagnostics.install()  # 4.16.1: remember PPE's Python errors for the diagnostic log

    def unload(self):
        diagnostics.uninstall()
        if self.runner.is_running:
            self.runner.cancel()
        if self.action is not None:
            self.iface.removeToolBarIcon(self.action)
            self.iface.removePluginRasterMenu("Plant Pixel Extractor", self.action)
            self.action.deleteLater()
            self.action = None
        if self._project_hooked:
            try:
                QgsProject.instance().layersWillBeRemoved.disconnect(self._layers_will_be_removed)
                QgsProject.instance().layersRemoved.disconnect(self._layers_removed)
            except (TypeError, RuntimeError):
                pass
            self._project_hooked = False
        if self.dock is not None:
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
            self.dock = None

    def run(self):
        if self.dock is None:
            self._create_dock()
        self.dock.show()
        self.dock.raise_()

    def _create_dock(self):
        self.dock = PPEDockWidget(self.iface)
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.generate_requested.connect(self._start_generate)
        self.dock.apply_requested.connect(self._start_apply)
        self.dock.export_requested.connect(self._start_export)
        self.dock.count_requested.connect(self._start_goal_job)
        self.dock.training_requested.connect(self._start_goal_job)
        self.dock.labels_requested.connect(self._start_goal_job)
        self.dock.cancel_requested.connect(self.runner.cancel)
        self.dock.preview_requested.connect(self._start_preview)
        self.dock.reset_requested.connect(self._reset_layers)
        self.dock.restore_requested.connect(self._restore_result)
        self.dock.zones_requested.connect(self._start_zones)
        self.dock.zones_cleared.connect(self._zones_cleared)
        self.dock.pale_layer_toggled.connect(self._pale_layer_toggled)
        self.dock.crop_preview_changed.connect(self._tuning)
        self.dock.batch_run_requested.connect(self._start_batch)
        self.dock.batch_finalize_requested.connect(self._start_batch)
        self.dock.batch_open_requested.connect(self._open_batch_item)
        QgsProject.instance().layersWillBeRemoved.connect(self._layers_will_be_removed)
        QgsProject.instance().layersRemoved.connect(self._layers_removed)
        self._project_hooked = True
        self.previewer.ready.connect(self._preview_ready)
        self.previewer.failed.connect(self._preview_failed)
        self.dock.threshold_slider.valueChanged.connect(lambda _value: self._tuning())
        self.runner.progress.connect(self.dock.set_progress)
        self.runner.import_ready.connect(self._import_ready)
        self.runner.log.connect(self.dock.append_log)
        self.runner.succeeded.connect(self._job_succeeded)
        self.runner.failed.connect(self._job_failed)
        self.runner.running_changed.connect(self._runner_state_changed)
        self.weed_runner.log.connect(self.dock.append_log)
        self.weed_runner.succeeded.connect(self._weeds_ready)
        self.weed_runner.failed.connect(self._weeds_failed)
        self.weed_runner.running_changed.connect(self._weed_runner_changed)

    # ---- keeping the map and the panel in step -----------------------------------------
    @contextmanager
    def _own_changes(self):
        """Layer removals PPE makes itself are not the user deleting a layer."""
        self._removing = True
        try:
            yield
        finally:
            self._removing = False

    def _clear_ppe_layers(self, keep=()):
        self._removing = True
        try:
            remove_previous_layers(keep=keep)
        finally:
            self._removing = False

    def _reset_layers(self):
        """The image was changed or removed in the panel: take every PPE layer off the map."""
        self._clear_ppe_layers()
        self.layers = {}
        self.iface.mapCanvas().refresh()

    def _layer_ids(self):
        ids = {}
        for role, layer in list(self.layers.items()):
            try:
                if layer is not None:
                    ids[layer.id()] = role
            except RuntimeError:  # the layer object is already gone
                self.layers[role] = None
        return ids

    def _pale_layer_toggled(self, on):
        path = (self.dock.result or {}).get("pale_plant_path", "") if self.dock else ""
        with self._own_changes():
            layer = show_pale_plant(path, on, self.dock.finding_kinds())
        if on and layer is None:
            self.dock.pale_layer_removed()
        self.iface.mapCanvas().refresh()

    def _layers_will_be_removed(self, layer_ids):
        """Something removed layers from the project. When it was the user and it was a PPE
        layer, bring the panel in line with what is still on the map."""
        if self.dock is not None and not self._removing:
            # What PPE found is one layer per kind: the button follows only when the last one goes
            pale = [
                lyr.id()
                for lyr in QgsProject.instance().mapLayers().values()
                if lyr.customProperty(ROLE_KEY, "") == "pale"
            ]
            if pale and all(i in layer_ids for i in pale):
                self.dock.pale_layer_removed()
        if self._removing or self.dock is None:
            return
        known = self._layer_ids()
        removed = {known[i] for i in layer_ids if i in known}
        if not removed:
            return
        for role in removed:
            self.layers[role] = None
        if "rgb" in removed:
            if self.runner.is_running:
                self.runner.cancel()
            # The image is gone: its results go with it, and the panel forgets the file. That is
            # done in _layers_removed, once QGIS has finished removing the layer.
            self._image_removed = True
        elif "votes" in removed:
            self.dock.mask_layers_removed(True)

    def _layers_removed(self, _layer_ids):
        if not self._removing:
            with self._own_changes():
                arrange_layers()  # e.g. the What PPE found group once its last kind is deleted
        if self._image_removed and not self._removing:
            self._image_removed = False
            self._image_layer_gone()

    def _image_layer_gone(self):
        self._reset_layers()
        self.dock.image_layer_removed()
        self._message("The PPE image was removed from the map, so PPE was reset.", Qgis.MessageLevel.Info)

    def _start_preview(self, config):
        """The user has just chosen an image: find its bands and show it, before any analysis."""
        if self.runner.is_running:
            return
        self.previewer.request(config)

    def _preview_ready(self, result):
        if self.runner.is_running or self.dock is None:
            return
        if result.get("preview_key") and result.get("preview_key") != self.dock._preview_key:
            return  # the image was changed or removed while this one was being read
        self._clear_ppe_layers()  # a new image: masks and votes of the previous one no longer apply
        self.layers = {}
        with self._own_changes():
            layer = load_import_layer(self.iface, result)
        if layer is None:
            self.dock.set_preview_failed("QGIS could not draw this image.")
            return
        self.layers["rgb"] = layer
        self.dock.set_preview(result)

    def _preview_failed(self, message):
        if self.dock is not None:
            self.dock.set_preview_failed(message)

    def _start_generate(self, config):
        self.current_action = "run"
        config = dict(config, weeds="background")  # weeds are found after the run (see _start_weeds)
        previous = (self.dock.result or {}).get("run_dir") if self.dock is not None else None
        if previous and "reuse_from" not in config:
            config["reuse_from"] = previous  # 4.15.0: the engine reuses its display image if it is the same image
        self._clean_cache(config.get("work_dir"))
        self._clear_ppe_layers(
            keep=("rgb", "plots", "crops")
        )  # image, plot and crop outlines stay on the map while PPE works
        self.layers = {"rgb": self.layers.get("rgb")} if self.layers.get("rgb") is not None else {}
        self.dock.log_view.clear()
        self.dock.set_running(True, "run")
        self._start_process(config)

    def _clean_cache(self, work_dir):
        """4.15.0: remove old run folders from the working cache in the background (keeps the last few, the result
        on screen, the one undo brings back and any folder a map layer still reads)."""
        if not work_dir:
            return
        protect = set()
        result = (self.dock.result or {}) if self.dock is not None else {}
        undo = getattr(self.dock, "_one_threshold_result", None) or {}
        for r in (result, undo):
            if r.get("run_dir"):
                protect.add(r["run_dir"])
        root = os.path.normcase(os.path.abspath(work_dir))
        for layer in QgsProject.instance().mapLayers().values():
            try:
                path = os.path.normcase(os.path.abspath(layer.source().split("|")[0]))
            except (RuntimeError, ValueError, TypeError):
                _LOG.debug("PPE: a layer without a file path", exc_info=True)
                path = ""
            if path and path.startswith(root + os.sep):
                rel = os.path.relpath(path, root).split(os.sep)[0]
                protect.add(os.path.join(work_dir, rel))

        def work():
            try:
                removed, freed = clean_old_runs(work_dir, protect=protect)
                if removed:
                    _LOG.info("PPE: removed %d old runs from the cache (%.0f MB)", removed, freed)
            except Exception:
                _LOG.debug("PPE: cache clean-up failed", exc_info=True)

        threading.Thread(target=work, name="ppe-cache-clean", daemon=True).start()

    def _start_zones(self, config):
        """Prepare the crop areas in the background (crop raster, preview raster, per-crop curves)."""
        if self.runner.is_running:
            QTimer.singleShot(400, lambda: self._start_zones(config))
            return
        self.current_action = "zones"
        self.dock.set_running(True, "zones")
        self._start_process(config)

    def _zones_cleared(self):
        """Every crop outline was removed: the preview shows the plain vote again."""
        vote = (self.dock.result or {}).get("vote_path")
        if vote and self.layers.get("votes") is not None:
            with self._own_changes():
                replace_preview_layer(vote, self.layers)
            self._refresh_preview()

    def _start_batch(self, config):
        """Run every image of a folder, or write every mask of a batch, in the background."""
        if self.runner.is_running:
            return
        self.current_action = config.get("action", "batch_run")
        self.dock.log_view.clear()
        self.dock.set_running(True, self.current_action)
        self._start_process(config)

    def _open_batch_item(self, payload):
        """Show one finished image of a batch for review, exactly as after its own run."""
        if self.runner.is_running or self.dock is None:
            return
        entry = payload.get("entry") or {}
        try:
            result = load_batch_result(entry["result_path"])
        except (OSError, KeyError, ValueError) as exc:
            self._message(
                "Could not open {}: {}".format(entry.get("name", "this image"), exc), Qgis.MessageLevel.Warning
            )
            return
        if not os.path.isfile(result.get("vote_path", "")):
            self._message(
                "The vote raster of {} is missing (was the working folder cleared?). Run the batch again.".format(
                    entry.get("name")
                ),
                Qgis.MessageLevel.Warning,
            )
            return
        aligned, detail = validate_aligned([result.get("rgb_path"), result.get("vote_path")])
        if not aligned:
            self._message(
                "{}: image and vote raster do not line up ({}).".format(entry.get("name"), detail),
                Qgis.MessageLevel.Warning,
            )
            return
        self.current_action = "run"
        curve = read_curve(result.get("curve_path"))
        with self._own_changes():
            self.layers = load_result_layers(self.iface, result, float(result.get("threshold", 0.5)))
        if self.layers.get("votes") is None:
            self._message(
                "QGIS could not load the vote raster of {}.".format(entry.get("name")), Qgis.MessageLevel.Warning
            )
            return
        rgb = self.layers.get("rgb")
        if rgb is not None and rgb.crs().isValid() and QgsProject.instance().crs() != rgb.crs():
            QgsProject.instance().setCrs(
                rgb.crs()
            )  # batch images may come from different UTM zones: show each in its own
            QTimer.singleShot(0, lambda layer=rgb: zoom_to_layer(self.iface, layer))
        self.dock.set_results(result, curve)
        self.dock.batch_opened(entry, payload.get("choice"))
        self._refresh_preview()  # the user stays on the tab they opened it from (tab 6 or tab 3)

    def _same_image(self, result):
        """True when this result is of the image already on the map (a rerun: zones, undo, new settings)."""
        key = tuple(result.get("rgb_sources") or ()) or (result.get("rgb_path"),)
        same = key == getattr(self, "_view_image", None)
        self._view_image = key
        return same

    def _zoom_later(self, keep_view):
        """Zoom again once QGIS has settled the new layers (the first zoom can land before the map's
        coordinate system is set), so a finished mask is always on screen without zooming by hand."""
        layer = self.layers.get("votes") or self.layers.get("rgb")
        if layer is None:
            return
        layer_id = layer.id()

        def go():
            live = QgsProject.instance().mapLayer(layer_id)
            if live is not None:
                zoom_to_layer(self.iface, live, keep_view=keep_view)

        QTimer.singleShot(150, go)
        self._refresh_map_later()

    def _refresh_map_later(self):
        """4.17.0: redraw PPE's layers shortly after they change, twice (QGIS can draw a new layer before its file
        or overviews are complete, and then shows nothing until the map is moved)."""

        def redraw():
            try:
                for layer in list(self.layers.values()):
                    if layer is not None and layer.isValid():
                        layer.triggerRepaint()
                self.iface.mapCanvas().refreshAllLayers()
            except (AttributeError, RuntimeError):
                pass

        QTimer.singleShot(400, redraw)
        QTimer.singleShot(1500, redraw)

    def _restore_result(self, result):
        """4.14.1: show an earlier result of this image again (undo zones) without running PPE."""
        aligned, _detail = validate_aligned([result.get("rgb_path"), result.get("vote_path")])
        if not aligned:
            self.dock.restore_failed()
            return
        self.current_action = "run"
        curve = read_curve(result.get("curve_path"))
        with self._own_changes():
            self.layers = load_result_layers(self.iface, result, float(result.get("threshold", 0.5)), keep_view=True)
        if self.layers.get("votes") is None:
            self.dock.restore_failed()
            return
        self._zoom_later(True)
        self.dock.set_results(result, curve)
        self._refresh_preview()
        self._message("Zones undone: back to one threshold.", Qgis.MessageLevel.Info)

    def _start_apply(self, config):
        self.current_action = "apply"
        self.dock.set_running(True, "apply")
        self._start_process(config)

    def _start_export(self, config):
        self.current_action = config.get("action", "export_all")
        self.dock.set_running(True, self.current_action)
        self._start_process(config)

    def _start_goal_job(self, config):
        """Plant count or training data (4.3 goals): run in the background like an export."""
        cfg = self.dock.build_config("run")
        cfg.update(config)
        self.current_action = config["action"]
        self.dock.set_running(True, self.current_action)
        self._start_process(cfg)

    def _start_process(self, config):
        try:
            self.runner.start(config)
        except Exception as exc:
            # e.g. the output folder cannot be written (no permission, disconnected drive)
            self.dock.set_running(False, self.current_action)
            self._job_failed(describe_error(exc, config.get("action")))

    def _runner_state_changed(self, running):
        if self.dock is not None:
            self.dock.set_running(running, self.current_action)
            if not running and getattr(self.dock, "chain_ready", False):
                self.dock.chain_ready = False
                QTimer.singleShot(0, self._chain_step)

    def _chain_step(self):
        """4.16.1 Quick count: start the next step once the last one has finished."""
        d = self.dock
        chain = list(getattr(d, "chain", None) or []) if d is not None else []
        if not chain:
            return
        step = chain.pop(0)
        d.chain = chain
        if step == "apply":
            d.append_log("Quick count: finalizing the mask at the suggested threshold {:.2f}.".format(d.threshold()))
            d._emit_apply()
        elif step == "count":
            d.show_tab("count")
            d._emit_count(False)

    def _job_succeeded(self, result):
        if self.dock is not None and getattr(self.dock, "chain", None):
            if self.current_action in ("run", "apply"):
                self.dock.chain_ready = True  # the next step starts when this job's thread has ended
            else:
                self.dock.chain = []
        if self.current_action == "batch_run":
            self.dock.set_batch(result)
            done = sum(1 for e in result.get("items", []) if e.get("status") == "done")
            n = len(result.get("items", []))
            check = sum(1 for e in result.get("items", []) if e.get("warnings"))
            self._message(
                "Batch done: {} of {} images{}. Review them on the Batch tab.".format(
                    done, n, "; {} to check first".format(check) if check else ""
                ),
                Qgis.MessageLevel.Success if done == n else Qgis.MessageLevel.Warning,
            )
            return
        if self.current_action == "batch_finalize":
            self.dock.set_batch_finalized(result)
            self._message(
                "Batch masks written: {} images. Summary: {}".format(
                    len(result.get("rows", [])), result.get("summary_csv", "")
                ),
                Qgis.MessageLevel.Success,
            )
            return
        if self.current_action == "count":
            self.dock.set_counted(result)
            if result.get("points_path"):
                try:
                    from .layer_utils import show_plant_points

                    with self._own_changes():
                        if show_plant_points(result["points_path"]) is not None:
                            self.dock.plants_shown()
                except Exception as exc:
                    self.dock.append_log("Could not show the plant points: {}".format(exc))
            self._message("Counted {} plants.".format(result.get("plants", 0)), Qgis.MessageLevel.Success)
            return
        if self.current_action == "labels_create":
            self.dock.set_labels_created(result)
            try:
                from .layer_utils import show_label_points

                with self._own_changes():
                    if show_label_points(result["points_path"]) is not None:
                        self.dock.labels_shown()
                    self.dock.show_buffers()  # filled buffers, following the slider
            except Exception as exc:
                self.dock.append_log("Could not show the label points: {}".format(exc))
            self._message(
                "Label points: {} plant and {} soil. Check them on the map.".format(
                    result.get("plant_points", 0), result.get("soil_points", 0)
                ),
                Qgis.MessageLevel.Success,
            )
            return
        if self.current_action == "labels_buffers":
            with self._own_changes():
                self.dock.set_buffers_shown(result)
            return
        if self.current_action == "labels_write":
            self.dock.set_labels_written(result)
            # the exported buffers are the ones already on the map (the slider's layer stays)
            self._message(
                "Labels written: {:,} plant and {:,} soil pixels.".format(
                    result.get("plant_pixels", 0), result.get("soil_pixels", 0)
                ),
                Qgis.MessageLevel.Success,
            )
            return
        if self.current_action == "training":
            self.dock.set_training_done(result)
            self._message(
                "Training data: {} tiles in {}".format(len(result.get("tiles", [])), result.get("output_dir", "")),
                Qgis.MessageLevel.Success,
            )
            return
        if self.current_action.startswith("export"):
            self.dock.set_exported(result)
            message = (
                "AOI plot statistics export complete."
                if result.get("aoi_csv")
                else "The mask is on the other image: plant-only bands written."
                if result.get("other_path")
                else "Plant-only GeoTIFF export complete."
            )
            self._message(message, Qgis.MessageLevel.Success)
            return
        if self.current_action == "zones":
            with self._own_changes():
                replace_preview_layer(result.get("preview_path"), self.layers)
            self.dock.set_running(False, "zones")
            self.dock.set_zones(result)
            self._refresh_preview()
            return
        if self.current_action == "apply":
            aligned, detail = validate_aligned([self.dock.result.get("vote_path"), result.get("mask_qgis_path")])
            if not aligned:
                self._job_failed("Exported mask alignment check failed: {}".format(detail))
                return
            with self._own_changes():
                replace_applied_mask(result, self.layers)
                # One magenta layer at a time: the finalized mask is shown and the live preview (same
                # colour) steps aside until a slider moves or a finding kind is ticked.
                set_layer_visible(self.layers.get("votes"), False)
            self.dock.set_applied(result)
            self._refresh_map_later()  # 4.17.0: the finalized mask shows at once, without zooming
            if self.dock.batch and self.dock.batch.get("open"):
                self.dock.batch_mask_written(result)  # a batch image: stay where the user is
            else:
                self.dock.tabs.setCurrentIndex(3)
            self._message(
                "Native PPE mask exported and loaded."
                + (" Left out: {}.".format(", ".join(result["left_out"])) if result.get("left_out") else ""),
                Qgis.MessageLevel.Success,
            )
            return

        aligned, detail = validate_aligned([result.get("rgb_path"), result.get("vote_path")])
        if not aligned:
            self._job_failed("RGB and vote-raster alignment check failed: {}".format(detail))
            return
        self.dock.append_log(
            "Alignment verified: RGB and vote raster have identical CRS, extent, dimensions, origin, rotation, and"
            " pixel size."
        )
        curve = read_curve(result.get("curve_path"))
        same = self._same_image(result)
        with self._own_changes():
            self.layers = load_result_layers(self.iface, result, float(result.get("threshold", 0.5)), keep_view=same)
        if self.layers.get("votes") is None:
            self._job_failed("PPE completed, but QGIS could not load the vote-fraction raster.")
            return
        self._zoom_later(same)
        self.dock.set_results(result, curve)
        self.dock.tabs.setCurrentIndex(2)
        self._start_weeds(result)  # weeds (when pending) and map overviews, in the background
        if not result.get("true_rgb", False):
            bands = result.get("source_bands", [])
            missing = [name for name in ("red", "green", "blue") if name not in bands]
            self._message(
                "True colour is not possible ({} missing). The image is shown as {}.".format(
                    ", ".join(missing) if missing else "red, green or blue", result.get("display_mode", "a single band")
                ),
                Qgis.MessageLevel.Info,
            )
        checks = []
        if result.get("one_class_warning") == "soil":
            checks.append("the image looks like bare soil only")
        elif result.get("one_class_warning") == "plant":
            checks.append("the image looks like closed canopy only")
        if result.get("weak_green_warning"):
            checks.append("plants are barely greener than soil")
        if result.get("weak_split_warning"):
            checks.append(
                "plants and ground do not separate clearly (separation {:.2f})".format(
                    float(result.get("split_separability", 0.0))
                )
            )
        if checks:
            self.iface.messageBar().pushMessage(
                "Plant Pixel Extractor",
                "Mask generated, but check it closely: {}.".format("; ".join(checks)),
                level=Qgis.MessageLevel.Warning,
                duration=0,
            )
        else:
            self._message("PPE mask generated. Review the live threshold preview.", Qgis.MessageLevel.Success)

    # ---- weeds of What PPE found, in the background (4.11.2) ----------------------------------
    def _start_weeds(self, result):
        cfg = {
            "action": "weeds",
            "run_dir": os.path.dirname(result["vote_path"]),
            "vote_path": result["vote_path"],
            "findings_path": result["findings_path"],
            "rgb_path": result.get("rgb_path", ""),
            "weeds": bool((result.get("weeds") or {}).get("pending")),
            "threshold": (result.get("weeds") or {}).get("threshold", result.get("threshold", 0.5)),
            "output_dir": result.get("output_dir") or os.path.dirname(os.path.dirname(result["vote_path"])),
        }
        if self.weed_runner.is_running:  # an older image's weeds are still running: this one goes next
            self.weed_runner.cancel()
            self._weeds_queued = cfg
            return
        try:
            self.weed_runner.start(cfg)
        except Exception as exc:
            self._weeds_failed(str(exc))

    def _weed_runner_changed(self, running):
        if not running and self._weeds_queued is not None:
            cfg, self._weeds_queued = self._weeds_queued, None
            self.weed_runner.start(cfg)

    def _weeds_ready(self, result):
        r = (self.dock.result or {}) if self.dock else {}
        if not r.get("vote_path") or os.path.dirname(r["vote_path"]) != result.get("run_dir"):
            return  # the weeds of an image that is no longer on the panel
        for key in ("votes", "rgb"):  # the new overviews (.ovr) are read from now on
            layer = self.layers.get(key)
            try:
                if layer is not None and layer.isValid():
                    layer.dataProvider().reloadData()
                    layer.triggerRepaint()
            except (AttributeError, RuntimeError):
                pass
        if result.get("weeds") is None:
            return  # overviews only (no weeds were looked for)
        self.dock.set_weeds(result)
        w = result.get("weeds") or {}
        if w.get("rows_found") and (w.get("between") or w.get("in_row")):  # 4.12.1: say so even off the Review tab
            self._message(
                "Weeds found: {} between and {} inside the crop rows. See What PPE found.".format(
                    w.get("between", 0), w.get("in_row", 0)
                ),
                Qgis.MessageLevel.Info,
            )
        self._refresh_preview()
        if self.dock.pale_shown():  # What PPE found layers on the map: show them from the new file
            self._pale_layer_toggled(True)

    def _weeds_failed(self, message):
        if self.dock is not None:
            self.dock.set_weeds({"weeds": {"note": "weeds not checked ({})".format(str(message).splitlines()[0])}})

    def _import_ready(self, result):
        if str(self.current_action).startswith("batch"):
            return  # a batch does not put every image on the map while it runs
        with self._own_changes():
            rgb = load_import_layer(self.iface, result)
        if rgb is None:
            self.dock.append_log("QGIS could not open the imported imagery source.")
            self._message("Import succeeded, but QGIS could not display the imagery.", Qgis.MessageLevel.Warning)
            return
        self.layers["rgb"] = rgb
        bands = result.get("rgb_bands", [])
        display = result.get("display_mode") or ("true colour" if result.get("true_rgb", False) else "single band")
        self.dock.append_log(
            "Image displayed as {} ({}); {} vegetation indices are available.".format(
                display, ", ".join(bands), len(result.get("available_vis", []))
            )
        )

    def _job_failed(self, message):
        if self.dock is not None:
            self.dock.chain, self.dock.chain_ready = [], False  # a failed step ends a Quick count
        message = (
            friendly(message) or "PPE stopped without an error message; the Log box on the Run tab has the details."
        )
        if self.dock is not None:
            self.dock.set_running(False, self.current_action)
            self.dock.show_error(message)
        self._message(message, Qgis.MessageLevel.Critical)

    def _tuning(self):
        """A slider moved or a finding kind was ticked: the live preview is what the user is now
        looking at, so it is shown and redrawn, and the finalized mask (drawn in the same colour)
        is switched off until Finalize is pressed again. It stays in the Layers panel."""
        with self._own_changes():
            set_layer_visible(self.layers.get("votes"), True)
            set_layer_visible(self.layers.get("mask"), False)
        self.preview_timer.start()

    def _refresh_preview(self):
        if self.dock is None:
            return
        votes = self.layers.get("votes")
        if votes is None:
            return
        # left-out finding kinds drop out of the live preview too, at every threshold
        r = self.dock.result or {}
        set_preview_source(
            votes,
            None,
            r.get("findings_path", ""),
            self.dock.clip_codes(),
            self.dock.add_codes(),
            (r.get("sparse_spots") or {}).get("vote_from"),
        )
        if self.dock.zone_info:
            style_zoned_preview(votes, self.dock.zone_thresholds(), self.dock.zone_names())
        else:
            style_vote_threshold(votes, self.dock.threshold())
        self.iface.mapCanvas().refresh()

    def _message(self, message, level):
        self.iface.messageBar().pushMessage("Plant Pixel Extractor", message, level=level, duration=6)
