# widget.py
# Author = Jasmina Redzovic and Kathiravan Ezhilan

import os
import time
import napari
import numpy as np

from napari.layers import Labels
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QRadioButton, QListWidget, QLabel,
    QPushButton, QSpinBox, QDoubleSpinBox, QComboBox,
    QMessageBox, QFileDialog, QFrame, QCheckBox, QScrollArea
)
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeyEvent

# <-- NEW: use your helper modules instead of doing everything here
try:
    from .segmentation import (
        watershed_from_scores,
        relabel_connected_components,
        split_single_label_watershed,
        clean_z_range,
    )
    from .label_ops import split_selected_labels_cc, merge_labels
    from .io_mrc import load_mrc_voxel_size, load_score_volume, save_segmentation
except ImportError:
    from segmentation import (
        watershed_from_scores,
        relabel_connected_components,
        split_single_label_watershed,
        clean_z_range,
    )
    from label_ops import split_selected_labels_cc, merge_labels
    from io_mrc import load_mrc_voxel_size, load_score_volume, save_segmentation


class LabelPickerWidget(QWidget):
    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.label_layer: Labels | None = None
        self.selected_labels: list[int] = []
        self._undo_stack: list[np.ndarray] = []
        self.score_path: str | None = None
        self.score_voxel_size: float | None = None

        layout = QVBoxLayout()
        self.setLayout(layout)

        # ---------------- Watershed Segmentation Section ----------------
        self._add_section_header(layout, "Watershed Segmentation")

        self.browse_score_btn = QPushButton("Browse Score Volume…")
        self.browse_score_btn.clicked.connect(self._browse_score_volume)
        layout.addWidget(self.browse_score_btn)

        self.load_score_checkbox = QCheckBox("Load score volume into viewer")
        self.load_score_checkbox.setChecked(True)
        layout.addWidget(self.load_score_checkbox)

        layout.addWidget(QLabel("Seed Threshold (absolute):"))
        self.seed_threshold_input = QDoubleSpinBox()
        self.seed_threshold_input.setMinimum(0.0)
        self.seed_threshold_input.setSingleStep(0.1)
        self.seed_threshold_input.setValue(2.0)
        layout.addWidget(self.seed_threshold_input)

        self.run_watershed_btn = QPushButton("Run Watershed")
        self.run_watershed_btn.clicked.connect(self._run_watershed_segmentation)
        layout.addWidget(self.run_watershed_btn)

        self._add_separator(layout)

        # ---------------- Z-Axis Cleaning Section ----------------
        self._add_section_header(layout, "Z-Axis Cleaning")

        self.z_start = QSpinBox()
        self.z_stop = QSpinBox()
        self.z_start.setPrefix("Start Z: ")
        self.z_stop.setPrefix("Stop Z: ")
        self.z_start.setMinimum(0)
        self.z_stop.setMinimum(0)
        self.z_start.setMaximum(10000)
        self.z_stop.setMaximum(10000)
        layout.addWidget(self.z_start)
        layout.addWidget(self.z_stop)

        self.clean_btn = QPushButton("Clean Z Range")
        self.clean_btn.clicked.connect(self._clean_z_range)
        layout.addWidget(self.clean_btn)

        self._add_separator(layout)

        # ---------------- Connected Components Section ----------------
        self._add_section_header(layout, "Connected Components")

        self.cc_new_layer_checkbox = QCheckBox("Create New Layer")
        self.cc_new_layer_checkbox.setChecked(True)
        layout.addWidget(self.cc_new_layer_checkbox)

        self.cc_btn = QPushButton("Run Connected Components")
        self.cc_btn.clicked.connect(self._run_connected_components)
        layout.addWidget(self.cc_btn)

        self._add_separator(layout)

        # ---------------- Label Selector Section ----------------
        self._add_section_header(layout, "Label Selector")

        self.toggle_btn = QRadioButton("Label Selector Mode")
        self.toggle_btn.toggled.connect(self._toggle_label_selector)
        layout.addWidget(self.toggle_btn)

        layout.addWidget(QLabel("Picked Labels:"))
        self.label_list = QListWidget()
        self.label_list.setSelectionMode(self.label_list.MultiSelection)
        layout.addWidget(self.label_list)

        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.clicked.connect(self._remove_selected_labels)
        layout.addWidget(self.remove_btn)

        layout.addWidget(QLabel("Merge picked labels into:"))
        self.merge_input = QSpinBox()
        self.merge_input.setMinimum(0)
        self.merge_input.setMaximum(500)
        self.merge_input.setValue(0)
        layout.addWidget(self.merge_input)

        self.merge_btn = QPushButton("Merge Labels")
        self.merge_btn.clicked.connect(self._merge_labels)
        layout.addWidget(self.merge_btn)

        self.split_btn = QPushButton("Split Selected Label (CC)")
        self.split_btn.clicked.connect(self._split_selected_label)
        layout.addWidget(self.split_btn)

        layout.addWidget(QLabel("Selected-label watershed seed threshold (absolute):"))
        self.selected_label_seed_threshold_input = QDoubleSpinBox()
        self.selected_label_seed_threshold_input.setDecimals(2)
        self.selected_label_seed_threshold_input.setMinimum(0.0)
        self.selected_label_seed_threshold_input.setSingleStep(0.1)
        self.selected_label_seed_threshold_input.setValue(1.5)
        layout.addWidget(self.selected_label_seed_threshold_input)

        self.split_watershed_btn = QPushButton("Split Selected Label (Watershed)")
        self.split_watershed_btn.clicked.connect(self._split_selected_label_watershed)
        layout.addWidget(self.split_watershed_btn)

        # hook custom key events on the list
        self.label_list.keyPressEvent = self._key_press_event_override
        self.setFocusPolicy(Qt.StrongFocus)

        self._add_separator(layout)

        # ---------------- Save Segmentation Section ----------------
        self._add_section_header(layout, "Save Segmentation")

        layout.addWidget(QLabel("Select Label Layer"))
        self.layer_selector = QComboBox()
        layout.addWidget(self.layer_selector)

        self._update_layer_selector()
        viewer.layers.events.inserted.connect(self._update_layer_selector)
        viewer.layers.events.removed.connect(self._update_layer_selector)

        layout.addWidget(QLabel("Voxel Size from Score Volume"))
        self.voxel_size_label = QLabel("No score volume selected")
        layout.addWidget(self.voxel_size_label)

        self.save_btn = QPushButton("Save Segmentation…")
        self.save_btn.clicked.connect(self._save_segmentation)
        layout.addWidget(self.save_btn)

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------
    def _add_section_header(self, layout, title: str):
        header = QLabel(title)
        header.setStyleSheet("font-weight: bold; font-size: 14pt;")
        layout.addWidget(header)

    def _add_separator(self, layout):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("""
            background-color: gray;
            max-height: 1px;
            margin-top: 10px;
            margin-bottom: 10px;
        """)
        layout.addWidget(line)

    # ------------------------------------------------------------------
    # Watershed + score volume
    # ------------------------------------------------------------------
    def _browse_score_volume(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Score Volume",
            "",
            "MRC Files (*.mrc)"
        )
        if file_path:
            self.score_path = file_path.strip('"').strip("'")
            try:
                self.score_voxel_size = load_mrc_voxel_size(self.score_path)
            except Exception:
                self.score_voxel_size = None
            self._update_voxel_size_label()

    def _run_watershed_segmentation(self):
        if not self.score_path or not os.path.isfile(self.score_path):
            QMessageBox.warning(
                self,
                "Missing Score Volume",
                "Please select a valid score volume file (.mrc).",
            )
            return

        try:
            scores = load_score_volume(self.score_path)
            if scores.ndim != 3:
                QMessageBox.warning(self, "Invalid Data", "Watershed requires a 3D score volume.")
                return

            if self.load_score_checkbox.isChecked():
                self.viewer.add_image(scores, name=os.path.basename(self.score_path))

            threshold = self.seed_threshold_input.value()
            start_time = time.time()
            connected = watershed_from_scores(scores, threshold)
            elapsed = time.time() - start_time
            print(f"Watershed segmentation completed in {elapsed:.2f} seconds.")

            base_name = os.path.splitext(os.path.basename(self.score_path))[0]
            self.viewer.add_labels(connected, name=f"{base_name}_watershed")

        except Exception as e:
            QMessageBox.critical(self, "Watershed Error", f"An error occurred:\n{e}")

    # ------------------------------------------------------------------
    # Connected components
    # ------------------------------------------------------------------
    def _run_connected_components(self):
        self.label_layer = self.viewer.layers.selection.active
        if not self.label_layer:
            QMessageBox.warning(self, "No label layer", "Please select a label layer first.")
            return

        data = self.label_layer.data
        try:
            result = relabel_connected_components(data, connectivity=1)
        except Exception as e:
            QMessageBox.critical(self, "Connected Components Error", f"An error occurred:\n{e}")
            return

        if self.cc_new_layer_checkbox.isChecked():
            self.viewer.add_labels(result, name=f"relabelled_{self.label_layer.name}")
        else:
            self.label_layer.data = result

    # ------------------------------------------------------------------
    # Layer selection + saving
    # ------------------------------------------------------------------
    def _update_layer_selector(self, event=None):
        self.layer_selector.clear()
        label_layers = [layer.name for layer in self.viewer.layers if isinstance(layer, Labels)]
        self.layer_selector.addItems(label_layers)
        if label_layers and self.layer_selector.currentIndex() == -1:
            self.layer_selector.setCurrentIndex(0)

    def _get_selected_label_layer(self) -> Labels | None:
        name = self.layer_selector.currentText()
        if name:
            for layer in self.viewer.layers:
                if layer.name == name:
                    return layer
        return self.viewer.layers.selection.active

    def _update_voxel_size_label(self):
        if self.score_voxel_size is None:
            self.voxel_size_label.setText("No readable voxel size found in score volume header")
            return
        self.voxel_size_label.setText(f"{self.score_voxel_size:.3f} Å")

    def _save_segmentation(self):
        layer = self._get_selected_label_layer()
        if not layer:
            QMessageBox.warning(self, "No Label Layer", "Please select a label layer.")
            return

        default_dir = os.path.dirname(self.score_path) if self.score_path else ""
        default_name = f"{layer.name}.mrc"
        default_path = os.path.join(default_dir, default_name) if default_dir else default_name
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Segmentation",
            default_path,
            "MRC Files (*.mrc)",
        )
        if not file_path:
            return

        save_path = file_path.strip('"\'')
        voxel = self.score_voxel_size if self.score_voxel_size is not None else 1.0
        data = layer.data

        try:
            save_segmentation(save_path, data, voxel_size=voxel)
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save segmentation:\n{e}")
            return

        suffix = ""
        if self.score_voxel_size is None:
            suffix = "\n\nVoxel size was not readable from the score volume header, so 1.0 Å was used."
        QMessageBox.information(self, "Saved", f"Saved segmentation to:\n{save_path}{suffix}")

    # ------------------------------------------------------------------
    # Undo
    # ------------------------------------------------------------------
    def keyPressEvent(self, event: QKeyEvent):
        if (event.key() == Qt.Key_Z) and (event.modifiers() & Qt.ControlModifier):
            self._handle_undo()

    def _handle_undo(self):
        if self.toggle_btn.isChecked() and self.selected_labels:
            # undo for label selection mode
            last_label = self.selected_labels.pop()
            self.label_list.takeItem(self.label_list.count() - 1)
        elif self._undo_stack and self.label_layer is not None:
            # undo for segmentation changes
            self.label_layer.data = self._undo_stack.pop()

    # ------------------------------------------------------------------
    # Z range cleaning
    # ------------------------------------------------------------------
    def _clean_z_range(self):
        self.label_layer = self.viewer.layers.selection.active
        if not self.label_layer:
            QMessageBox.warning(self, "No label layer", "Please select a label layer first.")
            return

        data = self.label_layer.data
        if data.ndim != 3:
            QMessageBox.warning(self, "Unsupported Data", "Z cleaning requires a 3D label layer.")
            return

        z_dim = data.shape[0]
        self.z_start.setMaximum(z_dim)
        self.z_stop.setMaximum(z_dim)

        z_start = self.z_start.value()
        z_stop = self.z_stop.value()

        try:
            cleaned = clean_z_range(data, z_start, z_stop)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid Z Range", str(e))
            return

        self.viewer.add_labels(cleaned, name="cleaned_segmentation")

    # ------------------------------------------------------------------
    # Label selector / picking
    # ------------------------------------------------------------------
    def _toggle_label_selector(self, checked: bool):
        if checked:
            self.label_layer = self.viewer.layers.selection.active
            if self.label_layer:
                self.label_layer.mode = "pick"
            if not hasattr(self, "_mouse_callback_added"):
                self.viewer.mouse_drag_callbacks.append(self._on_click)
                self._mouse_callback_added = True
        else:
            if hasattr(self, "_mouse_callback_added"):
                self.viewer.mouse_drag_callbacks.remove(self._on_click)
                del self._mouse_callback_added

    def _on_click(self, viewer, event):
        if not event.is_dragging and self.label_layer is not None:
            try:
                data = self.label_layer.data

                if viewer.dims.ndisplay == 2:
                    coord = np.round(event.position).astype(int)
                    if data.ndim == 2:
                        y, x = coord[0], coord[1]
                        label_id = int(data[y, x])
                    elif data.ndim == 3:
                        z = viewer.dims.current_step[0]
                        y, x = coord[1], coord[2]
                        label_id = int(data[z, y, x])
                    else:
                        return
                else:
                    value = self.label_layer.get_value(
                        position=event.position,
                        view_direction=viewer.camera.view_direction,
                        dims_displayed=viewer.dims.displayed,
                        world=True,
                    )
                    if value is None:
                        return
                    label_id = int(value)

                if label_id == 0:
                    return

                self.selected_labels.append(label_id)
                self.label_list.addItem(str(label_id))

            except Exception as e:
                print(f"Label picking error: {e}")

    def _remove_selected_labels(self):
        selected_items = self.label_list.selectedItems()
        for item in selected_items:
            label_value = int(item.text())
            if label_value in self.selected_labels:
                self.selected_labels.remove(label_value)
            self.label_list.takeItem(self.label_list.row(item))

    def _key_press_event_override(self, event):
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self._remove_selected_labels()
        elif (event.key() == Qt.Key_Z) and (event.modifiers() & Qt.ControlModifier):
            self._handle_undo()
        else:
            QListWidget.keyPressEvent(self.label_list, event)

    # ------------------------------------------------------------------
    # Split / merge labels
    # ------------------------------------------------------------------
    def _merge_labels(self):
        if not self.selected_labels or not self.label_layer:
            return

        target_label = self.merge_input.value()
        data = self.label_layer.data

        # push undo
        self._undo_stack.clear()
        self._undo_stack.append(data.copy())

        try:
            new_data = merge_labels(data, self.selected_labels, target_label)
        except Exception as e:
            QMessageBox.critical(self, "Merge Error", f"An error occurred:\n{e}")
            return

        self.selected_labels.clear()
        self.label_list.clear()
        self.label_layer.data = new_data

    def _split_selected_label(self):
        if not self.label_layer:
            self.label_layer = self.viewer.layers.selection.active
        if not self.label_layer:
            QMessageBox.warning(self, "No Label Layer", "Please select a label layer.")
            return

        if not self.selected_labels:
            QMessageBox.warning(self, "Selection Error", "Please select at least one label to split.")
            return

        data = self.label_layer.data
        try:
            new_data, num_components = split_selected_labels_cc(
                data,
                self.selected_labels,
                connectivity=1,
            )
        except ValueError as e:
            QMessageBox.warning(self, "Split Error", str(e))
            return

        # push undo
        self._undo_stack.clear()
        self._undo_stack.append(data.copy())

        self.label_layer.data = new_data
        self.selected_labels.clear()
        self.label_list.clear()
        print(f"Split labels into {num_components} components.")

    def _split_selected_label_watershed(self):
        if not self.label_layer:
            self.label_layer = self.viewer.layers.selection.active
        if not self.label_layer:
            QMessageBox.warning(self, "No Label Layer", "Please select a label layer.")
            return

        unique_labels = list(dict.fromkeys(self.selected_labels))
        if not unique_labels:
            QMessageBox.warning(
                self,
                "Selection Error",
                "Please pick exactly one non-background label to refine.",
            )
            return
        if len(unique_labels) != 1:
            QMessageBox.warning(
                self,
                "Selection Error",
                "Selected-label watershed works on one picked label at a time.",
            )
            return

        selected_label = int(unique_labels[0])
        if selected_label == 0:
            QMessageBox.warning(
                self,
                "Selection Error",
                "Background label 0 cannot be refined.",
            )
            return

        if not self.score_path or not os.path.isfile(self.score_path):
            QMessageBox.warning(
                self,
                "Missing Score Volume",
                "Please browse a valid score volume before running selected-label watershed.",
            )
            return

        data = self.label_layer.data

        try:
            scores = load_score_volume(self.score_path)
            if scores.shape != data.shape:
                QMessageBox.warning(
                    self,
                    "Shape Mismatch",
                    "Score volume and label layer must have the same shape.",
                )
                return

            seed_threshold = self.selected_label_seed_threshold_input.value()
            new_data, num_components = split_single_label_watershed(
                data,
                scores,
                selected_label,
                seed_threshold=seed_threshold,
            )
        except ValueError as e:
            QMessageBox.warning(self, "Selected-label Watershed Error", str(e))
            return
        except Exception as e:
            QMessageBox.critical(self, "Selected-label Watershed Error", f"An error occurred:\n{e}")
            return

        self._undo_stack.clear()
        self._undo_stack.append(data.copy())

        self.label_layer.data = new_data
        self.selected_labels.clear()
        self.label_list.clear()
        print(
            f"Refined label {selected_label} into {num_components} watershed components "
            f"using absolute seed threshold {seed_threshold:.2f}."
        )


def add_label_toolkit(viewer: napari.Viewer):
    """Keep the viewer resizable when the toolkit is taller than the screen."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    toolkit = LabelPickerWidget(viewer)
    scroll.setWidget(toolkit)
    viewer.window.add_dock_widget(scroll, name="Label Toolkit")
    # Leave room for the vertical scrollbar without clipping controls.
    scroll.setMinimumWidth(
        toolkit.minimumSizeHint().width()
        + scroll.verticalScrollBar().sizeHint().width()
        + 2 * scroll.frameWidth()
    )


# Optional: standalone testing entry point
if __name__ == "__main__":
    viewer = napari.Viewer()
    add_label_toolkit(viewer)
    napari.run()
