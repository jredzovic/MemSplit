# run_memsplit.py
import napari

from widget import add_label_toolkit

if __name__ == "__main__":
    viewer = napari.Viewer()
    add_label_toolkit(viewer)
    napari.run()

