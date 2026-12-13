"""Start napari with the MSI-Spa widget already docked."""
import napari


def main():
    viewer = napari.Viewer()
    viewer.window.add_plugin_dock_widget("MSI-Spa", "MSI-Spa")
    napari.run()


if __name__ == "__main__":
    main()
