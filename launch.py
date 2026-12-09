"""Start napari with the MSI-Explorer widget already docked."""
import napari


def main():
    viewer = napari.Viewer()
    viewer.window.add_plugin_dock_widget("MSI-Explorer", "MSI-Explorer")
    napari.run()


if __name__ == "__main__":
    main()
