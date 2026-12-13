"""Start napari with the MSI-Spa widget already docked."""
import napari


def main():
    from msi_spa._branding import apply_branding

    viewer = napari.Viewer()
    apply_branding(viewer)
    viewer.window.add_plugin_dock_widget("MSI-Spa", "MSI-Spa")
    napari.run()


if __name__ == "__main__":
    main()
