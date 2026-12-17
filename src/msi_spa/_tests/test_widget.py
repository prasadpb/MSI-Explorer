import os
import sys

import pytest

from msi_spa import MSI_Spa

# GitHub's Windows runners have no GPU/OpenGL context, so napari's canvas
# cannot be created there (GLError in glGetIntegerv). Run these on a desktop.
needs_gl = pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="no OpenGL context on the GitHub Windows runner")


@needs_gl
def test_msi_spa(make_napari_viewer):
    ### Tests if main widget & selection window can be created
    # make viewer
    viewer = make_napari_viewer()

    # create our widget, passing in the viewer
    MSI_Spa(viewer)
    assert True


@needs_gl
def test_metadata(make_napari_viewer):
    ### Tests if metadata window can be created

    viewer = make_napari_viewer()

    my_widget = MSI_Spa(viewer)
    my_widget.open_metadata()
    assert True
