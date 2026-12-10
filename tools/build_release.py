"""Build dist/MSI-Explorer-<version>.zip from the committed tree (git archive).

Usage: python tools/build_release.py [git-ref]   (default HEAD)
The zip is what you hand to colleagues: unzip, double-click INSTALL.bat
(Windows) or run ./install.sh. Uncommitted changes are NOT included.
"""
import configparser
import os
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ref = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
cfg = configparser.ConfigParser()
cfg.read(os.path.join(root, "setup.cfg"))
version = cfg["metadata"]["version"].strip()
os.makedirs(os.path.join(root, "dist"), exist_ok=True)
out = os.path.join(root, "dist", f"MSI-Explorer-{version}.zip")
subprocess.check_call(
    ["git", "archive", "--format=zip", f"--prefix=MSI-Explorer-{version}/",
     "-o", out, ref], cwd=root)
print("wrote", out)
