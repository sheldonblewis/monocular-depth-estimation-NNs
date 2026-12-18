"""Copy the pages and their data to a folder for GitHub Pages.

    python scripts/publish.py OUT

The Toronto page gets a base address, so that it also works when another site serves its HTML.
"""
import shutil
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "demo"
HOME = "https://sheldonblewis.github.io/monocular-depth-estimation-NNs/"

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for f in [*DEMO.glob("*.js"), DEMO / "style.css", DEMO / "video.html"]:
        shutil.copy(f, out)
    (out / "index.html").write_text((DEMO / "index.html").read_text().replace("<head>", f'<head>\n<base href="{HOME}">', 1))
    (out / "data").mkdir(exist_ok=True)
    shutil.copy(DEMO / "data/depth.onnx", out / "data")
    for folder in ["city", "sf"]:
        shutil.copytree(DEMO / "data" / folder, out / "data" / folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".DS_Store"))
    (out / ".nojekyll").touch()
