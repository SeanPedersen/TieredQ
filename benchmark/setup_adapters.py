"""Export the pinned RaBitQ source without modifying existing checkouts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

REVISION = "d0fc40162632e77ef9c28539f1b762f9103db246"


def prepare(root, full_score=False, *, destination=None):
    source = root / "RaBitQ-Library"
    if not source.exists():
        subprocess.run(["git", "clone", "https://github.com/VectorDB-NTU/RaBitQ-Library.git", str(source)], check=True)
    git = ["git", "-C", str(source)]
    if subprocess.run([*git, "cat-file", "-e", REVISION + "^{commit}"], stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "origin", REVISION], check=True)

    overlay = destination or root / ("rabitq-full-score" if full_score else "rabitq-native")
    overlay.mkdir(exist_ok=True)
    for name in ("include", "src", "cmake"):
        if (overlay / name).exists():
            shutil.rmtree(overlay / name)
    archive = subprocess.check_output([*git, "archive", REVISION, "include", "src", "cmake", "CMakeLists.txt", "LICENSE"])
    subprocess.run(["tar", "-x", "-C", str(overlay)], input=archive, check=True)
    hashes = {}
    if full_score:
        path = overlay / "src/index/ivf/ivf.cpp"
        text = path.read_text()
        condition = "if (lower_bound < dist_k)"
        if text.count(condition) != 1:
            raise RuntimeError(f"Upstream patch context changed: {path}")
        path.write_text(text.replace(condition, "if (true)"))
        hashes["src/index/ivf/ivf.cpp"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (overlay / "patches.json").write_text(json.dumps(hashes, indent=2))
    return overlay
