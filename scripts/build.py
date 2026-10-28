"""Bundle LLizard on its target platform."""

import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.platform not in ("linux", "win32"):
        raise SystemExit("Portable builds target Linux and Windows.")
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "packaging/LLizard.spec"],
        cwd=ROOT,
        check=True,
    )
    output = ROOT / "dist" / "LLizard"
    for filename in ("LICENSE", "README.md"):
        shutil.copy2(ROOT / filename, output)
    licenses = output / "licenses"
    shutil.copytree(ROOT / "packaging" / "licenses", licenses / "Qt", dirs_exist_ok=True)
    for name in ("PySide6-Essentials", "shiboken6", "numpy", "scipy", "PyInstaller"):
        package = distribution(name)
        destination = licenses / name
        destination.mkdir(exist_ok=True)
        (destination / "METADATA.txt").write_text(
            package.read_text("METADATA") or "", encoding="utf-8"
        )
        for file in package.files or []:
            if ".." in file.parts or not any(
                word in file.name.lower() for word in ("license", "copying", "notice")
            ):
                continue
            source = Path(package.locate_file(file))
            if source.is_file():
                target = destination / file
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    print(f"Portable application: {output}")


if __name__ == "__main__":
    main()
