from pathlib import Path

root = Path(SPECPATH).parent
analysis = Analysis(
    [str(root / "launch.py")],
    pathex=[str(root)],
    excludes=["matplotlib", "tkinter", "PySide6.QtQml", "PySide6.QtQuick"],
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, [], exclude_binaries=True, name="LLizard",
    debug=False, strip=False, upx=False, console=False,
)
app = COLLECT(exe, analysis.binaries, analysis.datas, name="LLizard", strip=False, upx=False)
