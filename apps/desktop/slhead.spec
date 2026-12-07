# PyInstaller onedir spec: bundled Python API + built Three.js editor.
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]
WEB_DIST = ROOT / "apps" / "web" / "dist"
DEFAULT_AVATAR = ROOT / "apps" / "desktop" / "assets" / "default-avatar"
if not (WEB_DIST / "index.html").is_file():
    raise SystemExit("Missing apps/web/dist/index.html; run npm run build in apps/web first")
required_avatar = ("avatar_head.llm", "avatar_eye.llm", "avatar_eyelashes.llm", "avatar_lad.xml", "avatar_skeleton.xml")
missing_avatar = [name for name in required_avatar if not (DEFAULT_AVATAR / name).is_file()]
if missing_avatar:
    raise SystemExit(f"Missing bundled default avatar assets: {missing_avatar}")

a = Analysis(
    [str(ROOT / "apps" / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[(str(WEB_DIST), "apps/web/dist"), (str(DEFAULT_AVATAR), "apps/desktop/assets/default-avatar"), (str(ROOT / "core" / "blender" / "auto_rig.py"), "core/blender")],
    hiddenimports=(
        collect_submodules("uvicorn")
        + collect_submodules("fastapi")
        + collect_submodules("starlette")
        + ["multipart"]
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "jupyter"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SLHeadStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name="SLHeadStudio",
)
