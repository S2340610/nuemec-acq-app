# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = ['usb.backend.libusb1']
hiddenimports += collect_submodules('pyftdi')


a = Analysis(
    ['run.py'],
    pathex=[],
    binaries=[('/opt/homebrew/Cellar/libusb/1.0.30/lib/libusb-1.0.0.dylib', '.')],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Nuemec Acquisition',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Nuemec Acquisition',
)
app = BUNDLE(
    coll,
    name='Nuemec Acquisition.app',
    icon=None,
    bundle_identifier='uk.ac.cam.nuemec.acquisition',
)
