# -*- mode: python ; coding: utf-8 -*-
import json
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

datas = []
binaries = []
hiddenimports = ['uvicorn.logging', 'uvicorn.loops', 'uvicorn.loops.auto', 'uvicorn.protocols', 'uvicorn.protocols.http', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets', 'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan', 'uvicorn.lifespan.on', 'backend', 'pipeline', 'manga_ocr']

# PaddleOCR/PaddleX are pure-Python orchestration and preprocessing here; the
# inference runtime is the separately pinned onnxruntime package below.  Copy
# package data and distribution metadata explicitly so the frozen sidecar can
# resolve model configs and package versions without collecting PaddlePaddle.
for package_name in ('paddleocr', 'paddlex'):
    datas += collect_data_files(package_name, include_py_files=False)
    datas += copy_metadata(package_name)
    hiddenimports += collect_submodules(package_name, on_error='ignore')

# PaddleX checks pypdfium2 dynamically even for image-only OCR.  PyInstaller
# therefore cannot discover it from static imports.  The raw companion package
# owns pdfium.dll and its version data; collect_all also preserves the
# pypdfium2 distribution metadata used by PaddleX's dependency check.
datas += collect_data_files('pypdfium2', include_py_files=False)
datas += collect_data_files('pypdfium2_raw', include_py_files=False)
datas += copy_metadata('pypdfium2')
binaries += collect_dynamic_libs('pypdfium2_raw')
hiddenimports += collect_submodules('pypdfium2', on_error='ignore')
hiddenimports += collect_submodules('pypdfium2_raw', on_error='ignore')
hiddenimports += ['pypdfium2_cfg']

# Package only explicitly licensed allow-list entries.  Unmanifested fonts in
# assets/fonts (for example the local Yuki collection) must never leak into a
# release build.
font_root = Path('assets/fonts')
font_manifest = font_root / 'manifest.json'
if font_manifest.is_file():
    manifest = json.loads(font_manifest.read_text(encoding='utf-8'))
    datas.append((str(font_manifest), 'assets/fonts'))
    for entry in manifest.get('fonts', []):
        if entry.get('bundle') is not True:
            continue
        font_file = font_root / entry['file']
        license_file = font_root / entry['license_file']
        if not font_file.is_file() or not license_file.is_file():
            raise ValueError(f"Missing bundled font asset or license: {entry}")
        datas.append((str(font_file), 'assets/fonts'))
        datas.append((str(license_file), 'assets/fonts'))
tmp_ret = collect_all('cv2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('onnxruntime')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('PIL')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pydantic')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('fastapi')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('backend')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pipeline')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['backend\\run_server.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # ONNX Runtime is the only PaddleOCR inference backend in the desktop
    # build.  Keep accidental Paddle/PaddlePaddle installations out of the
    # one-file sidecar even when they exist in the build environment.
    excludes=['paddle', 'paddlepaddle'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='manga-backend',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
