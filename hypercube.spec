# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['hypercube.py'],
    pathex=[],
    binaries=[],
    datas=[('hypercube_logo.png', '.'), ('hypercube_icon.png', '.'), ('QDarkOrange_style.qss', '.'), ('LineLibrary.csv', '.'),
           ('AGENT_GUIDE.md', '.'), ('hypercube_term', 'hypercube_term')],
    hiddenimports=[
        'astroquery',
        'astroquery.ipac.ned',
        'astroquery.hips2fits',
        'astroquery.utils',
        'requests',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='hypercube',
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
    icon=['hypercube_logo.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='hypercube',
)
app = BUNDLE(
    coll,
    name='hypercube.app',
    icon='hypercube_icon.icns',
    bundle_identifier='com.justinkader.hypercube',
)
