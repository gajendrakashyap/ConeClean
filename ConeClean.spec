# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hidden = collect_submodules("core") + collect_submodules("gui") + ["onnxruntime"]
datas = [
    ("models/ultrasound_fan_segmenter.onnx", "models"),
    ("test_data_samples", "test_data_samples"),   # optional, remove to shrink size
] + collect_data_files("onnxruntime")

a = Analysis(
    ["launcher.py"],
    pathex=["."],
    datas=datas,
    hiddenimports=hidden,
    excludes=["torch", "torchvision", "tkinter"],  # training-only; keeps the app small
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True,
          name="ConeClean", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ConeClean")
app = BUNDLE(coll, name="ConeClean.app", bundle_identifier="com.gajendra.coneclean")