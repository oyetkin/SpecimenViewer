# SpecimenViewer

`pack360.py` packs turntable / multi-layer specimen scans into a single self-contained HTML viewer (drag to rotate, switch layers, WebXR stereo mode for VR headsets).

**Live demo:** https://oyetkin.github.io/SpecimenViewer/

## Requirements

Python 3 and Pillow (`pip install pillow`). PyAV is only needed for `-codec h264`.

## Usage

```
python pack360.py [-inf_location DIR] layer1/ [layer2/ ...] [-out 3dviewer.html]
```

Without a `scan.inf`, a folder of `Frame####.png` is treated as a single-axis 360° sweep. Run `python pack360.py -h` for all options (`-codec webp|jpg|h264`, `-reverse`, `-stereo_deg`, ...).

## Examples

```
# single-axis 360 scan
python pack360.py examples/360tarama1 -out seedling.html

# 2018 two-layer, two-axis scan (scan.inf + preview.jpg per layer)
python pack360.py examples/2018_heart/katman1B examples/2018_heart/katman2B -out heart.html
```

VR mode needs HTTPS (GitHub Pages works) or localhost.
