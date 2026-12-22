# SpecimenViewer

`pack360.py` packs turntable / multi-layer specimen scans into a single self-contained HTML viewer (drag to rotate, switch layers, WebXR stereo mode for VR headsets).

**Live demos:** [seedling](https://oyetkin.github.io/SpecimenViewer/) · [purple flower](https://oyetkin.github.io/SpecimenViewer/360_scan_purple_flower.html) · [white flower](https://oyetkin.github.io/SpecimenViewer/360_scan_white_flower.html) · [flower bud](https://oyetkin.github.io/SpecimenViewer/360_scan_flower_bud.html) · [LED](https://oyetkin.github.io/SpecimenViewer/360_scan_led.html)

## Requirements

Python 3 and Pillow (`pip install pillow`). PyAV is only needed for `-codec h264`.

## Usage

```
python pack360.py [-inf_location DIR] layer1/ [layer2/ ...] [-out 3dviewer.html]
```

Without a `scan.inf`, a folder of `Frame####.png` is treated as a single-axis 360° sweep. Use `-links "Seedling=index.html,Purple flower=360_scan_purple_flower.html"` to add links between viewer pages. Use `-flip_order` for a scan that turned the other way (the LED example). Run `python pack360.py -h` for all options (`-codec webp|jpg|h264`, `-reverse`, `-stereo_deg`, ...).

## Examples

```
# single-axis 360 scan
python pack360.py examples/360tarama1 -out seedling.html
python pack360.py examples/360_scan_purple_flower -out purple_flower.html

# 2018 two-layer, two-axis scan (scan.inf + preview.jpg per layer)
python pack360.py examples/2018_heart/katman1B examples/2018_heart/katman2B -out heart.html

# rings around a turntable, 0 to 90 degrees up (renders of a Blender model): frame numbers instead of
# degrees in scan.inf, so give the frames per turn, and the camera elevation of the lowest ring for VR
python pack360.py examples/360_render_purple_flower_rings -frames360 259.137 -ring_elev -6.6 -quality 82 -out rings.html
```

With `-ring_elev` VR keeps real depth and an upright picture on the high rings, and moving your head up or down changes ring. Frames may also be `.webp` or `.jpg`.

## VR

![The LED scan in VR mode: the photo, the control panel and the page links](docs/vr_led.jpg)

*VR mode on the [LED scan](https://oyetkin.github.io/SpecimenViewer/360_scan_led.html), one eye's view (captured in Meta's Quest 3 emulator).*

Every viewer has an **Enter VR** button (WebXR, no app needed). Each eye gets a real photo a few degrees apart
(`-stereo_deg`), so the specimen appears in stereo. Eyes start swapped; use the panel's Swap eyes (or `-noswap`) if depth looks inside-out.

| Action | Controllers | Hands |
|---|---|---|
| Rotate | Hold trigger or grip and move sideways, or thumbstick left/right | Pinch (away from the panel) and move sideways |
| Resize | Both triggers and pull apart / together, thumbstick up/down (single-axis scans) | Pinch with both hands and pull apart / together |
| Move the panel or the photo | Point at the bar above the panel (or the caption under the photo), hold the trigger and move | Point at the bar or caption, pinch and move |
| Go to another scan | Point at a page in the column left of the panel and pull the trigger | Poke it, or point and pinch |
| Look around the specimen | Move your head sideways (head tracking, ±24 frames; `-head_frames`) | same |
| Panel: layers, swap eyes, depth −/+, size −/+, spin, recenter, reset size, head tracking on/reversed/off (starts reversed; `-head_forward`), exit | Point and pull the trigger | Poke a button with your fingertip, or point and pinch |

VR mode needs HTTPS (GitHub Pages works) or localhost.

## Acknowledgements

The original concept comes from a student project at Izmir Science High School (İzmir Fen Lisesi) in 2018:

> Yetkin, O., Akcin, E., Gokcan, H., Karaoglu, F., Savasan, B., Sendemir, A. Development of a Low Cost Open Source 3D Scanner and Viewer for Biological Specimens. IITEEC 2019 International Instructional Technologies in Engineering Education Conference, March 29, 2019, Ege University, Izmir, Turkey. [Full text (PDF)](docs/IITEEC2019_Yetkin_et_al.pdf)

The microscopic scans were performed by another group of students in 2022 (Cansu Yetkin, Kerem Bozkaya, Bulut Bolcal, Caglar Balik) as an entry into the 2023 TEKNOFEST competition.
