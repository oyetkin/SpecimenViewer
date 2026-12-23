"""How much detail survives in the small blocks: python preview_detail.py  ->  images/small_blocks.jpg

Renders the 20 and 10 mm blocks, then blurs each picture over 0.3 mm of the print, the smallest
feature Protolabs gives for PolyJet. An estimate, not a model of the printer."""
import os
import tempfile

from PIL import Image, ImageFilter

import render_print as R

FEATURE = 0.3                   # printed mm

tiles = []
for height in (20, 10):
    sc = R.scene(f"flower_in_block_{height}mm.obj", 800, 48, height)
    f = os.path.join(tempfile.gettempdir(), f"block{height}.png")
    R.shoot(sc, -70, 18, f)
    im = Image.open(f).convert("RGB")
    px = im.width / (36 / 85 * 215) * 50 / height               # pixels per printed mm (85 mm lens, 215 away)
    tiles += [im, im.filter(ImageFilter.GaussianBlur(FEATURE * px / 2.355))]
out = Image.new("RGB", (4 * 568 - 8, 600), "white")
for k, im in enumerate(tiles):
    out.paste(im.crop((80, 60, 720, 745)).resize((560, 600)), (k * 568, 0))
out.save(os.path.join(R.HERE, "images/small_blocks.jpg"), quality=90)
