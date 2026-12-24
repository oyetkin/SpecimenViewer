# Printing the purple flower in full colour

The [Blender flower](../blender_model/) as a solid object, 5 cm high (the real one is about 3 mm), in two versions:
**bare**, and **cast in a clear resin block**. Printing colour inside clear resin works: the printer lays down both
in one run, droplet by droplet, so nothing has to be poured or glued.

![Both versions](images/both.jpg)

*Renders of the print files, not photographs of prints. The block is drawn as perfectly polished resin.*

![Other sides](images/more_views.jpg)

## Prices

Quoted online on 22 and 23 December 2026 by uploading the files in this folder. One piece, without tax. Nothing was ordered.

| Shop | Process | Bare flower | In clear block | |
|---|---|---|---|---|
| [JLC3DP](https://jlc3dp.com/3d-printing-quote) | WJP full-colour resin | **$12.49** | **$63.67** | Shipping estimate about $3, 8 to 10 working days, to the site's default US address |
| [FacFox](https://i.facfox.com/insta3dp/) | WJP full-colour resin | **$20.69** | **$101.35** | $30 minimum order; shipping not included |
| [FacFox](https://facfox.com/materials/entry/2604) | Stratasys PolyJet full colour | from $48 | asks for a manual quote | $48 is the minimum charge, not a quote for this file |

![The two quote pages](images/quotes.jpg)

*Left: the block at JLC3DP. Right: the bare flower at FacFox, with its colours read correctly.*

**These are WJP prices, not Stratasys PolyJet prices.** WJP (White Jet Process) is another make of the same kind of
printer: it jets coloured resins and hardens them with UV light. No shop gave a price for a
Stratasys machine without an account (see below).

**The block prices are for the volume.** Both sites price the block as 80 cm³ of full-colour resin, and neither
form has a "clear" setting. JLC3DP illustrates this resin with coloured vessels inside a clear body, and FacFox shows
[an embryo suspended in clear resin](https://facfox.com/case/edu-case/polyjet-3d-printed-biological-embryo-and-vascular-models/)
made by PolyJet. A person at the shop still has to confirm the clear part before an order; a sentence for that is below.

### Smaller: blocks 2 cm and 1 cm high

Quoted the same way on 23 December 2026.

| Block | Flower in it | JLC3DP (WJP) | FacFox (WJP) |
|---|---|---|---|
| 16 x 16 x 20 mm | 14 mm tall | **$6.91** | **$9.29** |
| 8 x 8 x 10 mm | 7 mm tall | **$6.91** | **$5.00** |

JLC3DP asks the same for both, which looks like its minimum price for a part. FacFox still has its $30 minimum order.
A PolyJet order there starts at $48 whatever the size.

![Small blocks](images/small_blocks.jpg)

*Left pair: 20 mm block, the file and an estimate of the print. Right pair: the same for the 10 mm block. The estimate
is the render blurred over 0.3 mm, the [smallest PolyJet feature Protolabs gives](https://www.protolabs.com/services/3d-printing/polyjet/design-guidelines/).*

| | 20 mm block | 10 mm block |
|---|---|---|
| Petals and sepals | 0.5 mm thick: shape and colours should survive | 0.3 mm thick, at the limit: a recognisable flower, soft edges |
| Stamens | 0.5 mm: should show, a little soft | 0.35 mm: likely to blur into the throat |
| Petal veins | Mostly lost | Lost |

Both are below the 1 mm wall that the shops ask for. The clear resin carries the thin petals, but a shop may still
query the file, and petals this thin may look slightly see-through.

### 3 cm for about $30

Block of 24 x 24 x 30 mm, 17 cm³, flower 21 mm tall, petals and stamens 0.7 mm. Quoted on 24 December 2026.

| Order | Parts | With shipping |
|---|---|---|
| JLC3DP (WJP), one | **$14.67** | about $18 |
| JLC3DP (WJP), two | **$29.34** | about $32 |
| FacFox (WJP), one | **$24.24** | billed as $30, the minimum order, plus shipping |

![3 cm block](images/block_30mm.jpg)

*Left: the file. Middle: estimate of the print, blurred over 0.3 mm as above. Right: the other side.*

Shipping is JLC3DP's estimate of about $3 to the United States, worked out before the change to colour resin.

### Shops that need an account or a person

| Shop | What stopped the quote |
|---|---|
| FacFox, PolyJet | Manual quote form, needs a login |
| [Materialise OnSite](https://www.materialise.com/en/industrial/3d-printing-services/online-3d-printing) | Login. Lists [Multicolor+, a PolyJet material](https://i.materialise.com/materials/multicolor), 1 mm walls |
| [PCBWay](https://www.pcbway.com/rapid-prototyping/3d-printing/3d-printing-PolyJet.html) | Offers PolyJet, but it is not in the materials of the instant form |
| [Xometry](https://community.xometry.com/kb/articles/733-how-to-get-a-full-color-3d-printing-quote), Craftcloud, Stratasys Direct | Their sites turn automated visitors away; they have to be opened by a person. Xometry takes the 3MF: PolyJet, then "Multi-Color, CAD Defined" |

## Files

| File | |
|---|---|
| [`files/flower_bare.3mf`](files/flower_bare.3mf) | Bare flower, 54 x 48 x 50 mm, 14.4 cm³, with its colours |
| [`files/flower_in_block.3mf`](files/flower_in_block.3mf) | Clear block, 40 x 40 x 50 mm, 80 cm³, and the flower in it, as two bodies |
| `files/*_obj.zip` | The same as OBJ, material file and texture, for shops that do not take 3MF |
| `files/flower_in_block_30mm.3mf`, `files/flower_in_block_20mm.3mf`, `files/flower_in_block_10mm.3mf` | The small blocks |
| `files/*_outside.stl` | The outside of each block only |

To send with the block: *"Two bodies: 'Clear_block' in transparent resin, 'Flower' in full colour from the texture,
printed together as one solid piece. Please polish or clear-coat all six faces."*

## How the model was made printable

`make_print.py` reads `purple_flower.blend` and does this:

1. **Thickness.** Petals, sepals and the flower tube are sheets in Blender. Each becomes 1 mm thick, half to each
   side, with its own outer and inner paint; that is the smallest wall these shops accept.
   In the 30, 20 and 10 mm blocks it is 0.7, 0.5 and 0.3 mm, or the petals would turn into lumps.
2. **Stamens.** At least 1.5 mm thick on the bare flower, where they stand free, and 1 mm in the block.
3. **One solid.** All parts are merged with [Manifold](https://github.com/elalish/manifold), which keeps the texture
   positions through the merge. The putty is cut flat as the foot.
4. **Block.** The flower is subtracted from the clear block, so the two bodies fit without overlap.

`check_print.py` reads the finished 3MF files back: every body is closed, the flower is one piece, and in the
5 cm versions 97% of its surface has at least 0.8 mm behind it. The rest is at edges and folds.

```bash
pip install bpy numpy scipy pillow manifold3d trimesh rtree lxml networkx
python make_print.py        # 15 s
python check_print.py       # 30 s
python render_print.py      # 10 min
python preview_detail.py    # 1 min
```

## What went wrong on the way

![Failures](images/failures.jpg)

- **Left: loose stamens and pale rims.** The fitted stamens stop up to 1.4 mm short of the flower tube at this scale,
  which nobody sees in a render, but one would have dropped off the print. A short rod now joins each to
  the tube. The cut edges had the pale colour of the petals' outer side and looked like a white outline; they now have the
  inside colour.
- **Right: an empty block.** With the cavity drawn as a glass surface, the renderer lost the flower completely.
  In the print the resin is bonded to the flower and there is no such surface, so the pictures use a plain
  block around the flower.
- **Petals of 0.5 mm in the block** were the first plan, since the resin carries them. A
  [GrabCAD guide on textured objects in clear blocks](https://grabcad.com/tutorials/how-to-3d-print-textured-objects-inside-clear-plastic-blocks)
  warns that very thin coloured bodies look half transparent, so they are 1 mm too. That author went to 3 mm, so some
  show-through is still possible.

## Good to know before ordering

- **Clear resin comes out frosted.** It needs [wet sanding and a clear coat](https://xometry.com/resources/3d-printing/clear-polyjet) to look like the picture.
- **Keep it out of the sun.** JLC3DP advises against direct sunlight and heat above 50 °C.
- **The bare flower is fragile** at 1 mm; the block is the one to hand around.
- **The hairs are left out.** They would be under 0.1 mm thick.
- **The throat is assumed,** as in the Blender model: it was never photographed.
