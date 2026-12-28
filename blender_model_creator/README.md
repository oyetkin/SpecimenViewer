# From a 360° scan to a Blender model

One command turns a turntable scan (one picture with all frames, or a folder of frames) into a Blender scene in which every petal,
leaf, bud and stem is its own clean, named surface.

Linux, WSL:

```
./reconstruct.sh 360image_composite.png output.blend
```

Windows:

```
reconstruct.bat 360image_composite.png output.blend
```

![White flower: photographs above, the Blender model below](images/white_flower.jpg)

*Top: photographs of the white flower, 60° apart. Bottom: the model this folder made from them, rendered in Blender from the same camera.*

This folder stands on its own. You can download just this folder and nothing else from the repository.

**What was and was not tested.** The whole pipeline was run on both example flowers, on Linux and on Windows. The two part lists
in `examples/` were written by Claude looking at the same twelve pictures and the same question the script sends, but in a chat session,
**not through the API**. The API conversation itself (question, answer, review rounds, spending limit, errors) was tested only against a stand-in
server that replays prepared answers. The first run with a real key is still to be done.

## Quick start

1. **Get the folder.** Clone the repository, or download it as a zip and keep only `blender_model_creator/`.
2. **Try it without a key** on the example. The saved part list takes the place of Claude:

   ```
   ./reconstruct.sh examples/white_flower/360image_composite.jpg white.blend --parts examples/white_flower/parts.json --ply
   ./view.sh white.ply
   ```

   On Windows write `reconstruct.bat` and `view.bat`, and `\` in the paths.
3. **For your own scan, add a key.** Open `blender_model_creator.py` and paste it at the top:

   ```python
   CLAUDE_API_KEY = ""             # paste your key between the quotes, or set the environment variable CLAUDE_API_KEY
   MAX_USD = 5.00                  # never spend more than this on one reconstruction
   ```

   Do not commit or share the file once your key is in it. With the environment variable the file stays clean.

### What the first run installs

The script prepares the computer by itself and skips all this from the second run on.

| Step | Linux, WSL | Windows |
|---|---|---|
| pyenv | Uses yours if you have it, otherwise downloads it into `.pyenv/` here | The same with pyenv-win |
| Python 3.13 | pyenv compiles it, so it needs a compiler and a few system packages. If they are missing, the script shows the `apt-get` line and offers to run it | Installed ready-made, no compiler needed |
| Blender 5.3, PyTorch and the rest | Into `.venv/` here, about 1 GB to download and 2.5 GB on disk | The same |

You do not need to install Blender to make a model, because it comes as a Python package. You need it only to open the `.blend`
(Blender 5.3 or newer), and the viewer below works without it. No graphics card is needed. On a 4-core machine the first setup took 3 minutes on Linux.
Deleting the folder removes everything (and `~/.pyenv`, if the script put it there).

## What you get

| File | What it is |
|---|---|
| `output.blend` | The scene in millimetres: named parts, packed textures, the camera of the scan, lamps matched to the photographs, a turntable animation |
| `output_compare.jpg` | Photographs above, renders below. Look at this first |
| `output.ply` | With `--ply`: one coloured mesh for MeshLab, CloudCompare or the viewer here |
| `output_work/` | Intermediate files: Claude's answers, `parts.json`, the review pictures. Safe to delete |

![Purple flower: photographs above, model below](images/purple_flower.jpg)

*The purple flower, made with the same command.*

Because it is a real 3D scene, the camera can go where the scan never went:

![Views from above](images/from_above.jpg)

*Capture height, then 25°, 50° and 80° higher. These are renders, not photographs. What the camera never saw, such as the inside of the flowers and the tops of the buds, is a guess.*

### Looking at it

```
./view.sh output.ply          view.bat output.ply
./view.sh output.blend        view.bat output.blend
```

![The viewer](images/viewer.png)

This opens your browser. Drag to turn, use the wheel or pinch to zoom, right-drag or two fingers to move. The slider moves the lamp, and *Paint only* shows
the colours without any light. Nothing leaves your computer: the page is served only to this machine, and Ctrl+C stops it.

## The API key and what it costs

1. Create an account at [platform.claude.com](https://platform.claude.com) and buy a small amount of prepaid credit. Leave auto-reload **off**, so the credit
   is a hard ceiling.
2. Make a [workspace](https://platform.claude.com/settings/workspaces) just for this, and give it a monthly
   [spend limit](https://platform.claude.com/spending/spend-limits).
3. Create the [key](https://platform.claude.com/settings/keys) inside that workspace.

On top of that, `MAX_USD` limits each run. Before every question the script counts the tokens and allows only as long an answer as the money left can pay for.
If a question could pass the limit, it is not asked and the run goes on with what it has.

My estimate is 1 to 3 dollars per specimen with three review rounds. This is a guess from the size of the pictures, **not a measurement**. The script prints
what it has spent after each answer.

The model is Claude Opus 5.6, which requires that Anthropic may keep the requests for 30 days. If its safety filter declines a picture by mistake, the request goes to another Claude
model automatically.

**Without a key you can still use Claude by hand.** `--export_request folder` writes the twelve pictures and the exact question. Give them to Claude in any chat, save the JSON
it answers as `parts.json`, and run again with `--parts parts.json`. You only lose the automatic review rounds.

## How it works

### 1. Reading the scan

![The composite and its first frames](images/composite.jpg)

*Left: the input, 256 frames in a 16 × 16 grid. Right: the first six frames.*

The script finds the grid by testing which tile size makes neighbouring tiles look most alike. It then evens out the exposure and separates the specimen from the backdrop, which
stands still while the specimen turns.

It also works out how the picture was taken: how many frames make one turn, which way the table turned, where the axis is, how much the camera was tilted and
how high it stood. First it uses the outlines, then points it can follow from frame to frame, and last the positions Claude marks.

### 2. Claude names the parts

Claude gets twelve frames, 30° apart, with a light grid to read positions from. It answers with the likely species, and for every part a name, a shape
(sheet, tube or closed body) and where its base, middle and tip are in each view where they can be seen.

![Marks on three of the twelve views](images/marks.jpg)

*Marks for the white flower in three neighbouring views. The same point keeps its name all the way round, which is what makes the next step possible.*

This is the only step that needs to understand the picture. Claude gives positions in the pictures, never 3D coordinates.

### 3. Placing and reviewing

Each mark is a line of sight, and where the lines from several views cross is the point in 3D. A smooth surface is laid through these points for each part and
bent for a few seconds towards the photographs. Then Claude sees this:

![Photograph, model, named parts](images/review.jpg)

*Photograph, coarse model, and the outline of each part. Claude can remove, add or replace parts, up to three times (`REVIEW_ROUNDS`), and stops earlier when it is content.*

To test this loop, the stand-in server first gave a part list with one petal missing and another in the wrong place, then the corrections:

![Before and after the staged correction](images/staged_review.jpg)

*Staged test, not a real answer from the API. Left to right: photograph, model before the correction, model after it.*

### 4. Fitting

Every surface is covered with small soft dots and rendered. The difference from the photographs is pushed back into its shape and colour, thousands of times, first at half
size and then at full size. Every eighth frame is kept out of this, and the match on those frames is the score the script prints.

### 5. Blender

The finest detail is copied from the sharpest photographs onto the surfaces. Blender then builds the scene, tries each lamp alone, and works out the
mix that comes closest to the photographs. Hairs are scattered with the length Claude reported; they are not placed one by one.

## Results

| | Purple flower | White flower |
|---|---|---|
| Identification | Most likely *Veronica polita* | A bedstraw (*Galium*), medium certainty |
| Parts in the list | 15 | 20 |
| Match of the fit on frames it never saw | 28.7 dB | 27.7 dB |
| Match of the finished Blender render | 23.9 dB | 23.4 dB |
| Time, 4 cores and no graphics card | 22 minutes (both ran at the same time) | 20 minutes |

For comparison, the [hand-made model of the purple flower](https://github.com/oyetkin/SpecimenViewer/tree/main/blender_model) reached 28.7 dB in the fit and 24.4 dB in Blender.
Higher is better, and 3 dB means half the squared error. The identifications are Claude's opinion and nobody has confirmed them.

`examples/` holds the scans, the part lists and the finished `.blend` files. To look at one: `./view.sh examples/purple_flower/purple_flower.blend`.

## Without a key

With no key (or `--no_claude`) you get one closed mesh, carved from the outlines and painted from the photographs. It takes one to two minutes.

![No key: photographs above, mesh below](images/no_key.jpg)

*It looks right from the side and is useful for checking a scan. But an outline cannot show a hollow, so the flower is filled in like a cup of
pudding, petals merge into each other, and nothing is a separate part.*

## Options

| Option | |
|---|---|
| `--ply [FILE]` | Also write a coloured `.ply` |
| `--grid 16x16` | Columns × rows of the composite, if the detection is wrong |
| `--parts parts.json` | Use this part list instead of asking Claude |
| `--no_claude` | One mesh, even if a key is set |
| `--export_request FOLDER` | Write the pictures and question for Claude, then stop |
| `--max_usd 2` | Spending limit for this run |
| `--reviews 1` | Number of review rounds |
| `--quality draft` | Much faster, softer result |
| `--height_mm 3.5` | Real height without the mount. Otherwise the size is Claude's estimate |
| `--per_turn 259` | Frames in one full turn, if the detection is wrong |
| `--flip_spin` | If the model comes out mirrored or folded, the direction was detected wrongly |
| `--fov 11` | Vertical field of view of the camera in degrees |

To make a composite from a folder of frames: `.venv/bin/python make_composite.py frames/ composite.jpg` (Windows: `.venv\Scripts\python`). The folder itself also works as input.

## What a scan needs

- One full turn or more around one axis, with the camera and light standing still. Only one ring of pictures is used.
- A plain, fairly bright backdrop. The specimen may leave the picture at the bottom, but not at the top.
- At least about 60 frames. The examples have 256 frames of 420 × 560 pixels.

## What went wrong on the way

![A sheet hiding against the backdrop](images/failure_hidden_sheet.jpg)

- **Parts that hide.** In an early run one thin bract of the white flower grew into the large pale disc to the right of the stalks. It had painted itself in the colour of the backdrop, so the
  photographs hardly objected. Now every part must stay inside the specimen's outline.
- **Black anthers.** The anthers in the same picture are almost black. They are a few pixels wide and the fit gave them the wrong colour. Very small parts are now tied to the colour they have in the photographs.
  That fixed the white flower. **It did not fix the purple one**: its two stamens are cream in the photographs and still dark blue in the model. In Blender they are separate parts, so their colour is easy to change by hand.
- **Outlines alone do not give the camera.** For the white flower the first estimate was a tilt of 10° and a camera 15.5° off level. The followed points brought this to 4.9° and
  1.4°, and the marks to 4.7° and 1.6° on the other side. The putty is cut off by the round eyepiece, which misleads the outlines.
- **An 81 MB `.ply`.** Fine subdivision of surfaces that are smooth anyway. It is now 23 MB for the white flower and 44 MB for the purple one.
- **A folder with a space in its name.** Python does not compile there, so in that case pyenv goes to `~/.pyenv` instead.

## Limits

- What no photograph shows is invented: the inside of a deep flower, the underside, the table. The tops of the two white buds, for example, curl inwards like open cups when seen from above,
  because the camera only saw them from the side.
- Hundreds of small parts (a grass spike, moss) are too many to list and place this way.
- Glass-clear or mirror-like specimens break the assumption that a point has the same colour from everywhere.
- The size is only as good as `--height_mm`. A scan contains no scale.
- macOS on Apple silicon has all the packages, but was not tried.

## Files

| | |
|---|---|
| `reconstruct.sh`, `.bat` | The command. Calls `setup_env`, then `blender_model_creator.py` |
| `view.sh`, `.bat`, `view.py`, `viewer.html` | The viewer, with no outside libraries |
| `blender_model_creator.py` | Settings at the top, then the steps in order |
| `lib/scan.py` | Grid, exposure, backdrop, camera |
| `lib/ask_claude.py` | The questions, the answer format, the spending limit |
| `lib/parts.py`, `surfaces.py`, `fit.py`, `raster.py` | Placing, surfaces, fitting |
| `lib/textures.py`, `blender_scene.py`, `ply.py`, `hull.py` | Detail, Blender, export, the mesh without a key |
| `tests/` | The conversation with Claude against a stand-in server: `.venv/bin/python -m unittest discover tests` |
