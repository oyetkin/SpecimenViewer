"""The part of the job that needs eyes: Claude looks at twelve frames of the scan, says what the specimen
is, lists its parts and marks where each one starts and ends. Later it compares the fitted model with
the photographs and corrects its own list. Everything else in this folder is ordinary code.

Claude only reports positions IN THE PICTURES. The code triangulates them into 3D.
"""
import base64
import io
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = 12
PRICES = {"claude-opus-5-6": (4, 20), "claude-sonnet-5-6": (2, 10), "claude-haiku-5-5": (0.5, 2.5),
          "claude-fable-5-2": (8, 40)}                 # US dollars per million tokens in, out (December 2026)
DEAREST = (10, 50)                                     # assumed for any other model, so the limit still holds

SEEN = {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["view", "x", "y"],
    "properties": {"view": {"type": "integer"}, "x": {"type": "number"}, "y": {"type": "number"}}}}
PART = {
    "type": "object", "additionalProperties": False,
    "required": ["name", "shape", "surface", "group", "hair_px", "points"],
    "properties": {
        "name": {"type": "string", "description": "unique, lower case, like petal_1 or bud_2_stalk"},
        "shape": {"type": "string", "enum": ["blade", "tube", "blob"]},
        "surface": {"type": "string", "enum": ["petal", "sepal", "leaf", "stem", "stamen", "bud", "fruit", "other"]},
        "group": {"type": "string", "description": "parts arranged around one common centre share a group, for example flower_1"},
        "hair_px": {"type": "number", "description": "typical length of the hairs on it in pixels, 0 if it has none"},
        "points": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["what", "width_px", "seen"],
            "properties": {"what": {"type": "string"}, "width_px": {"type": "number"}, "seen": SEEN}}}}}
MOUNT = {"type": "object", "additionalProperties": False, "required": ["present", "what", "samples"],
         "properties": {"present": {"type": "boolean"}, "what": {"type": "string"}, "samples": SEEN}}
FIRST = {
    "type": "object", "additionalProperties": False, "required": ["specimen", "mount", "parts"],
    "properties": {
        "specimen": {"type": "object", "additionalProperties": False,
                     "required": ["title", "identification", "certainty", "evidence", "height_mm"],
                     "properties": {"title": {"type": "string"}, "identification": {"type": "string"},
                                    "certainty": {"type": "string", "enum": ["high", "medium", "low"]},
                                    "evidence": {"type": "string"}, "height_mm": {"type": "number"}}},
        "mount": MOUNT, "parts": {"type": "array", "items": PART}}}
REVIEW = {
    "type": "object", "additionalProperties": False, "required": ["good_enough", "comments", "remove", "parts"],
    "properties": {"good_enough": {"type": "boolean"}, "comments": {"type": "string"},
                   "remove": {"type": "array", "items": {"type": "string"}},
                   "parts": {"type": "array", "items": PART}}}

PROMPT = """These are {n} frames of a turntable scan of a small specimen, taken through a microscope or macro \
lens. The camera stands still and the specimen turns {step:.0f} degrees between views, so view {n} is followed \
by view 1 again. {turn} Each picture is {w} x {h} pixels, with a thin grid every {g} pixels to help you read \
positions.

A program will build a Blender model from your answer. It turns every part into its own smooth surface, places \
it by triangulating the positions you give, and then bends it until it matches the photographs. It can move a \
surface a little, but it cannot invent a part you leave out or untangle two parts you mix up. So what matters \
most is a complete list, and that every mark for one point really is the same physical point in every view.

1. specimen: say what it is. Give the species or genus if the pictures support it, your certainty, the \
evidence you see, and its likely real height in millimetres without the mount. title is a short plain name.

2. mount: the putty, clay, pin or holder under the specimen. Give about 12 positions spread over it in \
different views, in clear, well lit spots, so the program can learn its colour.

3. parts: every petal, sepal, leaf, bract, bud, stem, stalk, tube, ovary, filament, anther and so on that is \
at least about {small} pixels long. Follow each one round the turn before you name it: count petals from \
several sides. Shapes:
   - blade: a thin sheet with a rounded or pointed tip (petal, sepal, leaf, bract). points: base, middle \
(half way along the centre line, which gives the bend), tip. width_px is the full width of the sheet there \
when seen face on. Use a small width at the tip if it is pointed.
   - tube: a stem, stalk, filament or flower tube. points: 2 to 6 positions along its centre line from the \
bottom to the top, with the thickness there as width_px.
   - blob: a closed rounded body (bud, ovary, fruit, anther). points: exactly 2, the bottom end and the top end of its \
long axis. width_px is its greatest thickness, the same in both.
   Blades that surround one centre (the petals and sepals of one flower) must share a group: the program uses it \
to tell the inner side from the outer side.

For every point give its position in at least 3 views where you can see it, or place it with confidence behind \
something, spread over as much of the turn as possible: two views {step:.0f} degrees apart say little about depth, \
views 60 to 120 degrees apart say a lot. Leave out a view rather than guess. Coordinates are pixels in the picture, x to the right, y down."""

REVIEW_PROMPT = """The program fitted your parts to the photographs, coarsely for now. Each picture below shows one view: \
the photograph, the fitted model, and the photograph with the outline and name of every fitted part. Numbers under \
"triangulation" say how far, in pixels, your marks for a part were from agreeing on one 3D position.

{report}

Compare them. Look for parts that are missing, in the wrong place, folded over, far too big or small, or covering \
something they should not. Small differences in outline and all blur are fine, because the fine fit comes next. If the \
model is good enough to go on, set good_enough to true and leave the lists empty. Otherwise list the names to remove, and \
in parts give each new part, or a complete replacement under the same name for each part that is wrong. Parts you do \
not mention stay as they are. Give positions in pixels of the {n} numbered views from the first message, not of these comparison pictures."""


def font(size):
    try:
        return ImageFont.load_default(size)
    except TypeError:                                       # very old Pillow
        return ImageFont.load_default()


def view_frames(rig):
    n = min(rig["per_turn"], rig["frames"])
    return [int(round(i * n / VIEWS)) % rig["frames"] for i in range(VIEWS)]


def view_pictures(frames, rig):
    """The numbered views as sent, and the factor from their pixels to scan pixels."""
    W, H = rig["size"]
    s = min(1120 / H, 1456 / W)                             # stays under the size at which the API shrinks pictures
    w, h = round(W * s), round(H * s)
    grid = 100
    out = []
    for i, k in enumerate(view_frames(rig)):
        im = Image.fromarray(cv2.resize(frames[k], (w, h), interpolation=cv2.INTER_CUBIC))
        over = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        for x in range(grid, w, grid):
            d.line([(x, 0), (x, h)], fill=(255, 255, 0, 70))
            d.text((x + 2, 2), str(x), fill=(255, 255, 0, 230), font=font(14))
        for y in range(grid, h, grid):
            d.line([(0, y), (w, y)], fill=(255, 255, 0, 70))
            d.text((2, y + 1), str(y), fill=(255, 255, 0, 230), font=font(14))
        d.rectangle([w - 120, h - 34, w, h], fill=(0, 0, 0, 200))
        d.text((w - 112, h - 30), f"view {i + 1}", fill=(255, 255, 255, 255), font=font(24))
        out.append(Image.alpha_composite(im.convert("RGBA"), over).convert("RGB"))
    return out, 1 / s, grid


def first_prompt(rig, size, grid):
    w, h = size
    return PROMPT.format(n=VIEWS, step=360 / VIEWS, w=w, h=h, g=grid, small=round(h * 0.03),
                         turn="From one view to the next, the side facing the camera moves to the left.")


def picture_block(im):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(b.getvalue()).decode()}}


class OverBudget(Exception):
    pass


class NoAnswer(Exception):
    """Claude could not be reached, or gave nothing usable. The text says why."""


class Conversation:
    """One conversation with Claude that can never cost more than max_usd."""

    def __init__(self, key, model, max_usd, log_dir):
        import anthropic
        self.api = anthropic
        self.client = anthropic.Anthropic(api_key=key)
        self.model, self.max_usd, self.spent, self.log_dir = model, max_usd, 0.0, log_dir
        # a declined request is answered by an older model instead, at up to $5 / $25: price for the dearer one
        a, b = PRICES.get(model, DEAREST), (5, 25)
        self.price = (max(a[0], b[0]) / 1e6, max(a[1], b[1]) / 1e6)
        self.messages = []

    def ask(self, content, schema, name):
        try:
            return self._ask(content, schema, name)
        except self.api.AuthenticationError:
            raise NoAnswer("the API did not accept the key. Check CLAUDE_API_KEY at the top of blender_model_creator.py") from None
        except self.api.APIStatusError as e:                # also: no credit left, limit reached, model not available
            raise NoAnswer(f"the API answered with an error: {e.message}") from None
        except self.api.APIConnectionError as e:
            raise NoAnswer(f"no connection to the Claude API ({e.__cause__ or e})") from None

    def _ask(self, content, schema, name):
        self.messages.append({"role": "user", "content": content})
        fmt = {"type": "json_schema", "schema": schema}
        # cached input costs up to 1.25 times the normal price the first time
        tokens = self.client.messages.count_tokens(model=self.model, messages=self.messages).input_tokens + 3000
        for attempt in range(2):
            left = self.max_usd - self.spent - tokens * self.price[0] * 1.25
            room = int(min(64000, left / self.price[1]))    # the answer cannot be longer than the money left
            if room < 12000:
                self.messages.pop()
                raise OverBudget(f"another question could pass the limit of ${self.max_usd:.2f} (spent ${self.spent:.2f})")
            print(f"asking Claude ({name}): {tokens} tokens in, limit for this answer ${left:.2f} ...", flush=True)
            with self.client.beta.messages.stream(
                    model=self.model, max_tokens=room, messages=self.messages, cache_control={"type": "ephemeral"},
                    output_config={"effort": "high", "format": fmt},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default") as s:
                r = s.get_final_message()
            u = r.usage
            new, cached = u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0
            self.spent += (u.input_tokens + 1.25 * new + 0.1 * cached) * self.price[0] + u.output_tokens * self.price[1]
            print(f"  answered by {r.model}: {u.output_tokens} tokens out, at most ${self.spent:.2f} spent so far")
            if r.stop_reason == "end_turn":
                self.messages.append({"role": "assistant", "content": r.content})
                answer = json.loads([b.text for b in r.content if b.type == "text"][-1])
                with open(os.path.join(self.log_dir, f"claude_{name}.json"), "w", encoding="utf-8") as f:
                    json.dump(answer, f, indent=1)
                return answer
            print(f"  no usable answer ({r.stop_reason})" + ("; asking once more" if attempt == 0 else ""))
        self.messages.pop()
        raise NoAnswer(f"Claude gave no usable answer ({r.stop_reason})")

    def find_parts(self, pictures, prompt):
        content = []
        for i, im in enumerate(pictures):
            content += [{"type": "text", "text": f"View {i + 1}:"}, picture_block(im)]
        return self.ask(content + [{"type": "text", "text": prompt}], FIRST, "parts")

    def review(self, pictures, prompt, i):
        content = [picture_block(p) for p in pictures]
        return self.ask(content + [{"type": "text", "text": prompt}], REVIEW, f"review_{i}")


def apply_review(spec, answer):
    """The part list after a review, and the names that must be placed again."""
    gone = set(answer["remove"]) | {p["name"] for p in answer["parts"]}
    spec = dict(spec, parts=[p for p in spec["parts"] if p["name"] not in gone] + answer["parts"])
    return spec, {p["name"] for p in answer["parts"]}
