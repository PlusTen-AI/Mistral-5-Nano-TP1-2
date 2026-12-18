# SPDX-License-Identifier: Apache-2.0
# Portions: Copyright Mistral AI (Apache-2.0) — the image preprocessing below is a port of mistral_common 2.0.0rc1
# (tokens/tokenizers/image.py ImageEncoder, transform_image, _convert_to_rgb, normalize); the resize is written after
# OpenCV's cv2.resize INTER_AREA (imgproc/src/resize.cpp, Apache-2.0), which mistral_common calls; see NOTICE.
"""Image input (OpenAI `image_url` / `image` parts, in user and tool messages) → the Pixtral tower's pixels, and the
expansion of the prompt's image places. mistral_common 2.0.0rc1's ImageEncoder with tekken.json's image settings
(patch 14, max_image_size 1540, spatial_merge_size 2: a token per 28 × 28 px):

- tokens (_image_to_num_tokens): ratio = max(w, h) / 1540; above 1: w, h = max(round(w / ratio), 1), … (Python round);
  w_tok = (w − 1) // 28 + 1, h_tok likewise. The block: ([IMG] × w_tok + [IMG_BREAK]) × h_tok, its last id [IMG_END] —
  (w_tok + 1) · h_tok rows; the tower's w_tok · h_tok rows go to the [IMG] rows in order, [IMG_BREAK] / [IMG_END] rows
  keep their token embeddings (vLLM's PromptUpdateDetails.select_token_id).
- pixels (transform_image): the picture as PIL opens it (first frame, no EXIF transpose), to RGB (a non-RGB mode via
  RGBA pasted over white), float32, resized to (w_tok · 28) × (h_tok · 28) as cv2.resize(…, INTER_AREA) does it (here
  in numpy: no OpenCV in the image), / 255, − CLIP mean, / CLIP std, CHW. Held as float32 [3][H][W]; the tower casts to
  bf16 at its patch convolution (as vLLM's pixel_values in the model dtype).

Limits: an image is at most 55 × 56 = 3,080 rows (1540 px → 55 tokens a side); the request's cap is
server.max_media_tokens (server/model.py MAX_MEDIA_TOKENS), refused (HTTP 400) from the pictures' headers before any is
decoded. Media: data: URLs and http(s) URLs of public addresses (the common server/mediaurl.py: server.fetch_urls). The
server calls `Media.items` in its media threads (app.py), off the event loop; `feed` runs on the scheduler thread before
each prefill chunk."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import struct
from dataclasses import dataclass
from fractions import Fraction

import mediaurl  # (the common server's: server.fetch_urls and its guards)

IMG, IMG_BREAK, IMG_END = 10, 12, 13  # tekken v15 special ids
PLACE = -1                  # chat_model's id for an image's place before expand
IMAGE_BYTES = 64 << 20      # an encoded picture at most
FETCH_TIMEOUT = 30.0
WORKERS = 4
MEAN = (0.48145466, 0.4578275, 0.40821073)  # mistral_common DATASET_MEAN (RGB)
STD = (0.26862954, 0.26130258, 0.27577711)  # DATASET_STD


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


@dataclass(frozen=True)
class Cfg:
    """tekken.json "image": image_patch_size, max_image_size, spatial_merge_size"""
    patch: int = 14
    max_size: int = 1540
    merge: int = 2

    @classmethod
    def load(cls, model_dir):
        p = os.path.join(model_dir, "tekken.json") if model_dir else ""
        if not p or not os.path.exists(p):
            return cls()
        with open(p, encoding="utf-8") as f:
            im = json.load(f).get("image") or {}
        return cls(im.get("image_patch_size", 14), im.get("max_image_size", 1540), im.get("spatial_merge_size", 1))


def num_tokens(w: int, h: int, cfg: Cfg = Cfg()) -> tuple:
    """(w_tok, h_tok) of a w × h picture (ImageEncoder._image_to_num_tokens)"""
    ratio = max(h / cfg.max_size, w / cfg.max_size)
    if ratio > 1:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    cell = cfg.patch * cfg.merge
    return (w - 1) // cell + 1, (h - 1) // cell + 1


def block(w_tok: int, h_tok: int) -> list:
    t = ([IMG] * w_tok + [IMG_BREAK]) * h_tok
    t[-1] = IMG_END
    return t


# ---- cv2.resize(float32 HxWx3, (dw, dh), interpolation=INTER_AREA) in numpy ------------------------------------------
def _f32(x):
    import numpy as np
    return np.asarray(x, dtype=np.float32)


def _linear_tab(ssize, dsize):
    """resizeGeneric's INTER_AREA ("area_mode") taps: (sx, 1 − fx, fx) per destination index"""
    import numpy as np
    inv = dsize / ssize
    scale = 1.0 / inv
    sx = np.empty(dsize, np.int64)
    fx = np.empty(dsize, np.float32)
    q = Fraction(inv)
    for d in range(dsize):
        s = math.floor(d * scale)
        f = np.float32(float((d + 1) - (s + 1) * q))  # (d+1) − (s+1)·inv fused: one rounding (aarch64 build)
        f = np.float32(0) if f <= 0 else np.float32(f - np.floor(f))
        if s < 0:
            f, s = np.float32(0), 0
        if s >= ssize - 1:
            f, s = np.float32(0), ssize - 1
        sx[d], fx[d] = s, f
    return sx, np.float32(1) - fx, fx


def _fma(a, b, c):
    """fma(a, b, c) in float32: a·b + c rounded once (the fused multiply-add of the aarch64 build's scalar code) — the
    float64 sum rounded to odd, then to float32 (a·b is exact in float64)"""
    import numpy as np
    a, b, c = (np.asarray(x, np.float64) for x in (a, b, c))
    p = a * b
    r = p + c
    t = r - c
    e = (p - t) + (c - (r - t))  # the sum's rounding error (TwoSum)
    odd = (r.view(np.int64) & 1) == 1
    return np.where((e != 0) & ~odd, np.nextafter(r, r + e), r).astype(np.float32)


def _vec(n, shape, lanes=4, full_tail=False):
    """the elements of a row of n float elements that the 4-lane vector loop takes (the rest: the scalar tail, fused)"""
    import numpy as np
    k = n - (n % lanes or (lanes if full_tail else 0))
    return (np.arange(n) < k).reshape(shape)


def _resize_linear(src, dw, dh):
    """resizeGeneric_ with HResizeLinear (float: the vector loop S0·a0 + S1·a1 unfused, its scalar tail fused) and
    VResizeLinear (fma(S0, b0, S1·b1)); destinations past the last full tap take S[sx]"""
    import numpy as np
    H, W = src.shape[:2]
    xs, xa0, xa1 = _linear_tab(W, dw)
    ys, yb0, yb1 = _linear_tab(H, dh)
    x1 = np.minimum(xs + 1, W - 1)
    xmax = next((d for d in range(dw) if xs[d] + 1 >= W), dw)
    A, B = src[:, xs, :], src[:, x1, :]
    a0, a1 = xa0[None, :, None], xa1[None, :, None]
    B1 = _f32(B * a1)
    v = np.zeros((dw, 3), bool)
    v[:xmax] = _vec(xmax * 3, (xmax, 3))
    hrow = np.where(v[None], _f32(_f32(A * a0) + B1), _fma(A, a0, B1))
    hrow = np.where((np.arange(dw) >= xmax)[None, :, None], A, hrow)
    y1 = np.minimum(ys + 1, H - 1)
    return _fma(hrow[ys], yb0[:, None, None], _f32(hrow[y1] * yb1[:, None, None]))


def _area_tab(ssize, dsize, scale):
    """computeResizeAreaTab: per destination index its (source index, weight) list in order"""
    import numpy as np
    tab = [[] for _ in range(dsize)]
    for d in range(dsize):
        f1 = d * scale
        f2 = f1 + scale
        cw = min(scale, ssize - f1)
        s1, s2 = math.ceil(f1), math.floor(f2)
        s2 = min(s2, ssize - 1)
        s1 = min(s1, s2)
        if s1 - f1 > 1e-3:
            tab[d].append((s1 - 1, np.float32((s1 - f1) / cw)))
        for s in range(s1, s2):
            tab[d].append((s, np.float32(1.0 / cw)))
        if f2 - s2 > 1e-3:
            tab[d].append((s2, np.float32(min(min(f2 - s2, 1.0), cw) / cw)))
    return tab


def _tab_mats(tab):
    import numpy as np
    n = max(len(t) for t in tab)
    idx = np.zeros((len(tab), n), np.int64)
    w = np.zeros((len(tab), n), np.float32)
    on = np.zeros((len(tab), n), bool)
    for d, t in enumerate(tab):
        for j, (s, a) in enumerate(t):
            idx[d, j], w[d, j], on[d, j] = s, a, True
    return idx, w, on


def _resize_area(src, dw, dh):
    """ResizeArea_Invoker (float): each source row's horizontal sums (buf += S·alpha fused, in tab order), then the rows
    of a destination row summed in tab order (sum = beta·buf, then sum += beta·buf: the 4-lane vector loop unfused, its
    scalar tail — 1 … 4 elements — fused)"""
    import numpy as np
    H, W = src.shape[:2]
    xi, xw, xon = _tab_mats(_area_tab(W, dw, W / dw))
    buf = np.zeros((H, dw, 3), np.float32)
    for j in range(xi.shape[1]):
        nb = _fma(src[:, xi[:, j], :], xw[None, :, j, None], buf)
        buf = np.where(xon[None, :, j, None], nb, buf)
    yi, yw, yon = _tab_mats(_area_tab(H, dh, H / dh))
    v = _vec(dw * 3, (dw, 3), full_tail=True)[None]
    out = _f32(buf[yi[:, 0]] * yw[:, 0, None, None])
    for j in range(1, yi.shape[1]):
        P, b = buf[yi[:, j]], yw[:, j, None, None]
        nb = np.where(v, _f32(out + _f32(P * b)), _fma(P, b, out))
        out = np.where(yon[:, j, None, None], nb, out)
    return out


def resize_area(src, dw, dh):
    """cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA) for a float32 H × W × 3 array"""
    H, W = src.shape[:2]
    if (dw, dh) == (W, H):
        return src.copy()
    sx, sy = W / dw, H / dh
    if sx >= 1 and sy >= 1:
        return _resize_area(src, dw, dh)
    return _resize_linear(src, dw, dh)


# ---- pixels ----------------------------------------------------------------------------------------------------------
def _open(data: bytes):
    from PIL import Image
    try:
        return Image.open(io.BytesIO(data))
    except Exception as e:  # PIL raises many kinds
        raise MediaError(f"image decoding: {e}") from None


def to_rgb(image):
    """_convert_to_rgb: RGB as it is; any other mode → RGBA pasted over white → RGB"""
    from PIL import Image
    if image.mode == "RGB":
        return image
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    bg = Image.new("RGBA", image.size, "WHITE")
    bg.paste(image, (0, 0), image)
    return bg.convert("RGB")


def pixels(image, w_tok, h_tok, cfg: Cfg = Cfg()):
    """transform_image: float32 [3][h_tok·28][w_tok·28]"""
    import numpy as np
    cell = cfg.patch * cfg.merge
    try:
        arr = np.array(to_rgb(image), dtype=np.float32)
    except Exception as e:
        raise MediaError(f"image decoding: {e}") from None
    x = resize_area(arr, w_tok * cell, h_tok * cell)
    x = np.divide(x, np.float32(255.0), dtype=np.float32)
    x -= np.asarray(MEAN, dtype=np.float32)
    x /= np.asarray(STD, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


# ---- fetch -----------------------------------------------------------------------------------------------------------
def fetch(url: str, cap: int = IMAGE_BYTES, timeout: float = FETCH_TIMEOUT) -> bytes:
    return mediaurl.get(url, cap, timeout, "image", "m5n-plus", MediaError)


def _bytes(part) -> bytes:
    """an image part's bytes: image_url {"url"} / "url" (data: or http(s)), or image (base64, a data: URL too)"""
    if part.get("type") == "image":
        v = part.get("image")
        if isinstance(v, bytes):
            return v
        if isinstance(v, str) and v.startswith("data:"):
            return fetch(v)
        try:
            return base64.b64decode(v.encode("ascii") if isinstance(v, str) else v, validate=False)
        except (ValueError, TypeError):
            raise MediaError("an image part's base64 does not decode") from None
    u = part.get("image_url")
    url = u.get("url") if isinstance(u, dict) else u
    return fetch(url)


# ---- API -------------------------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One picture, preprocessed."""
    pix: object             # float32 [3][H][W] numpy; None once its rows are fed (the frame's rule)
    w: int                  # w_tok
    h: int                  # h_tok
    digest: str             # sha256 over the pixels' shape and bytes (they fix the tower's rows)

    @property
    def tokens(self) -> int:
        return (self.w + 1) * self.h

    def ids(self) -> list:
        return block(self.w, self.h)

    def pixels(self):
        """the tower's input: float32 [3, H, W] cpu tensor"""
        import torch
        if self.pix is None:
            raise RuntimeError("media: a picture's pixels were let go before all its rows were fed")
        return torch.from_numpy(self.pix)


@dataclass
class Span:
    """A picture's block in the expanded prompt ([IMG] rows and its [IMG_BREAK] / [IMG_END] rows)."""
    item: int
    group: int              # always 0 (stills)
    row: int                # first prompt position of the block
    n: int                  # (w + 1) · h


def image(data: bytes, cfg: Cfg) -> Item:
    im = _open(data)
    w, h = num_tokens(*im.size, cfg)
    px = pixels(im, w, h, cfg)
    d = hashlib.sha256(b"m5n-image")
    d.update(struct.pack("<3q", *px.shape))
    d.update(memoryview(px).cast("B"))
    return Item(px, w, h, d.hexdigest())


def expand_prompt(ids, items):
    """ids with one PLACE an image (prompt order) → (expanded ids, spans)"""
    out, spans, k = [], [], 0
    for t in ids:
        if t != PLACE:
            out.append(t)
            continue
        if k >= len(items):
            raise MediaError("the prompt has more image places than images")
        spans.append(Span(k, 0, len(out), items[k].tokens))
        out += items[k].ids()
        k += 1
    if k != len(items):
        raise MediaError(f"found {k} image places but got {len(items)} images")
    return out, spans


class Media:
    def __init__(self, model_dir: str, workers: int = WORKERS):
        self.cfg = Cfg.load(model_dir)
        if (self.cfg.patch, self.cfg.merge) != (14, 2):
            raise MediaError(f"tekken.json image: patch {self.cfg.patch}, merge {self.cfg.merge} (this engine's tower: "
                             "14, 2)")
        self.workers = workers

    def _map(self, fn, xs):
        if len(xs) <= 1:
            return [fn(x) for x in xs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(xs))) as ex:
            return list(ex.map(fn, xs))

    def items(self, parts, max_tokens=0) -> list:
        """Image parts in prompt order → one Item each: all fetched, their sizes read from the headers against the
        request's cap (max_tokens: server.max_media_tokens, 0 = none) before any is decoded."""
        datas = self._map(_bytes, list(parts))
        if max_tokens:
            n = 0
            for d in datas:
                with _open(d) as im:
                    w, h = num_tokens(*im.size, self.cfg)
                n += (w + 1) * h
            if n > max_tokens:
                raise MediaError(f"the request's {len(datas)} images are {n} image tokens in all; this server takes at "
                                 f"most {max_tokens} a request (server.max_media_tokens)")
        return self._map(lambda d: image(d, self.cfg), datas)

    def expand(self, ids, items, encode=None):
        return expand_prompt(ids, items)


# ---- the engine side: a request's pictures through the prefill chunks ----------------------------------------------
class Plan:
    """A request's preprocessed pictures and where their blocks sit in the expanded prompt."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans


_HELD = [None]  # digest of the picture whose tower rows the engine holds


def tower_runs(item, sp, lo, hi):
    """the [IMG] rows of prompt rows [lo, hi) of a picture's block → [(tower row, prompt row, n)] runs (a row r·(w+1)+c of
    the block, c < w, takes tower row r·w + c)"""
    out, w = [], item.w
    for p in range(lo, hi):
        i = p - sp.row
        r, c = divmod(i, w + 1)
        if c == w:
            continue
        t = r * w + c
        if out and out[-1][0] + out[-1][2] == t and out[-1][1] + out[-1][2] == p:
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + 1)
        else:
            out.append((t, p, 1))
    return out


def feed(eng, plan, c0, c1):
    """Before the prefill step of prompt rows [c0, c1): each picture the chunk needs is encoded once (vision_encode: the
    tower's w·h rows), its [IMG] rows in this chunk staged in prompt order (vision_stage(tower_row0, n, staging_row0)) and
    the step takes them in place of the token embeddings (set_input_embeds(chunk rows)); [IMG_BREAK] / [IMG_END] rows
    keep their token embeddings. Engine binding (S3): vision_encode(float32 [3, H, W] cpu tensor), vision_stage,
    set_input_embeds — the DeepSeek-V4.1 binding's calls."""
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        runs = tower_runs(it, sp, lo, hi)
        if not runs:
            continue
        if _HELD[0] != it.digest:
            _HELD[0] = None
            eng.vision_encode(it.pixels())
            _HELD[0] = it.digest
        for t, p, n in runs:
            eng.vision_stage(t, n, len(rows))
            rows += range(p - c0, p - c0 + n)
    if rows:
        eng.set_input_embeds(rows)
