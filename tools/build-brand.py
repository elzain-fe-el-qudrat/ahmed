#!/usr/bin/env python3
"""
build-brand.py — the «الزين في القدرات» identity, from the untouched originals
in data/source/brand/ to the web-ready files in assets/img/.

    python tools/build-brand.py

Needs Pillow, numpy and opencv-python-headless. Run it only when the logo or a
photo changes — the outputs are committed.

1. The logo  (logo-source.png, 1672 x 941, on white)
   The artwork holds two lockups; everything here is cut from the large one on
   the left. Two things are done to it:
     * white is turned into transparency, so the logo can sit on the site's
       paper colour instead of in a white box;
     * the symbol (cap, book, skyline) is also saved on its own, for the header
       and the icons. The name sits so close under the book that no rectangle
       separates them, so the letters are dropped piece by piece instead.
   This is the version of the logo without the palm and crossed swords: that is
   the state emblem, and the Ministry of Commerce bars it from commercial use.
   brand-mark-*.webp      the symbol alone, transparent
   brand-lockup-*.webp    symbol + «الزين في القدرات», transparent
   brand-logo.png         the lockup on a white square (publisher logo)
   favicon-32.png, favicon.ico, apple-touch-icon.png, logo-256.png,
   maskable-192.png, maskable-512.png   the symbol on white

   og-cover.jpg  (banner-source.png) — his own banner, cropped to 1200 x 630
   for link previews.

   hero-banner-*.webp    the same banner, whole, as the home page's first screen
   hero-banner-m-*.webp  (hero-phone.png) — the phone's first screen. The 16:9
                         banner is 219px tall at 390px and any crop of it cuts the
                         books and the clipboard in half, so a phone gets an upright
                         poster of its own: the logo, the two pills, the four
                         promises and the teacher. It is drawn in
                         tools/hero-phone.html and rendered once to hero-phone.png
                         (the command is at the top of that file).

2. The photos  (twelve frames from one of his training days)
   Each is resized to two widths as WebP. Three get an extra crop for the home
   hero. Nothing is retouched.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "source" / "brand"
OUT = ROOT / "assets" / "img"
ICO = ROOT / "favicon.ico"

# --- 1. Logo -------------------------------------------------------------------

LOCKUP = (110, 50, 710, 800)  # symbol + both lines of the name
SYMBOL = (110, 50, 710, 600)  # the symbol, with the top of the name still in it
NAME_TOP = 535                # nothing of the symbol starts below this row


def symbol_only(rgb):
    """The SYMBOL box with every piece of lettering turned white."""
    box = np.asarray(rgb.crop(SYMBOL)).copy()
    ink = (box.min(axis=2) < 236).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for n in range(1, count):
        top = stats[n, cv2.CC_STAT_TOP] + SYMBOL[1]
        bottom = top + stats[n, cv2.CC_STAT_HEIGHT]
        if top >= NAME_TOP or bottom >= SYMBOL[3] - 1:  # a letter, or cut by the box
            box[cv2.dilate((labels == n).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
    return Image.fromarray(box)


def white_to_alpha(rgb):
    """Un-multiply white: what is left is the ink and how much of it there is."""
    a = np.asarray(rgb).astype(np.float64) / 255.0
    alpha = 1.0 - a.min(axis=2)
    alpha = np.clip((alpha - 0.03) / 0.97, 0, 1)  # JPEG noise in the white
    safe = np.maximum(alpha, 1e-3)[..., None]
    ink = np.clip((a - (1 - alpha[..., None])) / safe, 0, 1)
    rgba = np.dstack([ink, alpha]) * 255
    return Image.fromarray(rgba.round().astype(np.uint8), "RGBA")


def trimmed(img):
    box = img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    return img.crop(box)


def on_white(img, size, pad):
    """Centre a transparent image on a white square, leaving `pad` of margin."""
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    room = round(size * (1 - 2 * pad))
    scale = min(room / img.width, room / img.height)
    small = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    canvas.paste(small, ((size - small.width) // 2, (size - small.height) // 2), small)
    return canvas


def build_logo():
    rgb = Image.open(SRC / "logo-source.png").convert("RGB")
    mark = trimmed(white_to_alpha(symbol_only(rgb)))
    lockup = trimmed(white_to_alpha(rgb.crop(LOCKUP)))

    for w in (512, 192, 96):
        mark.resize((w, round(w * mark.height / mark.width)), Image.LANCZOS).save(
            OUT / f"brand-mark-{w}.webp", "WEBP", quality=92, method=6
        )
    for w in (540, 320):
        lockup.resize((w, round(w * lockup.height / lockup.width)), Image.LANCZOS).save(
            OUT / f"brand-lockup-{w}.webp", "WEBP", quality=92, method=6
        )

    on_white(mark, 32, 0.02).save(OUT / "favicon-32.png", optimize=True)
    on_white(mark, 180, 0.10).save(OUT / "apple-touch-icon.png", optimize=True)
    on_white(mark, 256, 0.08).save(OUT / "logo-256.png", optimize=True)
    for size in (192, 512):  # maskable: keep the art inside the safe zone
        on_white(mark, size, 0.17).save(OUT / f"maskable-{size}.png", optimize=True)
    on_white(mark, 48, 0.02).save(ICO, sizes=[(16, 16), (32, 32), (48, 48)])
    # Square, on white: what search engines show as the publisher's logo.
    on_white(lockup, 600, 0.07).save(OUT / "brand-logo.png", optimize=True)
    print("logo     :", mark.size, lockup.size)


def build_cover():
    banner = Image.open(SRC / "banner-source.png").convert("RGB")  # 1672 x 941
    h = round(banner.width * 630 / 1200)
    top = (banner.height - h) // 2
    banner.crop((0, top, banner.width, top + h)).resize((1200, 630), Image.LANCZOS).save(
        OUT / "og-cover.jpg", "JPEG", quality=86, optimize=True, progressive=True
    )
    print("og-cover : (1200, 630)")


def build_hero_banner():
    sizes = []
    banner = Image.open(SRC / "banner-source.png").convert("RGB")  # 1672 x 941
    for w in (1672, 1280, 960):
        h = round(w * banner.height / banner.width)
        banner.resize((w, h), Image.LANCZOS).save(
            OUT / f"hero-banner-{w}.webp", "WEBP", quality=86, method=6
        )
        sizes.append((w, h))
    phone = Image.open(SRC / "hero-phone.png").convert("RGB")  # 1260 x 1740
    for w in (1170, 880, 600):
        h = round(w * phone.height / phone.width)
        phone.resize((w, h), Image.LANCZOS).save(
            OUT / f"hero-banner-m-{w}.webp", "WEBP", quality=88, method=6
        )
        sizes.append((w, h))
    print("hero     :", sizes)


# --- 2. Photos -------------------------------------------------------------------

# name -> (widths, crop box in source pixels or None)
PHOTOS = {
    "teach-screen-a": ((1280, 640), None),
    "teach-screen-b": ((1280, 640), None),
    "teach-screen-c": ((1280, 640), None),
    "teacher-talking": ((1280, 640), None),
    "teacher-booklets": ((1280, 640), None),
    "hall-a": ((1280, 640), None),
    "hall-b": ((1280, 640), None),
    "hall-c": ((1280, 640), None),
    "students": ((1280, 640), None),
    "group": ((1280, 640), None),
    "teacher-desk": ((800, 480), None),      # upright
    "teacher-greeting": ((800, 480), None),  # upright
}

# The home hero: one large frame and two small ones.
HERO = {
    # him at the screen, a verbal question behind him — 5:4
    "hero-main": ("teach-screen-a", (420, 60, 1600, 1004), (1100, 720, 480)),
    # head and shoulders, mid-sentence — 4:5
    "hero-close": ("teacher-talking", (430, 40, 1250, 1065), (560, 360)),
    # the room from the back row — 3:2
    "hero-hall": ("hall-a", (0, 130, 1404, 1066), (720, 420)),
}


def save_webp(img, name, w):
    h = round(w * img.height / img.width)
    img.resize((w, h), Image.LANCZOS).save(OUT / f"{name}-{w}.webp", "WEBP", quality=80, method=6)
    return w, h


def build_photos():
    for name, (widths, box) in PHOTOS.items():
        img = Image.open(SRC / f"{name}.jpeg").convert("RGB")
        if box:
            img = img.crop(box)
        print(f"{name:17}:", [save_webp(img, f"photo-{name}", w) for w in widths])
    for name, (source, box, widths) in HERO.items():
        img = Image.open(SRC / f"{source}.jpeg").convert("RGB").crop(box)
        print(f"{name:17}:", [save_webp(img, name, w) for w in widths])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_logo()
    build_cover()
    build_hero_banner()
    build_photos()
