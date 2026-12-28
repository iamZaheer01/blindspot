"""Draw the animated banner and the link preview picture:  python studies/banner.py

The brain is a drawing (studies/drawn_head.py). Blindspot plants both bleeds, and the simple stand-in detector decides
when each is noticed, so the sizes shown are real outputs for this drawing, not results for a hospital AI.
"""

import numpy as np
from drawn_head import MIDDLE, drawn_head, two_bleeds
from figures import IMAGES
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from blindspot.detector import BrightSpotDetector, pick_threshold

W, H = 1600, 720
PAGE, INK, QUIET, HOT = (0, 0, 0), (240, 243, 246), (139, 150, 162), (255, 122, 61)
SEED = 4


def font(size, weight="SemiBold"):
    face = ImageFont.truetype("bahnschrift.ttf", size)
    face.set_variation_by_name(weight)
    return face


def head_picture(hu, share, seen, height=596):
    """One slice as a CT picture. The bleed is outlined while the AI misses it and glows once it is noticed."""
    grey = np.clip(hu / 80, 0, 1)[..., None] * np.array([246, 249, 255.0])
    scale = height / grey.shape[0]
    rows = Image.fromarray(grey.astype(np.uint8)).resize((round(grey.shape[1] * scale), height), Image.LANCZOS)
    picture = np.asarray(rows, float)
    soft = np.clip(ndi.zoom(share, scale, order=1), 0, 1)
    fit = np.zeros(picture.shape[:2])
    r, c = (min(a, b) for a, b in zip(fit.shape, soft.shape, strict=True))
    fit[:r, :c] = soft[:r, :c]
    fit = ndi.gaussian_filter(fit, 1.2)
    hot = np.array(HOT, float)
    solid = fit > 0.5
    far = ndi.distance_transform_edt(~solid) if solid.any() else np.full(fit.shape, 1e3)
    ring = np.clip(1.6 - np.abs(far - 5), 0, 1)[..., None]
    if seen > 0:
        glow = (0.55 * np.exp(-far / 26) * (1 - fit) * seen)[..., None]
        picture = picture * (1 - 0.72 * seen * fit[..., None]) + hot * 0.72 * seen * fit[..., None]
        picture = picture * (1 - glow) + hot * glow
    picture = picture * (1 - ring * (1 - seen)) + hot * ring * (1 - seen)
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


def scene():
    """Both bleeds at every size, and the size at which the stand-in detector first notices each."""
    head = drawn_head(SEED)
    detector = BrightSpotDetector()
    alarm = pick_threshold(detector, [drawn_head(SEED, grain=g) for g in range(1, 21)])
    read = detector(head)
    print("clear drawing", round(read(head.hu), 2), "alarm", round(alarm, 2))
    sizes = np.geomspace(0.1, 30, 58)
    out = []
    for bleed in two_bleeds(head):
        frames = []
        for ml in sizes:
            hu = bleed.plant(ml)
            share = np.zeros(head.hu.shape, np.float32)
            share[bleed.box] = bleed.share(ml)
            frames.append((hu[MIDDLE], share[MIDDLE], read(hu) > alarm))
        first = next((i for i, f in enumerate(frames) if f[2]), None)
        print(bleed.kind, "noticed at", None if first is None else round(sizes[first], 2), "ml")
        out.append((frames, first))
    return sizes, out


def number(ml):
    return f"{ml:.1f}" if ml < 10 else f"{ml:.0f}"


def frame(sizes, pair, i, since):
    page = Image.new("RGB", (W, H), PAGE)
    draw = ImageDraw.Draw(page)
    draw.text((64, 92), "Blindspot", INK, font(104, "Bold"))
    draw.text((68, 226), "The AI says “all clear”.", INK, font(37, "Regular"))
    draw.text((68, 274), "What could it have missed?", INK, font(37, "Regular"))
    draw.text((68, 408), "Blood planted in each head", QUIET, font(25, "Regular"))
    text = number(sizes[i])
    draw.text((64, 436), text, INK, font(96, "SemiBold"))
    draw.text((64 + draw.textlength(text, font(96, "SemiBold")) + 14, 482), "ml", QUIET, font(44, "Regular"))
    left, right, y = 68, 470, 574
    draw.rounded_rectangle((left, y, right, y + 6), 3, (38, 46, 56))
    end = left + (right - left) * np.log(sizes[i] / sizes[0]) / np.log(sizes[-1] / sizes[0])
    draw.rounded_rectangle((left, y, max(end, left + 6), y + 6), 3, INK)
    draw.text((68, 640), "Drawn heads and a simple stand-in AI", (104, 115, 127), font(21, "Regular"))
    for (frames, first), centre, name in zip(pair, (806, 1330), ("Deep in the brain", "Along the skull"), strict=True):
        seen = 0 if first is None or i < first else min((i - first + since + 1) / 4, 1)
        picture = head_picture(*frames[i][:2], seen)
        page.paste(picture, (centre - picture.width // 2, 6))
        draw.text((centre, 622), name, INK, font(27, "SemiBold"), anchor="ma")
        words = f"AI noticed at {number(sizes[first])} ml" if seen else "AI sees nothing"
        draw.text((centre, 658), words, HOT if seen else QUIET, font(27, "Regular"), anchor="ma")
    return page


if __name__ == "__main__":
    sizes, pair = scene()
    last = len(sizes) - 1
    order = [(0, 0)] * 6 + [(i, 0) for i in range(len(sizes))] + [(last, 9)] * 22
    movie = [frame(sizes, pair, i, since) for i, since in order]
    movie[0].save(
        IMAGES / "banner.webp", save_all=True, append_images=movie[1:], duration=85, loop=0, quality=78, method=4
    )
    # The still shows the moment that makes the point: one bleed noticed, the same amount elsewhere not.
    still = frame(sizes, pair, max((pair[1][1] or last) - 3, 0), 9)
    still.save(IMAGES / "banner-still.webp", quality=92)
    preview = Image.new("RGB", (1280, 640), PAGE)
    small = still.resize((1280, 576), Image.LANCZOS)
    preview.paste(small, (0, 32))
    preview.save(IMAGES / "preview.png")
