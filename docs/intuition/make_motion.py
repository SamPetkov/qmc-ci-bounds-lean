"""Animate the unit-integral monomial term of the analytic witness family.

Run python make_motion.py with Pillow installed. Output goes beside this file.
"""
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BG = "#0B192B"
WHITE = "#FFF3DF"
MUTED = "#A6BED2"
TEAL = "#51E0C0"
GOLD = "#FFC563"
CORAL = "#FF8676"
LINE = "#29465F"
PANEL = "#11273C"
S = 2


@lru_cache(None)
def font(size, bold):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else (
        "segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, S * size)
        except OSError:
            pass
    raise OSError("Please install Segoe UI or DejaVu Sans.")


def mix(a, b, t):
    def channel(i):
        x, y = int(a[i:i+2], 16), int(b[i:i+2], 16)
        return round(x + t * (y - x))
    return tuple(channel(i) for i in (1, 3, 5))


def scaled(*args):
    return tuple(round(x * S) for x in args)


class Frame:
    def __init__(self):
        self.art = Image.new("RGB", scaled(840, 420), BG)
        self.draw = ImageDraw.Draw(self.art)

    def text(self, x, y, msg, size=18, color=WHITE, bold=False, align="m"):
        self.draw.text(scaled(x, y), msg, fill=color, font=font(size, bold),
                       anchor=align + "m")

    def box(self, x, y, w, h, color, radius=6):
        self.draw.rounded_rectangle(scaled(x, y, x + w, y + h),
                                    radius=round(radius * S), fill=color)

    def dot(self, x, y, radius, color):
        self.draw.ellipse(scaled(x - radius, y - radius,
                                 x + radius, y + radius), fill=color)

    def line(self, x, y, x2, y2, color=LINE, width=1):
        self.draw.line(scaled(x, y, x2, y2), fill=color, width=round(S * width))

    def image(self):
        return self.art.resize((840, 420), Image.Resampling.LANCZOS)


def save(frames, duration):
    # A common palette keeps static text steady across frames.
    colors = [mix(BG, c, k / 31) for c in
              (WHITE, MUTED, TEAL, GOLD, CORAL, LINE, PANEL, "#5990B3")
              for k in range(32)]
    pal = Image.new("P", (1, 1))
    pal.putpalette([v for color in colors for v in color])
    images = [f.image().quantize(palette=pal, dither=Image.Dither.NONE)
              for f in frames]
    images[0].save(Path(__file__).with_name("motion.gif"), save_all=True,
                   append_images=images[1:], loop=0, duration=duration,
                   optimize=True, disposal=1)


# These are three fixed digital shifts of {0, 1/4, 1/2, 3/4}.
# The leading two bits and the shift have disjoint support.
SETS = [tuple((4 * i + shift) / 16 for i in range(4)) for shift in (1, 2, 3)]
COLORS = (TEAL, GOLD, CORAL)


def spike(n, x):
    return (n + 1) * x ** n


def means(n):
    return [sum(spike(n, x) for x in group) / len(group) for group in SETS]


def frame(n):
    f = Frame()
    f.text(30, 34, "One extra unit of area", 28, WHITE, True, "l")
    f.text(31, 69, "Add (N + 1) xᴺ to the integrand", 19, MUTED, False, "l")
    f.box(654, 21, 156, 53, PANEL, 12)
    f.text(732, 46, f"N = {n}", 22, GOLD, True)
    f.line(30, 94, 810, 94)
    f.text(32, 121, "Added height", 18, WHITE, True, "l")
    f.text(470, 121, "Peak follows N + 1", 16, MUTED, False, "r")

    x0, y0, w, h = 70, 295, 398, 141
    for v in (0, 0.5, 1):
        y = y0 - v * h
        f.line(x0, y, x0 + w, y)
        f.text(55, y, f"{v * (n + 1):g}", 16, MUTED, False, "r")
    for v in (0, 0.25, 0.5, 0.75, 1):
        x = x0 + w * v
        f.line(x, y0 - h, x, 388, LINE)
        f.text(x, 314, f"{v:g}", 15, MUTED)
    values = [i / (S * w) for i in range(S * w + 1)]
    curve = [scaled(x0 + w * x, y0 - h * spike(n, x) / (n + 1)) for x in values]
    f.draw.polygon(curve + [scaled(x0 + w, y0)], fill=LINE)
    f.draw.line(curve, fill=WHITE, width=3 * S)
    f.dot(x0 + w, y0 - h, 4, WHITE)

    for i, (points, color) in enumerate(zip(SETS, COLORS)):
        y = 340 + 21 * i
        f.text(42, y, "ABC"[i], 16, color, True)
        f.line(x0, y, x0 + w, y)
        for x in points:
            xp = x0 + x * w
            yp = y0 - h * spike(n, x) / (n + 1)
            f.dot(xp, y, 4, color)
            f.dot(xp, yp, 5, BG)
            f.dot(xp, yp, 4, color)

    f.box(501, 107, 309, 293, PANEL, 15)
    f.text(521, 135, "Change in each mean", 19, WHITE, True, "l")
    left, unit = 523, 158
    target = left + unit
    f.text(target, 173, "True change = 1", 16, WHITE, True)
    for y in range(193, 381, 8):
        f.line(target, y, target, y + 4, MUTED, 1.5)
    for i, (value, color) in enumerate(zip(means(n), COLORS)):
        y = 229 + i * 69
        assert 0 < value < 1.60
        f.text(left, y - 22, "ABC"[i], 18, color, True, "l")
        label = f"{value:.3f}" if value >= 0.001 else "< 0.001"
        f.text(787, y - 22, label, 17, color, True, "r")
        f.line(left, y, left + 265, y, LINE, 7)
        x = left + value * unit
        f.line(left, y, x, y, color, 7)
        f.dot(x, y, 6, color)
    return f


if __name__ == "__main__":
    assert max(means(96)) < 0.06
    assert max(means(192)) < 0.001
    # Change the integer degree more slowly for the low-degree curves.
    degrees = [*range(1, 27), *range(27, 62, 2), *range(64, 193, 4)]
    sequence = degrees + degrees[-2:0:-1]
    save((frame(n) for n in sequence),
         [1100 if n in (1, 192) else 70 for n in sequence])
