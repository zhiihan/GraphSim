"""The colors of the graphsim-wasm app, so drawings here look like drawings there.

Ported from ``src/app/palette.ts`` of graphsim-wasm: one hue per cycle of vertex
operators under the S gate, darker with each S.
"""

from __future__ import annotations

import math

# The cycles of VOPs under S: IA -> YB -> ZA -> XB -> IA, and so on.
S_CYCLES = [
    ["IA", "YB", "ZA", "XB"],
    ["IB", "XA", "ZB", "YA"],
    ["YF", "XC", "ZF", "IC"],
    ["YC", "IF", "ZC", "XF"],
    ["ID", "ZE", "YD", "XE"],
    ["YE", "ZD", "IE", "XD"],
]

# One (hue, chroma, lightness of the darkest shade) per cycle: the logo's
# blue, violet, teal, amber, cerulean and emerald.
_LOGO_HUES = [
    (260.5, 0.217, 0.555),
    (293.0, 0.247, 0.54),
    (195.5, 0.157, 0.58),
    (80.5, 0.165, 0.78),
    (228.0, 0.187, 0.57),
    (163.0, 0.127, 0.6),
]

ZX_COLORS = {"z": "#d8f8d8", "x": "#e8a5a5", "edge": "#0088ff"}
NOISE_COLORS = {"error": "#f59e0b", "lost": "#9ca3af"}


def _oklch_to_linear(
    lightness: float, c: float, h: float
) -> tuple[float, float, float]:
    a = c * math.cos(math.radians(h))
    b = c * math.sin(math.radians(h))
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3
    return (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.707614701 * s_,
    )


def _from_linear(v: float) -> float:
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def oklch(lightness: float, c: float, h: float) -> str:
    """OKLCH as ``#rrggbb``, lowering the chroma until it fits in sRGB."""

    def in_gamut(rgb):
        return all(-1e-4 <= v <= 1 + 1e-4 for v in rgb)

    rgb = _oklch_to_linear(lightness, c, h)
    if not in_gamut(rgb):
        lo, hi = 0.0, c
        for _ in range(20):
            mid = (lo + hi) / 2
            if in_gamut(_oklch_to_linear(lightness, mid, h)):
                lo = mid
            else:
                hi = mid
        rgb = _oklch_to_linear(lightness, lo, h)
    return "#" + "".join(
        f"{round(min(1.0, max(0.0, _from_linear(v))) * 255):02x}" for v in rgb
    )


def _by_cycle(
    hues: list[tuple[float, float, float]], light: float = 0.86
) -> dict[str, str]:
    vop = {}
    for cycle, (h, c, dark) in zip(S_CYCLES, hues, strict=True):
        for pos, name in enumerate(cycle):
            t = pos / (len(cycle) - 1)
            vop[name] = oklch(light + (dark - light) * t, c * (0.7 + 0.3 * t), h)
    return vop


def _grey_ramps() -> dict[str, str]:
    ends = {"I": (0.97, 0.55), "X": (0.9, 0.48), "Y": (0.83, 0.41), "Z": (0.76, 0.34)}
    vop = {}
    for family, (light, dark) in ends.items():
        for i, shade in enumerate("ABCDEF"):
            vop[family + shade] = oklch(light + (dark - light) * i / 5, 0.0, 0.0)
    return vop


class Theme:
    """Colors for one drawing: a fill for each VOP, and the rest."""

    def __init__(self, vop, edge, border, background):
        self.vop = vop
        self.edge = edge
        self.border = border
        self.background = background


THEMES = {
    "structure": Theme(_by_cycle(_LOGO_HUES), "#94a3b8", "#334155", "#ffffff"),
    "dark": Theme(
        _by_cycle([(h, c, d + 0.08) for h, c, d in _LOGO_HUES], 0.9),
        "#64748b",
        "#e2e8f0",
        "#0f172a",
    ),
    "mono": Theme(_grey_ramps(), "#555555", "#000000", "#ffffff"),
}


def _luminance(hexcolor: str) -> float:
    n = int(hexcolor[1:], 16)

    def lin(c):
        v = c / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = lin((n >> 16) & 255), lin((n >> 8) & 255), lin(n & 255)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_color_on(fill: str) -> str:
    """Black or white, whichever is easier to read on ``fill``."""
    lum = _luminance(fill)

    def contrast(a, b):
        return (max(a, b) + 0.05) / (min(a, b) + 0.05)

    return "#ffffff" if contrast(lum, 1.0) > contrast(lum, 0.0080) else "#111111"
