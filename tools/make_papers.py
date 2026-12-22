"""Generate seamless paper-texture tiles in the invitation's paper colour (#faf9f7).

Run: python3 tools/make_papers.py   -> writes assets/paper/<name>.jpg
All noise is built in the frequency domain so every tile wraps perfectly.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path

BASE = np.array([250, 249, 247], dtype=np.float32)   # #faf9f7
WARM = np.array([0.0, 0.25, 0.9], dtype=np.float32)  # darker areas drift slightly warm
N = 768                                               # tile px (shown at 384 css px -> crisp on 2x screens)
OUT = Path(__file__).resolve().parent.parent / "assets" / "paper"
rng = np.random.default_rng(22)


def band(n, lo, hi, aniso=(1.0, 1.0)):
    """Periodic noise with energy between spatial frequencies lo..hi (cycles per tile)."""
    f = np.fft.fft2(rng.standard_normal((n, n)))
    ky = np.fft.fftfreq(n)[:, None] * n * aniso[0]
    kx = np.fft.fftfreq(n)[None, :] * n * aniso[1]
    r = np.sqrt(kx**2 + ky**2)
    mask = np.exp(-((np.log(r + 1e-9) - np.log(np.sqrt(lo * hi))) ** 2) / (2 * (np.log(hi / lo) / 2) ** 2))
    mask[0, 0] = 0
    out = np.real(np.fft.ifft2(f * mask))
    return out / out.std()


def fibers(n, count, length, width, seed):
    """Short curved fibres drawn with wraparound. Returns -1..1 map (light and dark fibres)."""
    r = np.random.default_rng(seed)
    img = Image.new("F", (n, n), 0.0)
    d = ImageDraw.Draw(img)
    for _ in range(count):
        x, y = r.uniform(0, n, 2)
        ang = r.uniform(0, np.pi)
        L = r.uniform(*length)
        curve = r.uniform(-0.6, 0.6)
        val = r.choice([-1.0, 1.0]) * r.uniform(0.4, 1.0)
        pts = []
        for t in np.linspace(0, 1, 12):
            a = ang + curve * t
            pts.append((x + np.cos(a) * L * t, y + np.sin(a) * L * t))
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                d.line([(px + ox, py + oy) for px, py in pts], fill=val, width=width)
    return blur(np.asarray(img, dtype=np.float32), 0.6)


def blur(a, sigma):
    """Periodic gaussian blur via FFT."""
    n = a.shape[0]
    k = np.fft.fftfreq(n)
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * g))


def emboss(h, light=(-1.0, -1.2)):
    """Shade a periodic height map with a raking light (np.roll keeps it seamless)."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    s = gx * light[0] + gy * light[1]
    return s / s.std()


def save(name, lum):
    """lum: per-pixel brightness offset in 0-255 units (negative = darker)."""
    lum = lum - lum.mean() * 0.5                     # keep average close to the base colour
    dark = np.clip(-lum, 0, None)[..., None]
    rgb = BASE[None, None, :] + lum[..., None] - dark * WARM[None, None, :] * 0.35
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(OUT / f"{name}.jpg", quality=88, optimize=True, progressive=True)
    print(f"{name:10s} mean={rgb.reshape(-1,3).mean(0).round(1)}  {(OUT / f'{name}.jpg').stat().st_size // 1024} KB")


grain = band(N, 150, 380)

# 1. Fine grain: close to what the invitation uses
save("grain", grain * 2.2)

# 2. Cotton rag: soft cloudy formation, fine tooth, scattered fibres
save("cotton", band(N, 2, 10) * 2.6 + band(N, 12, 40) * 1.3 + grain * 1.6 + fibers(N, 260, (8, 26), 1, 1) * 3.0)

# 3. Laid paper: fine horizontal laid lines + faint vertical chain lines every ~1 inch
y = np.arange(N)[:, None]
x = np.arange(N)[None, :]
wob = band(N, 3, 8) * 0.8
laid = np.sin(2 * np.pi * (y + wob) / (N / 256)) * (0.8 + 0.3 * band(N, 4, 16))
chain = np.exp(-(((x + wob * 2) % (N / 8)) - N / 16) ** 2 / (2 * 2.5**2))
save("laid", laid * 1.4 - chain * 3.2 + band(N, 2, 8) * 1.6 + grain * 1.3)

# 4. Linen: woven crosshatch with irregular threads
tx = np.sin(2 * np.pi * x / (N / 192) + band(N, 20, 60, (0.15, 1)) * 0.9)
ty = np.sin(2 * np.pi * y / (N / 192) + band(N, 20, 60, (1, 0.15)) * 0.9)
slub = band(N, 6, 30, (0.05, 1)) * 0.6 + band(N, 6, 30, (1, 0.05)) * 0.6
save("linen", (tx * (1 + 0.5 * band(N, 4, 12)) + ty) * 1.25 + slub * 1.6 + grain * 1.0)

# 5. Cold-press watercolour paper: embossed tooth under a raking light
h = band(N, 35, 90) + 0.5 * band(N, 90, 200)
save("coldpress", emboss(h) * 3.0 + band(N, 2, 8) * 1.2)

# 6. Vellum: barely-there mottling, smooth surface
save("vellum", band(N, 1.5, 6) * 2.0 + band(N, 8, 24) * 0.8 + grain * 0.7)
