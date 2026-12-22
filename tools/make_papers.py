"""Generate the seamless cold-press paper tile in the invitation's paper colour (#faf9f7).

Run: python3 tools/make_papers.py   -> writes assets/paper/coldpress.jpg
All noise is built in the frequency domain so every tile wraps perfectly.
"""
import numpy as np
from PIL import Image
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


# Cold-press watercolour paper: small embossed tooth under a raking light.
# High-passed so only the fine texture remains (no large shadowy patches).
h = band(N, 35, 90) + 0.5 * band(N, 90, 200)
tooth = emboss(h) * 3.0
save("coldpress", tooth - blur(tooth, 10))
