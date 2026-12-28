"""Make app/assets/photo-chest.png for ?chest=photo: her sheet's chest as a ratio to its own broad tone
(128 = no change), so the collarbones, shade and grain carry over without the photo's light or colour.
The crop matches the mapping in app/claudia.js: sheet pixels (230,760) to (690,1080) of the 900x1123 portrait."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

assets = Path(__file__).resolve().parents[1] / 'app' / 'assets'
x0, y0, w, h = 230, 760, 460, 320
sheet = np.asarray(Image.open(assets / 'ref.jpg').convert('RGB').resize((900, 1123)), float)[y0:y0 + h, x0:x0 + w]
skin = binary_erosion((sheet[..., 0] - sheet[..., 2] > 22) & (sheet[..., 0] < 235), iterations=5)
lin, m = (sheet / 255) ** 2.2, skin.astype(float)[..., None]
blur = lambda z, s: gaussian_filter(z, (s, s, 0))
trend = blur(lin * m, 26) / np.maximum(blur(m, 26), 1e-4)
ratio = blur(np.where(skin[..., None], lin / np.maximum(trend, 1e-3), 1), .6)
y = np.arange(h)[:, None, None] + y0
soft = np.clip(gaussian_filter(m[..., 0], 4), 0, 1)[..., None] * np.clip((y - 815) / 35, 0, 1) * np.clip((h + y0 - y) / 40, 0, 1)
ratio = 1 + (np.clip(ratio, .7, 1.3) - 1) * soft
Image.fromarray(np.clip(ratio * 128, 0, 255).astype(np.uint8)).save(assets / 'photo-chest.png', optimize=True)

# skin-grain.png: a seamless tile of the grain and mottling low on the sheet's chest, for the rest of her skin.
# 256 px of the tile is 256 sheet px, about 9 cm on her. 128 = no change.
src = np.asarray(Image.open(assets / 'ref.jpg').convert('RGB').resize((900, 1123)), float)[936:1004, 392:542]
lin = (src / 255) ** 2.2
detail = lin / np.maximum(blur(lin, 9), 1e-3) - 1
rng, N, ph, pw = np.random.default_rng(7), 256, 36, 36
window = (np.sin(np.pi * (np.arange(ph) + .5) / ph)[:, None] * np.sin(np.pi * (np.arange(pw) + .5) / pw))[..., None]
tile, weight = np.zeros((N, N, 3)), np.zeros((N, N, 1))
for gy in range(0, N, ph // 2):
    for gx in range(0, N, pw // 2):
        sy, sx = rng.integers(0, detail.shape[0] - ph), rng.integers(0, detail.shape[1] - pw)
        patch = np.rot90(detail[sy:sy + ph, sx:sx + pw], rng.integers(4))     # turned at random, or the grain runs in lines
        patch = patch - patch.mean((0, 1))
        jy, jx = rng.integers(-6, 7, 2)
        rows, cols = (np.arange(ph) + gy + jy) % N, (np.arange(pw) + gx + jx) % N
        tile[np.ix_(rows, cols)] += patch * window
        weight[np.ix_(rows, cols)] += window ** 2
tile /= np.sqrt(np.maximum(weight, 1e-6))          # overlapped patches keep the grain's contrast
tile -= tile.mean((0, 1))
Image.fromarray(np.clip((1 + tile) * 128, 0, 255).astype(np.uint8)).save(assets / 'skin-grain.png', optimize=True)
print('grain contrast', tile.std((0, 1)))
