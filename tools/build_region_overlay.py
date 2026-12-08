import os
import numpy as np
from PIL import Image, ImageFilter

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(base, "raw_mld", "wmaparea.bin"), "rb") as f:
    wdata = f.read()

# 3 layers of 24 rows x 28 cols = 672 bytes each (2016 total!)
layers = np.frombuffer(wdata, dtype=np.uint8).reshape((3, 24, 28))
mid = layers[1]  # Mid Sky (24 x 28)

# Print 24x28 Mid Sky so we verify orientation
chars = "0123456789ABCDEF"
print("Mid Sky 24x28:")
for r in range(24):
    print(f"r{r:02d}: " + "".join(chars[b] for b in mid[r]))

# Distinct translucent territory palette for Region IDs 0..15
PAL = {
    0:  (70,  150, 245, 38),   # Mid Ocean (Azure)
    1:  (205, 240, 255, 72),   # Lands of Ice (Glacier White)
    2:  (245, 200,  70, 72),   # Valua (Imperial Gold/Yellow)
    3:  (240, 140,  60, 72),   # Nasr (Desert Amber/Red)
    4:  (70,  215, 115, 72),   # Ixa'taka (Emerald Green)
    5:  (95,  175, 255, 72),   # Yafutoma (Cerulean Blue)
    6:  (170, 120, 255, 72),   # Dark Rift / Purple
    7:  (255, 100, 160, 75),   # Vortex / Soltis
    8:  (130, 110, 220, 68),
    9:  (120, 220, 210, 68),
    10: (240, 180, 110, 68),
    11: (255, 255, 255, 55),
    12: (60,  120, 210, 42),   # South Ocean
    13: (220, 160,  90, 58),
    14: (100, 200, 140, 58),
    15: (100,  90, 140, 58),   # Sky Rifts / Storm Walls
}

# Build high-res RGBA texture (560 x 480) with crisp territory border lines!
scale = 20
H, W = 24 * scale, 28 * scale
rgba = np.zeros((H, W, 4), dtype=np.uint8)

for r in range(24):
    for c in range(28):
        rid = int(mid[r, c])
        color = PAL.get(rid, (128, 128, 128, 40))
        y0, y1 = r * scale, (r + 1) * scale
        x0, x1 = c * scale, (c + 1) * scale
        rgba[y0:y1, x0:x1] = color

        # Draw crisp subtle border where region ID changes
        border = (255, 255, 255, 130)
        if r > 0 and mid[r - 1, c] != rid:
            rgba[y0:y0+2, x0:x1] = border
        if r < 23 and mid[r + 1, c] != rid:
            rgba[y1-2:y1, x0:x1] = border
        if c > 0 and mid[r, c - 1] != rid:
            rgba[y0:y1, x0:x0+2] = border
        if c < 27 and mid[r, c + 1] != rid:
            rgba[y0:y1, x1-2:x1] = border

img = Image.fromarray(rgba, "RGBA")
# Flip horizontally or vertically to match our world coordinate system (X: +8400 West -> -8400 East, Z: -7200 South -> +7200 North)
out_p = os.path.join(base, "web", "data", "regions_overlay.png")
img.save(out_p)
print(f"Saved {out_p} ({img.size})")
