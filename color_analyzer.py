#!/usr/bin/env python3
"""
LAB-space color analyzer for ChiaCrabs.
Uses k-means clustering on pixel regions + perceptual LAB distance to named palette.
Zero token cost. Runs locally on CPU.
"""
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from scipy.spatial import distance
import colorsys

# Named palette with RGB values
# Background palette: tuned to what Juggernaut actually renders (very dark cinematic tones)
BG_PALETTE = {
    "Deep Abyss":      (8,   29,  38),   # near-black teal
    "Dark Navy":       (4,   42,  83),   # very dark navy blue
    "Dark Teal":       (10,  69,  96),   # dark teal
    "Midnight":        (38,  44,  43),   # near-black neutral
    "Deep Ocean":      (31, 103, 121),   # darkish ocean blue
    "Charcoal":        (56,  72,  75),   # dark gray-teal
}

# Body/eye palette: full color range
PALETTE = {
    "Obsidian Black":  (15,  15,  15),
    "Steel Gray":      (120, 120, 120),
    "Pearl White":     (235, 230, 220),
    "Crimson Red":     (190, 30,  30),
    "Hot Orange":      (220, 100, 20),
    "Golden Yellow":   (210, 175, 30),
    "Lime Green":      (100, 200, 40),
    "Emerald Green":   (20,  150, 80),
    "Electric Teal":   (0,   185, 170),
    "Ocean Blue":      (30,  100, 190),
    "Royal Blue":      (40,  50,  190),
    "Royal Purple":    (110, 30,  180),
    "Magenta":         (200, 30,  160),
    "Coral Pink":      (220, 120, 110),
}

def rgb_to_lab(rgb):
    """Convert RGB (0-255) to LAB color space via XYZ."""
    r, g, b = [x / 255.0 for x in rgb]
    # Linearize
    r = r**2.2 if r > 0.04045 else r / 12.92
    g = g**2.2 if g > 0.04045 else g / 12.92
    b = b**2.2 if b > 0.04045 else b / 12.92
    # RGB to XYZ (D65)
    x = r * 0.4124 + g * 0.3576 + b * 0.1805
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = r * 0.0193 + g * 0.1192 + b * 0.9505
    # XYZ to LAB
    x, y, z = x / 0.9505, y / 1.0000, z / 1.0890
    def f(t): return t**(1/3) if t > 0.008856 else 7.787*t + 16/116
    L = 116 * f(y) - 16
    a = 500 * (f(x) - f(y))
    b_ = 200 * (f(y) - f(z))
    return (L, a, b_)

# Pre-compute LAB for both palettes
PALETTE_LAB = {name: rgb_to_lab(rgb) for name, rgb in PALETTE.items()}
BG_PALETTE_LAB = {name: rgb_to_lab(rgb) for name, rgb in BG_PALETTE.items()}

def nearest_color(rgb, use_bg_palette=False):
    """Find closest palette color using LAB distance."""
    lab = rgb_to_lab(rgb)
    pal = BG_PALETTE_LAB if use_bg_palette else PALETTE_LAB
    best_name = min(pal, key=lambda n: distance.euclidean(lab, pal[n]))
    return best_name

def dominant_color_in_region(img, x1p, y1p, x2p, y2p, n_clusters=3, use_bg=False):
    """Get dominant color in a region using k-means clustering."""
    w, h = img.size
    region = img.crop((int(w*x1p), int(h*y1p), int(w*x2p), int(h*y2p))).convert("RGB")
    pixels = np.array(region).reshape(-1, 3).astype(float)
    
    if len(pixels) < n_clusters:
        avg = tuple(pixels.mean(axis=0).astype(int))
        return nearest_color(avg, use_bg_palette=use_bg)
    
    km = KMeans(n_clusters=n_clusters, n_init=3, random_state=0)
    km.fit(pixels)
    
    counts = np.bincount(km.labels_)
    dominant_center = km.cluster_centers_[counts.argmax()]
    return nearest_color(tuple(dominant_center.astype(int)), use_bg_palette=use_bg)

def analyze_crab(img_path):
    """Analyze a crab image and return background, body, eye colors."""
    from collections import Counter
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    # Background: use bg-specific palette on three corners
    corners_bg = [
        dominant_color_in_region(img, 0.01, 0.01, 0.18, 0.18, use_bg=True),
        dominant_color_in_region(img, 0.82, 0.01, 0.99, 0.18, use_bg=True),
        dominant_color_in_region(img, 0.01, 0.82, 0.18, 0.99, use_bg=True),
    ]
    bg = Counter(corners_bg).most_common(1)[0][0]

    # Body: center mass of the crab (below eyes, above legs)
    body = dominant_color_in_region(img, 0.30, 0.45, 0.70, 0.70, n_clusters=4)

    # Eyes: find saturated pixels in upper-center region (avoids dark outlines)
    eye_region = img.crop((int(w*0.25), int(h*0.22), int(w*0.75), int(h*0.42))).convert("RGB")
    eye_pixels = np.array(eye_region, dtype=np.float32).reshape(-1, 3)

    saturated = []
    for px in eye_pixels:
        r, g, b = px[0]/255, px[1]/255, px[2]/255
        _, s, v = colorsys.rgb_to_hsv(r, g, b)
        if s >= 0.40 and v >= 0.35:
            saturated.append([px[0], px[1], px[2]])

    if saturated:
        sat_arr = np.array(saturated, dtype=np.float32)
        eye_avg = tuple(sat_arr.mean(axis=0).astype(int))
        eye = nearest_color(eye_avg)
    else:
        eye = "Obsidian Black"

    return {"background": bg, "body": body, "eyes": eye}


if __name__ == "__main__":
    # Test on a few crabs
    import sys
    from pathlib import Path
    
    test_dir = Path("./output/batch_100")
    for i in [1, 2, 3, 4, 5, 12, 13]:
        p = test_dir / f"chiacrab_{i:05d}.png"
        result = analyze_crab(p)
        print(f"#{i:3d}: bg={result['background']:<18} body={result['body']:<18} eyes={result['eyes']}")
