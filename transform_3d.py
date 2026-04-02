#!/usr/bin/env python3
"""
ChiaCrabs 3D Transformer
Takes flat pixel-art crabs and transforms them into 3D toy-style renders
using Juggernaut XL img2img pipeline. Saves matching JSON metadata per crab.

Usage:
  python3 transform_3d.py --input ./output/images --output ./output/3d --count 10
"""

import argparse
import json
import random
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image
from pathlib import Path

MODEL_PATH = "/home/coolrunningsagain/ComfyUI/models/checkpoints/Juggernaut_XL_v9.safetensors"

BACKGROUNDS = [
    "coral reef", "deep ocean", "kelp forest", "sandy seafloor",
    "tropical reef", "ocean floor", "underwater cavern",
    "sea grass meadow", "rocky reef", "sunlit shallows",
    "dark abyss", "moonlit ocean surface"
]

BODY_COLORS = [
    "crimson red", "ocean blue", "lime green", "golden yellow",
    "royal purple", "hot orange", "turquoise", "magenta",
    "pearl white", "obsidian black", "coral pink", "electric teal"
]

EYE_STYLES = [
    "glowing neon eyes", "jewel-like gemstone eyes", "matte black eyes",
    "reflective chrome eyes", "deep red ruby eyes", "golden amber eyes",
    "icy blue crystal eyes", "bioluminescent eyes"
]

OUTLINE_COLORS = [
    "clean black outlines", "gold beveled outlines", "chrome silver outlines",
    "deep navy outlines", "neon green outlines", "bronze outlines"
]

LIGHTING_MOODS = [
    "soft studio lighting", "dramatic side lighting", "neon glow lighting",
    "warm sunset lighting", "cool blue underwater lighting", "rim lighting with soft fill"
]

BASE_PROMPT = (
    "REFERENCE crab IMAGE PRIORITY. Exact match. "
    "Same silhouette, proportions, claws, legs, eyes, and top grid. No changes. "
    "Rigid, blocky, angular shapes. No smoothing. "
    "{body_color} glossy plastic designer toy. {outline_color}. "
    "{eye_style}. "
    "Front view, centered, orthographic, 1:1. "
    "{lighting_mood}, subtle contact shadow. "
    "{background}, minimal. "
    "4k, sharp."
)

NEGATIVE = (
    "stylization, deformation, extra curves, asymmetry, "
    "flat, 2D, sketch, painting, watermark, text, blurry, low quality"
)

def rgb_to_name(rgb):
    """Map an RGB tuple to a human-readable color name."""
    import colorsys
    r, g, b = [x / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h_deg = h * 360
    if v < 0.18: return "Obsidian Black"
    if v > 0.88 and s < 0.12: return "Pearl White"
    if s < 0.12: return "Steel Gray"
    if h_deg < 15 or h_deg >= 345: return "Crimson Red"
    elif h_deg < 35: return "Hot Orange"
    elif h_deg < 58: return "Golden Yellow"
    elif h_deg < 85: return "Lime Green"
    elif h_deg < 155: return "Emerald Green"
    elif h_deg < 190: return "Electric Teal"
    elif h_deg < 215: return "Ocean Blue"
    elif h_deg < 255: return "Royal Blue"
    elif h_deg < 285: return "Royal Purple"
    elif h_deg < 320: return "Magenta"
    elif h_deg < 345: return "Coral Pink"
    return "Unknown"

def sample_avg(img, x1_pct, y1_pct, x2_pct, y2_pct):
    w, h = img.size
    region = img.crop((int(w*x1_pct), int(h*y1_pct), int(w*x2_pct), int(h*y2_pct))).convert('RGB')
    pixels = list(region.getdata())
    avg = tuple(sum(c[i] for c in pixels) // len(pixels) for i in range(3))
    return avg

def analyze_rendered_colors(img):
    """Sample key regions of the rendered crab to get actual colors."""
    # Background: multiple corners averaged (away from crab center)
    bg_samples = [
        sample_avg(img, 0.01, 0.01, 0.12, 0.12),  # top-left
        sample_avg(img, 0.88, 0.01, 0.99, 0.12),  # top-right
        sample_avg(img, 0.01, 0.88, 0.12, 0.99),  # bottom-left
    ]
    bg_rgb = tuple(sum(s[i] for s in bg_samples) // 3 for i in range(3))

    # Body: center mass of the crab (avoid eye area at top, legs at bottom)
    body_rgb = sample_avg(img, 0.35, 0.42, 0.65, 0.65)

    # Eyes: upper center strip
    eye_rgb  = sample_avg(img, 0.38, 0.22, 0.62, 0.38)

    return {
        "background": rgb_to_name(bg_rgb),
        "body":       rgb_to_name(body_rgb),
        "eyes":       rgb_to_name(eye_rgb),
    }

def load_pipeline():
    print("Loading Juggernaut XL v9...")
    pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
        MODEL_PATH,
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe = pipe.to("cuda:0")
    pipe.enable_attention_slicing()
    print("Model loaded.")
    return pipe

def transform_crab(pipe, input_path: Path, output_path: Path, json_path: Path):
    # Pick traits
    background    = random.choice(BACKGROUNDS)
    body_color    = random.choice(BODY_COLORS)
    eye_style     = random.choice(EYE_STYLES)
    outline_color = random.choice(OUTLINE_COLORS)
    lighting_mood = random.choice(LIGHTING_MOODS)

    prompt = BASE_PROMPT.format(
        background=background,
        body_color=body_color,
        eye_style=eye_style,
        outline_color=outline_color,
        lighting_mood=lighting_mood,
    )

    template_path = Path(__file__).parent / "assets" / "base_crab_template.png"
    init_image = Image.open(template_path).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE,
        image=init_image,
        strength=0.70,
        guidance_scale=10,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(787),
    )
    img = result.images[0]
    img.save(output_path, "PNG")

    # Analyze actual rendered colors from pixels
    actual = analyze_rendered_colors(img)

    # Save JSON using ACTUAL rendered pixel colors as attributes
    nft_id = input_path.stem.split('_')[-1].lstrip('0') or '0'
    traits = {
        "name": f"ChiaCrab #{nft_id}",
        "description": "A unique 3D collectible crab on the Chia blockchain.",
        "format": "CHIP-0021",
        "series_number": int(nft_id),
        "series_total": 10000,
        "attributes": [
            {"trait_type": "Background",    "value": actual["background"]},
            {"trait_type": "Body Color",    "value": actual["body"]},
            {"trait_type": "Eye Color",     "value": actual["eyes"]},
            {"trait_type": "Outline Style", "value": outline_color.replace(" outlines", "").replace(" beveled", "").title()},
            {"trait_type": "Lighting",      "value": lighting_mood.replace(" lighting", "").title()},
        ]
    }
    with open(json_path, "w") as f:
        json.dump(traits, f, indent=2)

    print(f"  Saved: {output_path.name} | body={actual['body']} | bg={actual['background']} | eyes={actual['eyes']}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="./output/images", help="Input directory of flat crabs")
    parser.add_argument("--output", default="./output/3d",     help="Output directory for 3D crabs")
    parser.add_argument("--count",  type=int, default=None,    help="Max crabs to process (default: all)")
    args = parser.parse_args()

    in_dir  = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(in_dir.glob("chiacrab_*.png"))
    if args.count:
        images = images[:args.count]

    print(f"Transforming {len(images)} crabs...")
    pipe = load_pipeline()

    for img_path in images:
        out_path  = out_dir / img_path.name
        json_path = out_dir / (img_path.stem + ".json")
        if out_path.exists():
            print(f"  Skipping {img_path.name} (already done)")
            continue
        transform_crab(pipe, img_path, out_path, json_path)

    print(f"\nDone. {len(images)} crabs in {out_dir}/")

if __name__ == "__main__":
    main()
