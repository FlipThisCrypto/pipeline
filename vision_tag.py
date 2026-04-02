#!/usr/bin/env python3
"""
Tag ChiaCrab images using local Moondream vision model.
Zero token cost. Uses Ollama on local GPU.
"""
import json
import base64
import ollama
from pathlib import Path

PALETTE = [
    "Obsidian Black", "Steel Gray", "Pearl White",
    "Crimson Red", "Hot Orange", "Golden Yellow",
    "Lime Green", "Emerald Green", "Electric Teal",
    "Ocean Blue", "Royal Blue", "Royal Purple",
    "Magenta", "Coral Pink", "Dark Teal", "Dark Navy",
]

OUTLINE_STYLES = ["Clean Black", "Gold", "Chrome Silver", "Deep Navy", "Bronze", "Neon Green"]
LIGHTING_MOODS = ["Soft Studio", "Dramatic Side", "Cool Blue Underwater", "Warm Sunset", "Rim With Soft Fill", "Neon Glow"]

import random
random.seed(787)

def closest_palette(text):
    """Map free-form color description to closest palette name."""
    text = text.lower().strip()
    
    mapping = {
        "black": "Obsidian Black", "dark": "Obsidian Black",
        "gray": "Steel Gray", "grey": "Steel Gray", "silver": "Steel Gray",
        "white": "Pearl White", "cream": "Pearl White", "ivory": "Pearl White",
        "red": "Crimson Red", "crimson": "Crimson Red", "dark red": "Crimson Red",
        "orange": "Hot Orange", "amber": "Hot Orange",
        "yellow": "Golden Yellow", "gold": "Golden Yellow",
        "lime": "Lime Green", "bright green": "Lime Green", "neon green": "Lime Green",
        "green": "Emerald Green", "emerald": "Emerald Green",
        "teal": "Electric Teal", "cyan": "Electric Teal", "aqua": "Electric Teal",
        "blue": "Ocean Blue", "ocean": "Ocean Blue", "turquoise": "Electric Teal",
        "navy": "Dark Navy", "dark blue": "Dark Navy", "royal blue": "Royal Blue",
        "purple": "Royal Purple", "violet": "Royal Purple", "indigo": "Royal Purple",
        "magenta": "Magenta", "pink": "Coral Pink", "hot pink": "Magenta",
        "coral": "Coral Pink", "salmon": "Coral Pink",
    }
    
    for key, val in sorted(mapping.items(), key=lambda x: -len(x[0])):
        if key in text:
            return val
    return "Steel Gray"


def tag_image(img_path):
    img_bytes = Path(img_path).read_bytes()
    img_b64 = base64.b64encode(img_bytes).decode()

    def ask(prompt):
        r = ollama.generate(model="llava:7b", prompt=prompt, images=[img_b64])
        return r["response"].strip()

    bg_raw   = ask("What color is the background of this image? One or two words only.")
    body_raw = ask("What color is the main body of the crab? One or two words only.")
    eye_raw  = ask("What color are the glowing eyes or pupils of the crab? One or two words only.")

    return {
        "background": closest_palette(bg_raw),
        "body":       closest_palette(body_raw),
        "eyes":       closest_palette(eye_raw),
        "_raw":       {"bg": bg_raw, "body": body_raw, "eyes": eye_raw},
    }


def update_json(json_path, colors):
    with open(json_path) as f:
        data = json.load(f)

    data["attributes"] = [
        {"trait_type": "Background", "value": colors["background"]},
        {"trait_type": "Body Color", "value": colors["body"]},
        {"trait_type": "Eye Color",  "value": colors["eyes"]},
    ]
    # Remove old rendered_colors if present
    data.pop("rendered_colors", None)

    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="./output/batch_100")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end",   type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.dir)
    for i in range(args.start, args.end + 1):
        img_path  = out_dir / f"chiacrab_{i:05d}.png"
        json_path = out_dir / f"chiacrab_{i:05d}.json"
        if not img_path.exists():
            print(f"  #{i:4d}: SKIP (no image)")
            continue

        colors = tag_image(img_path)
        print(f"  #{i:4d}: bg={colors['background']:<18} body={colors['body']:<18} eyes={colors['eyes']} | raw: {colors['_raw']}")

        if not args.dry_run:
            update_json(json_path, colors)

    print(f"\nDone. {'(dry run)' if args.dry_run else 'JSON files updated.'}")
