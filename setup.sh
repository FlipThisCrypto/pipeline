#!/bin/bash
# toy-render-pipeline setup
# Run this once after cloning on a new machine

set -e

echo "=== toy-render-pipeline setup ==="

# 1. Create venv
echo "Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# 3. Pull LLaVA via Ollama
echo "Pulling LLaVA vision model (requires Ollama installed)..."
if command -v ollama &> /dev/null; then
    ollama pull llava:7b
else
    echo "WARNING: Ollama not found. Install from https://ollama.com then run: ollama pull llava:7b"
fi

# 4. Create output dirs
mkdir -p output/renders assets

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Download Juggernaut XL v9 from CivitAI and note its path"
echo "  2. Update MODEL_PATH in transform_3d.py"
echo "  3. Place your base character image at assets/base_character.png"
echo "  4. Update template_path in transform_3d.py to point to your image"
echo "  5. Run: python3 transform_3d.py --output ./output/renders --count 10"
echo "  6. Run: python3 vision_tag.py --dir ./output/renders --start 1 --end 10"
