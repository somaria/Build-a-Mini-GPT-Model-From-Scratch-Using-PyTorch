# Mini GPT Model - Shakespeare Text Generator

A character-level GPT model trained on Shakespeare's works, built from scratch using PyTorch.

## Files

- `demo.py` - Simple word-level GPT with 20 training sentences
- `shakespeare_gpt.py` - Train the Shakespeare model (character-level)
- `shakespeare_model.pt` - Pre-trained model weights (generated after training)
- `shakespeare.txt` - Shakespeare training data (~1MB)
- `use_model.py` - **Easy-to-use script for generating text**
- `generate_shakespeare.py` - Generate text with multiple prompts
- `transformer_blocks.py` - Transformer architecture components

## Quick Start - Using the Model

### 1. Setup (First Time Only)

```bash
# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate  # On Mac/Linux
# or
.venv\Scripts\activate  # On Windows

# Install PyTorch
pip install torch
```

### 2. Use the Pre-trained Model

Simply run with your own prompt:

```bash
python use_model.py "Your prompt here"
```

**Examples:**

```bash
# Generate dialogue for Hamlet
python use_model.py "HAMLET:"

# Continue famous quote
python use_model.py "To be or not to be"

# Start with Romeo
python use_model.py "ROMEO:"

# Custom Shakespeare-style text
python use_model.py "Once upon a time"

# Generate more text (500 characters)
python use_model.py "O Lord," 500
```

### 3. Output

The model will load (takes a few seconds) and generate Shakespeare-style text continuing from your prompt!

## Training Your Own Model

If you want to retrain the model:

```bash
python shakespeare_gpt.py
```

This will:
- Train for 5000 iterations (~3-5 minutes on Apple Silicon with MPS)
- Save the model to `shakespeare_model.pt`
- Generate sample text

## How It Works

1. **Character-level tokenization** - Learns patterns at the character level
2. **Transformer architecture** - Uses attention mechanisms (same as GPT)
3. **Training** - Learns to predict the next character given previous characters
4. **Generation** - Produces new text one character at a time

## Model Specs

- **Vocabulary**: 65 unique characters (letters, punctuation, etc.)
- **Parameters**: 0.82M
- **Context length**: 128 characters
- **Architecture**: 4 layers, 4 attention heads, 128 embedding dimensions
- **Training data**: Shakespeare's complete works (~1MB text)

## Requirements

- Python 3.7+
- PyTorch 2.0+
- Apple Silicon Mac (for MPS acceleration) or any CPU

## GPU Acceleration

The model automatically uses:
- **MPS** on Apple Silicon Macs
- **CPU** on other systems

## Tips for Best Results

1. **Use character names**: `"HAMLET:"`, `"ROMEO:"`, etc.
2. **Start sentences**: The model works better with capital letters
3. **Keep prompts short**: 1-10 words work best
4. **Experiment**: Try different starting phrases!

## Examples of Generated Text

**Prompt**: "HAMLET:"
```
HAMLET:
Thry housand with thith heat batted will terit their?
```

**Prompt**: "To be or not to be"
```
To be or not to belood
To the suve nutiroo!
```

The text isn't perfect English (it's a small model!), but it learned Shakespeare's style, structure, and vocabulary patterns.

## Learn More

This is a learning project demonstrating:
- GPT-style transformer architecture
- Character-level language modeling
- PyTorch training and inference
- Model saving and loading

Scale this up with more data, bigger models, and longer training to get GPT-quality results!
