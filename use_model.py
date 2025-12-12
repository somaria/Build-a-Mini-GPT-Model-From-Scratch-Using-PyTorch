"""
Simple script to use the trained Shakespeare model.

Usage:
    python use_model.py "Your prompt here"
    
Example:
    python use_model.py "HAMLET:"
    python use_model.py "To be or not to be"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

from transformer_blocks import Block

def load_model(model_path='shakespeare_model.pt'):
    """Load the saved Shakespeare model."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    char2idx = checkpoint['char2idx']
    idx2char = checkpoint['idx2char']
    vocab_size = checkpoint['vocab_size']
    hp = checkpoint['hyperparameters']
    
    # Define model architecture
    class ShakespeareGPT(nn.Module):
        def __init__(self, vocab_size, embedding_dim, block_size, n_heads, n_layers):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
            self.position_embedding = nn.Embedding(block_size, embedding_dim)
            self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
            self.ln_f = nn.LayerNorm(embedding_dim)
            self.head = nn.Linear(embedding_dim, vocab_size)
            self.block_size = block_size

        def forward(self, idx, targets=None):
            B, T = idx.shape
            tok_emb = self.token_embedding(idx)
            pos_emb = self.position_embedding(torch.arange(T, device=device))
            x = tok_emb + pos_emb
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.head(x)
            
            loss = None
            if targets is not None:
                B, T, C = logits.shape
                loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
            return logits, loss

        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.block_size:]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :]
                probs = F.softmax(logits, dim=-1)
                next_idx = torch.multinomial(probs, 1)
                idx = torch.cat((idx, next_idx), dim=1)
            return idx
    
    # Create and load model
    model = ShakespeareGPT(vocab_size, hp['embedding_dim'], hp['block_size'], 
                           hp['n_heads'], hp['n_layers']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!\n")
    return model, char2idx, idx2char, device


def generate_text(model, prompt, char2idx, idx2char, device, max_tokens=300):
    """Generate text starting with the given prompt."""
    # Encode prompt
    try:
        context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    except KeyError as e:
        print(f"Error: Character '{e.args[0]}' not in vocabulary.")
        print("Available characters:", ''.join(sorted(char2idx.keys())))
        return None
    
    # Generate
    with torch.no_grad():
        generated = model.generate(context, max_new_tokens=max_tokens)
    
    # Decode
    output = ''.join([idx2char[int(i)] for i in generated[0]])
    return output


def main():
    # Check if prompt provided
    if len(sys.argv) < 2:
        print("Usage: python use_model.py \"Your prompt here\"")
        print("\nExamples:")
        print('  python use_model.py "HAMLET:"')
        print('  python use_model.py "To be or not to be"')
        print('  python use_model.py "ROMEO:"')
        print('  python use_model.py "O Lord,"')
        return
    
    # Get prompt from command line
    prompt = sys.argv[1]
    
    # Optional: max tokens
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    
    # Load model
    model, char2idx, idx2char, device = load_model()
    
    # Generate
    print("=" * 60)
    print(f"Prompt: '{prompt}'")
    print("=" * 60)
    print()
    
    output = generate_text(model, prompt, char2idx, idx2char, device, max_tokens)
    
    if output:
        print(output)
        print()
        print("=" * 60)


if __name__ == "__main__":
    main()
