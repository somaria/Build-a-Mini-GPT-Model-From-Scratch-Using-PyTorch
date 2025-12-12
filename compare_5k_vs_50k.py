"""
Compare 5k vs 50k iteration models to see the improvement from longer training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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
        return logits, None

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

def load_model(path):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    hp = checkpoint['hyperparameters']
    model = ShakespeareGPT(checkpoint['vocab_size'], hp['embedding_dim'], 
                           hp['block_size'], hp['n_heads'], hp['n_layers']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['char2idx'], checkpoint['idx2char']

# Load both models
print("Loading models...\n")
model_5k, char2idx, idx2char = load_model('shakespeare_model.pt')
print("✓ 5k iteration model loaded")
model_50k, _, _ = load_model('shakespeare_model_50k.pt')
print("✓ 50k iteration model loaded\n")

# Test prompts
prompts = [
    "HAMLET:",
    "ROMEO:",
    "My lord,",
    "To be or not to be"
]

print("=" * 80)
print("COMPARING 5K vs 50K ITERATION MODELS")
print("=" * 80)

for i, prompt in enumerate(prompts, 1):
    print(f"\n{'='*80}")
    print(f"TEST {i}: '{prompt}'")
    print('='*80)
    
    context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    
    # Generate from 5k model
    with torch.no_grad():
        gen_5k = model_5k.generate(context.clone(), 250)
    text_5k = ''.join([idx2char[int(i)] for i in gen_5k[0]])
    
    # Generate from 50k model
    with torch.no_grad():
        gen_50k = model_50k.generate(context.clone(), 250)
    text_50k = ''.join([idx2char[int(i)] for i in gen_50k[0]])
    
    print("\n📊 5K ITERATIONS MODEL:")
    print("-" * 80)
    print(text_5k)
    
    print("\n📊 50K ITERATIONS MODEL:")
    print("-" * 80)
    print(text_50k)
    print()

print("\n" + "=" * 80)
print("ANALYSIS")
print("=" * 80)
print("""
The 50k model should show:
  • More coherent sentences and grammar
  • Better word choices (fewer gibberish words)
  • More consistent character dialogue
  • Proper sentence structure
  • Better vocabulary usage

Training loss:
  • 5k model:  ~1.55 final loss
  • 50k model: ~1.09 final loss (lower is better!)

This demonstrates that more training iterations = better text quality!
""")
