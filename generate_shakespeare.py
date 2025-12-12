import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}")

# Load saved model
print("Loading model...")
checkpoint = torch.load('shakespeare_model.pt', map_location=device)

char2idx = checkpoint['char2idx']
idx2char = checkpoint['idx2char']
vocab_size = checkpoint['vocab_size']
hp = checkpoint['hyperparameters']

print(f"Vocabulary size: {vocab_size}")
print(f"Model parameters: block_size={hp['block_size']}, embedding_dim={hp['embedding_dim']}, "
      f"n_heads={hp['n_heads']}, n_layers={hp['n_layers']}")

# Rebuild model architecture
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

# Create model and load weights
model = ShakespeareGPT(vocab_size, hp['embedding_dim'], hp['block_size'], 
                       hp['n_heads'], hp['n_layers']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("Model loaded successfully!\n")
print("=" * 60)

# Generate with different prompts
prompts = [
    "HAMLET:",
    "To be or not to be",
    "O Romeo, Romeo!",
    "All the world's a stage"
]

for prompt in prompts:
    print(f"\nPrompt: '{prompt}'")
    print("-" * 60)
    
    # Encode prompt
    context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    
    # Generate
    with torch.no_grad():
        generated = model.generate(context, max_new_tokens=200)
    
    # Decode and print
    output = ''.join([idx2char[int(i)] for i in generated[0]])
    print(output)
    print()

print("=" * 60)
