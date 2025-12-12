import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_blocks import Block

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Torch version:", torch.__version__)
print("Device:", device)
print("MPS available:", torch.backends.mps.is_available())

# Load Shakespeare text
with open('shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Text length: {len(text)} characters")

# Character-level tokenization
chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocabulary size: {vocab_size} unique characters")
print("Characters:", ''.join(chars))

# Create mappings
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for i, ch in enumerate(chars)}

# Encode entire text
data = torch.tensor([char2idx[c] for c in text], dtype=torch.long)
print(f"Encoded data length: {len(data)}")

# Split into train/val
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# Hyperparameters
block_size = 128  # context length
embedding_dim = 128
n_heads = 4
n_layers = 4
batch_size = 32
lr = 3e-4
max_iters = 5000
eval_interval = 500

def get_batch(split):
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data_split[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(200)
        for k in range(200):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class ShakespeareGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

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
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

print("\nInitializing model...")
model = ShakespeareGPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
print(f"\nTraining for {max_iters} iterations...")

for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Save the model
print("\nSaving model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'char2idx': char2idx,
    'idx2char': idx2char,
    'vocab_size': vocab_size,
    'hyperparameters': {
        'block_size': block_size,
        'embedding_dim': embedding_dim,
        'n_heads': n_heads,
        'n_layers': n_layers
    }
}, 'shakespeare_model.pt')
print("Model saved to shakespeare_model.pt")

print("\n" + "="*60)
print("Training complete! Generating Shakespeare-style text...")
print("="*60 + "\n")

# Generate with prompt
prompt = "ROMEO:"
print(f"Prompt: {prompt}")
print("-" * 60)
context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
generated = model.generate(context, max_new_tokens=500)
print(''.join([idx2char[int(i)] for i in generated[0]]))

print("\n" + "="*60 + "\n")

# Generate with another prompt
prompt2 = "To be or not to be"
print(f"Prompt: {prompt2}")
print("-" * 60)
context2 = torch.tensor([[char2idx[c] for c in prompt2]], dtype=torch.long, device=device)
generated2 = model.generate(context2, max_new_tokens=300)
print(''.join([idx2char[int(i)] for i in generated2[0]]))
