"""
Compare Original vs RL Fine-tuned Shakespeare Models

This script generates text from both models with the same prompts
and compares their outputs and reward scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import re

from transformer_blocks import Block

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}\n")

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


def reward_function(text):
    """Calculate reward for generated text (same as RL training)."""
    reward = 0.0
    
    # Character dialogue markers
    character_pattern = r'[A-Z]{3,}:'
    char_matches = re.findall(character_pattern, text)
    reward += len(char_matches) * 0.3
    
    # Punctuation
    punctuation_count = sum(text.count(p) for p in '.!?;,')
    reward += min(punctuation_count * 0.1, 0.5)
    
    # No repeated characters
    repeated_chars = re.findall(r'(.)\1{3,}', text)
    reward -= len(repeated_chars) * 0.2
    
    # Shakespeare words
    shakespeare_words = ['thou', 'thee', 'thy', 'art', 'shall', 'lord', 'lady']
    word_count = sum(text.lower().count(word) for word in shakespeare_words)
    reward += min(word_count * 0.1, 0.3)
    
    # Length penalty
    if len(text) < 50:
        reward -= 0.3
    elif len(text) > 500:
        reward -= 0.2
    
    return max(-1.0, min(1.0, reward))


def load_model(model_path):
    """Load a saved model."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    char2idx = checkpoint['char2idx']
    idx2char = checkpoint['idx2char']
    vocab_size = checkpoint['vocab_size']
    hp = checkpoint['hyperparameters']
    
    model = ShakespeareGPT(vocab_size, hp['embedding_dim'], hp['block_size'], 
                           hp['n_heads'], hp['n_layers']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, char2idx, idx2char


def generate_text(model, prompt, char2idx, idx2char, max_tokens=200):
    """Generate text from a prompt."""
    context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    
    with torch.no_grad():
        generated = model.generate(context, max_tokens)
    
    return ''.join([idx2char[int(i)] for i in generated[0]])


# Load both models
print("Loading models...")
print("1. Loading original pre-trained model...")
original_model, char2idx, idx2char = load_model('shakespeare_model.pt')
print("   ✓ Original model loaded\n")

print("2. Loading RL fine-tuned model...")
rl_model, _, _ = load_model('shakespeare_model_rl.pt')
print("   ✓ RL model loaded\n")

# Test prompts
test_prompts = [
    "HAMLET:",
    "ROMEO:",
    "My lord,",
    "O thou",
    "The king"
]

print("=" * 80)
print("COMPARING ORIGINAL vs RL FINE-TUNED MODELS")
print("=" * 80)
print()

for i, prompt in enumerate(test_prompts, 1):
    print(f"\n{'='*80}")
    print(f"TEST {i}: Prompt = '{prompt}'")
    print('='*80)
    
    # Generate from original model
    original_text = generate_text(original_model, prompt, char2idx, idx2char, 200)
    original_reward = reward_function(original_text)
    
    # Generate from RL model
    rl_text = generate_text(rl_model, prompt, char2idx, idx2char, 200)
    rl_reward = reward_function(rl_text)
    
    # Display comparison
    print(f"\n📊 ORIGINAL MODEL (Reward: {original_reward:.3f})")
    print("-" * 80)
    print(original_text[:300])
    
    print(f"\n📊 RL FINE-TUNED MODEL (Reward: {rl_reward:.3f})")
    print("-" * 80)
    print(rl_text[:300])
    
    # Show improvement
    improvement = rl_reward - original_reward
    if improvement > 0:
        print(f"\n✅ IMPROVEMENT: +{improvement:.3f} (RL model is better!)")
    elif improvement < 0:
        print(f"\n⚠️  CHANGE: {improvement:.3f} (Original was better on this one)")
    else:
        print(f"\n➡️  NO CHANGE: Same reward score")
    
    print()

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print("\nThe RL fine-tuned model should generally have:")
print("  • More character dialogue markers (HAMLET:, ROMEO:, etc.)")
print("  • Better punctuation usage")
print("  • More Shakespeare-style vocabulary (thou, thee, thy, lord, etc.)")
print("  • Higher average reward scores")
print("\nThis demonstrates how reinforcement learning improves model behavior!")
