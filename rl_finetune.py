"""
Reinforcement Learning Fine-tuning for Shakespeare Model

This demonstrates a simple RL approach to improve text generation.
The model learns to generate text that:
1. Contains more character dialogue markers (e.g., "HAMLET:", "ROMEO:")
2. Uses proper punctuation
3. Maintains reasonable length

This is a simplified version of RLHF (Reinforcement Learning from Human Feedback)
similar to how ChatGPT is trained after pre-training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import re

from transformer_blocks import Block

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}\n")

# Load the pre-trained model
print("Loading pre-trained Shakespeare model...")
checkpoint = torch.load('shakespeare_model.pt', map_location=device, weights_only=False)

char2idx = checkpoint['char2idx']
idx2char = checkpoint['idx2char']
vocab_size = checkpoint['vocab_size']
hp = checkpoint['hyperparameters']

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

    def generate_with_log_probs(self, idx, max_new_tokens):
        """Generate text and return log probabilities for RL."""
        generated_tokens = []
        log_probs = []
        
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            
            # Sample from distribution
            next_idx = torch.multinomial(probs, 1)
            log_prob = torch.log(probs[0, next_idx])
            
            generated_tokens.append(next_idx)
            log_probs.append(log_prob)
            
            idx = torch.cat((idx, next_idx), dim=1)
        
        return idx, torch.cat(log_probs)

# Load model
model = ShakespeareGPT(vocab_size, hp['embedding_dim'], hp['block_size'], 
                       hp['n_heads'], hp['n_layers']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.train()  # Set to training mode for RL

print("Model loaded successfully!\n")


def reward_function(text):
    """
    Calculate reward for generated text.
    
    Good text should:
    - Have character names (UPPERCASE:)
    - Use proper punctuation
    - Not be too repetitive
    - Have reasonable length sentences
    
    Returns reward between -1 and 1
    """
    reward = 0.0
    
    # Reward 1: Contains character dialogue marker (e.g., "HAMLET:")
    character_pattern = r'[A-Z]{3,}:'
    char_matches = re.findall(character_pattern, text)
    reward += len(char_matches) * 0.3
    
    # Reward 2: Has punctuation (. , ! ? ;)
    punctuation_count = sum(text.count(p) for p in '.!?;,')
    reward += min(punctuation_count * 0.1, 0.5)
    
    # Reward 3: Not too many repeated characters
    repeated_chars = re.findall(r'(.)\1{3,}', text)
    reward -= len(repeated_chars) * 0.2
    
    # Reward 4: Contains common Shakespeare words
    shakespeare_words = ['thou', 'thee', 'thy', 'art', 'shall', 'lord', 'lady']
    word_count = sum(text.lower().count(word) for word in shakespeare_words)
    reward += min(word_count * 0.1, 0.3)
    
    # Reward 5: Penalty for very short or very long outputs
    if len(text) < 50:
        reward -= 0.3
    elif len(text) > 500:
        reward -= 0.2
    
    # Normalize reward to [-1, 1]
    return max(-1.0, min(1.0, reward))


def decode_text(indices):
    """Convert token indices to text."""
    return ''.join([idx2char[int(i)] for i in indices[0]])


# RL Training parameters
n_episodes = 50
max_gen_tokens = 150
learning_rate = 1e-5
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training prompts
prompts = [
    "HAMLET:",
    "ROMEO:",
    "JULIET:",
    "The king",
    "My lord,",
    "O thou"
]

print("="*60)
print("Starting Reinforcement Learning Fine-tuning")
print("="*60)
print(f"Episodes: {n_episodes}")
print(f"Learning rate: {learning_rate}")
print(f"Max tokens per generation: {max_gen_tokens}\n")

# Track rewards
all_rewards = []

for episode in range(n_episodes):
    # Select random prompt
    prompt = prompts[episode % len(prompts)]
    context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    
    # Generate text with log probabilities
    generated_idx, log_probs = model.generate_with_log_probs(context, max_gen_tokens)
    generated_text = decode_text(generated_idx)
    
    # Calculate reward
    reward = reward_function(generated_text)
    all_rewards.append(reward)
    
    # Policy gradient loss: -log_prob * reward
    # Positive reward increases probability of these actions
    # Negative reward decreases probability
    loss = -(log_probs * reward).mean()
    
    # Update model
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Print progress
    if episode % 10 == 0:
        avg_reward = sum(all_rewards[-10:]) / min(10, len(all_rewards))
        print(f"Episode {episode}")
        print(f"  Prompt: '{prompt}'")
        print(f"  Reward: {reward:.3f} | Avg Reward (last 10): {avg_reward:.3f}")
        print(f"  Generated (first 100 chars): {generated_text[:100]}")
        print()

print("\n" + "="*60)
print("RL Fine-tuning Complete!")
print("="*60)

# Compare before and after
print("\nGenerating text with fine-tuned model:\n")

test_prompts = ["HAMLET:", "My lord,", "O Romeo"]
for prompt in test_prompts:
    print(f"Prompt: '{prompt}'")
    print("-" * 60)
    context = torch.tensor([[char2idx[c] for c in prompt]], dtype=torch.long, device=device)
    
    with torch.no_grad():
        generated_idx, _ = model.generate_with_log_probs(context, 200)
    
    text = decode_text(generated_idx)
    reward = reward_function(text)
    print(f"Reward: {reward:.3f}")
    print(text[:250])
    print("\n")

# Save fine-tuned model
print("Saving RL fine-tuned model...")
torch.save({
    'model_state_dict': model.state_dict(),
    'char2idx': char2idx,
    'idx2char': idx2char,
    'vocab_size': vocab_size,
    'hyperparameters': hp
}, 'shakespeare_model_rl.pt')
print("Saved to shakespeare_model_rl.pt")
