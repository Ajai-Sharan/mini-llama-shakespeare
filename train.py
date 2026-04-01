import torch
import torch.nn as nn
from torch.nn import functional as F
import urllib.request
import os
import math
import time

# --- Setup & Data ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'

if not os.path.exists('shakespeare.txt'):
    urllib.request.urlretrieve(DATA_URL, 'shakespeare.txt')

with open("shakespeare.txt", 'r', encoding='utf-8') as f:
    text = f.read()

characters = sorted(set(text))
vocab_size = len(characters)
vocab_to_id = {c: i for i, c in enumerate(characters)}
id_to_vocab = {i: c for i, c in enumerate(characters)}

encode = lambda s: [vocab_to_id[c] for c in s]
decode = lambda l: "".join([id_to_vocab[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split, batch_size, context_length):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - context_length, (batch_size,))
    x = torch.stack([d[i:i+context_length] for i in ix])
    y = torch.stack([d[i+1:i+context_length+1] for i in ix])
    return x.to(device), y.to(device)

# --- Modern Components ---

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

def precompute_rope_freqs(head_dim, max_seq_len, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    # x: [batch, heads, seq, head_dim]
    d = x.shape[-1]
    cos = cos[:x.shape[2], :].to(x.device)
    sin = sin[:x.shape[2], :].to(x.device)
    x1, x2 = x[..., :d//2], x[..., d//2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

def repeat_kv(x, n_rep):
    if n_rep == 1: return x
    b, n_kv, s, h = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, s, h).reshape(b, n_kv * n_rep, s, h)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, dropout=0.2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin):
        b, s, c = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)

        attn = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        mask = torch.triu(torch.ones(s, s, device=x.device), 1).bool()
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, s, c)
        return self.o_proj(out)

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.2):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))

class Block(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, ffn_dim):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)
    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x

class MiniLLM(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, n_kv_heads, ffn_dim, max_seq):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([Block(d_model, n_heads, n_kv_heads, ffn_dim) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.tok_emb.weight = self.output.weight # Weight tying
        
        cos, sin = precompute_rope_freqs(d_model // n_heads, max_seq)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x, self.cos, self.sin)
        logits = self.output(self.norm(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

# --- Training Execution ---

if __name__ == "__main__":
    config = {"vocab_size": vocab_size, "d_model": 256, "n_layers": 4, "n_heads": 8, "n_kv_heads": 2, "ffn_dim": 680, "max_seq": 256}
    model = MiniLLM(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    print(f"Training on {device}...")
    for step in range(2000): 
        xb, yb = get_batch('train', 64, config['max_seq'])
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0: print(f"Step {step}: Loss {loss.item():.4f}")

    # Save the artifact for Streamlit
    torch.save({'model_state': model.state_dict(), 'config': config, 'vocab': characters}, 'model.pth')
    print("Model saved as model.pth")

    # --- Training Execution ---
    config = {"vocab_size": vocab_size, "d_model": 256, "n_layers": 4, "n_heads": 8, "n_kv_heads": 2, "ffn_dim": 680, "max_seq": 256}
    model = MiniLLM(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    print(f"Training on {device}...")
    for step in range(2000):
        xb, yb = get_batch('train', 64, config['max_seq'])
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 500 == 0: print(f"Step {step}: Loss {loss.item():.4f}")

    # Save the artifact for Streamlit
    torch.save({'model_state': model.state_dict(), 'config': config, 'vocab': characters}, 'model.pth')
    print("Model saved as model.pth")