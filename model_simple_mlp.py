import torch
import torch.nn as nn


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t):
        t = t.unsqueeze(-1).float()
        t_emb = self.mlp(t)
        return t_emb


class SimpleMLP(nn.Module):
    def __init__(
        self,
        input_dim=2,
        D_dim=128,
        hidden_dim=256,
        embed_dim=128,
        num_layers=6,
        num_classes=10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.D_dim = D_dim
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        
        self.t_embedder = TimestepEmbedder(embed_dim)
        self.y_embedder = nn.Embedding(num_classes + 1, embed_dim)
        
        self.linear = nn.Linear(D_dim + embed_dim, hidden_dim)
        
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
        self.mlp = nn.ModuleList(layers)
        
        self.output_linear = nn.Linear(hidden_dim, D_dim)
        
        self.initialize_weights()
    
    def initialize_weights(self):
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        
        nn.init.constant_(self.output_linear.weight, 0)
        nn.init.constant_(self.output_linear.bias, 0)
    
    def forward(self, x, t, y):
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb
        h = torch.cat([x, c], dim=-1)
        h = self.linear(h)
        
        for i in range(0, len(self.mlp), 3):
            h = self.mlp[i](h)
            h = self.mlp[i+1](h)
            h = self.mlp[i+2](h)

        output = self.output_linear(h)

        return output
