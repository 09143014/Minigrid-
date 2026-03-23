"""
ENAS Controller - to sample architecture
"""

import torch
import torch.nn as nn

class ENASController(nn.Module):
    """ENAS Controller Model"""

    def __init__(self, rd, search_space, controller_dim=128):
        super().__init__()
        # print("Setting ENAS Search Controller Random Seed!!!")
        torch.manual_seed(int(rd))
        # print(f"torch random seed set to {rd}")

        self.search_space = search_space
        self.controller_dim = controller_dim

        # Decision Points
        self.decision_points = search_space.get_decision_points()

        # LSTM Controller
        self.lstm = nn.LSTMCell(controller_dim, controller_dim)

        # Embedding
        self.embedding = nn.Embedding(len(self.decision_points), controller_dim)

        # Decision Heads
        self.decision_heads = nn.ModuleList([
            nn.Linear(controller_dim, num_choices)
            for _, num_choices in self.decision_points
        ])

        # Initialize
        self.reset_parameters()



    def reset_parameters(self):
        """Initialize parameters"""
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self):
        """Feed forward"""
        pass

    def sample_architecture(self, temperature=1.0):
        """Sample an architecture"""
        hidden = self.init_hidden(1)
        inputs = torch.zeros(1, self.controller_dim)

        decisions = []
        log_probs = []
        entropies = []

        for i, (_, num_choices) in enumerate(self.decision_points):
            # LSTM step
            hx, cx = self.lstm(inputs, hidden)
            hidden = (hx, cx)

            # Calculate logits
            logits = self.decision_heads[i](hx) / temperature

            # Sample decisions
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

            decisions.append(action.item())
            log_probs.append(log_prob)
            entropies.append(entropy)

            # Prepare for the next input
            inputs = self.embedding(torch.tensor([i], dtype=torch.long))

        # Decode architecture
        architecture = self.search_space.decode_architecture(decisions)

        return architecture, torch.stack(log_probs), torch.stack(entropies)

    def init_hidden(self, batch_size):
        """Initialize hidden state"""
        h = torch.zeros(batch_size, self.controller_dim)
        c = torch.zeros(batch_size, self.controller_dim)
        return (h, c)