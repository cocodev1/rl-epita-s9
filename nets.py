"""Small policy + value networks (simplified AlphaZero heads)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class PolicyValueNet(nn.Module):
    """Conv trunk -> policy logits (ACTION_SIZE) and value in [-1, 1]."""

    def __init__(self, in_ch, h, w, action_size, ch=64, blocks=4):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, h=h, w=w, action_size=action_size, ch=ch, blocks=blocks)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, ch, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(ch), nn.ReLU())
        self.trunk = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        self.p_head = nn.Sequential(nn.Conv2d(ch, 4, 1), nn.BatchNorm2d(4), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(4 * h * w, action_size))
        self.v_head = nn.Sequential(nn.Conv2d(ch, 2, 1), nn.BatchNorm2d(2), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(2 * h * w, 64), nn.ReLU(),
                                    nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        z = self.trunk(self.stem(x))
        return self.p_head(z), self.v_head(z).squeeze(-1)


def make_priors_fn(net, game_cls):
    """Wrap a net into the `priors_fn(state, moves)` used by puct_search."""
    net.eval()

    @torch.inference_mode()
    def priors_fn(state, moves):
        x = torch.from_numpy(state.encode()).unsqueeze(0)
        logits, v = net(x)
        idx = [game_cls.move_index(m) for m in moves]
        lg = logits[0, idx].numpy()
        p = np.exp(lg - lg.max())
        return p / p.sum(), float(v[0])

    return priors_fn


def save_net(net, path):
    torch.save({"cfg": net.cfg, "state": net.state_dict()}, path)


def load_net(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    net = PolicyValueNet(**ck["cfg"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()
