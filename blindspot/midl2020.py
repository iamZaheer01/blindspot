"""A real brain-bleed AI: the ResNet-50 + LSTM of Nguyen et al., MIDL 2020 (arXiv 2005.10992).

It was trained on 25,000 scans from the RSNA 2019 challenge. The authors' code is Apache-2.0; the weights
are on Kaggle with no stated licence, so they are not included here (see studies/convert_weights.py).

Each slice is turned into three pictures (brain, subdural and bone settings), a ResNet reads each slice,
and an LSTM passes over the slices in order. As in the paper, the scan's score is its highest slice score.
"""

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet50

# Level and width in HU. The paper lists brain, subdural, bone, but the authors' loader reads the saved pictures
# back with their colours reversed, and only this order matches the statistics stored in the weights.
WINDOWS = ((600, 2800), (75, 215), (40, 80))
KINDS = ("any", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "epidural")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(2048, 512, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(1024, len(KINDS))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        body = resnet50(weights=None)
        self.layer0 = nn.Sequential()
        for name in ("conv1", "bn1", "relu", "maxpool"):
            self.layer0.add_module(name, getattr(body, name))
        self.layer1, self.layer2, self.layer3, self.layer4 = body.layer1, body.layer2, body.layer3, body.layer4
        self.decoder = Decoder()

    def look(self, pictures):
        """One row of 2048 features per slice."""
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.layer0(pictures)))))
        return x.mean((2, 3))

    def decide(self, features):
        """Log-odds for each slice and kind of bleed, reading the slices in order."""
        return self.decoder.fc(self.decoder.recurrent(features[None])[0][0])


def load_network(path, device="cpu") -> Network:
    network = Network()
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network.eval().to(device)


def to_pictures(slices):
    """HU slices to network input, rounded to 256 greys as the authors did when saving pictures."""
    out = []
    for channel, (level, width) in enumerate(WINDOWS):
        low = level - width // 2
        grey = np.floor(255 * ((np.clip(slices, low, level + width // 2) - low) / width))
        out.append((grey / 255 - MEAN[channel]) / STD[channel])
    return torch.from_numpy(np.stack(out, 1).astype(np.float32))


class _Look(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, pictures):
        return self.network.look(pictures)


def intel_look(network, device="GPU"):
    """The slice-reading part, compiled by OpenVINO for an Intel chip. Much faster than PyTorch on a laptop."""
    import openvino as ov

    example = torch.zeros(1, 3, 512, 512)
    with torch.no_grad():
        model = ov.convert_model(torch.export.export(_Look(network).eval(), (example,)))
    compiled = ov.Core().compile_model(model, device)

    def look(pictures):
        return torch.from_numpy(np.concatenate([compiled(p[None].numpy())[0] for p in pictures]).copy())

    return look


class RealDetector:
    """Runs the network on one visit's original slices, re-reading only the slices that changed.

    Scores are log-odds that any slice shows any bleed; 0 means 50%.
    """

    def __init__(self, network, visit, look=None):
        self.network, self.visit = network, visit
        self.look = look or (lambda pictures: torch.cat([network.look(p[None]) for p in pictures]))

    def __call__(self, scan):
        clean = self.visit.slices
        with torch.no_grad():
            known = self.look(to_pictures(clean))

        @torch.no_grad()
        def read(hu) -> float:
            slices = self.visit.put_back(hu)
            changed = np.flatnonzero((slices != clean).any(axis=(1, 2)))
            features = known.clone()
            if len(changed):
                features[torch.from_numpy(changed)] = self.look(to_pictures(slices[changed]))
            return float(self.network.decide(features)[:, 0].max())

        return read
