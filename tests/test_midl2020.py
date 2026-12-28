"""Checks on the wrapper around the real AI. They use random weights, as the real ones can't be shared."""

import importlib.util
import io
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from blindspot.midl2020 import MEAN, STD, Network, RealDetector, to_pictures  # noqa: E402


@pytest.fixture(scope="module")
def network():
    torch.manual_seed(0)
    return Network().eval()


@pytest.fixture
def visit():
    slices = np.random.default_rng(0).normal(35, 20, (6, 64, 64)).astype(np.float32)
    return SimpleNamespace(slices=slices, put_back=lambda hu: hu)


def test_pictures_go_bone_then_subdural_then_brain():
    pictures = to_pictures(np.full((1, 2, 2), 60.0, np.float32))[0, :, 0, 0].numpy()
    greys = np.round((pictures * STD + MEAN) * 255)
    assert greys.tolist() == [78, 109, 191]  # 60 HU is mid-dark on bone settings, bright on brain settings


def test_rereading_only_changed_slices_gives_the_full_answer(network, visit):
    read = RealDetector(network, visit)(None)
    changed = visit.slices.copy()
    changed[2, 20:40, 20:40] = 65
    with torch.no_grad():
        full = float(network.decide(network.look(to_pictures(changed)))[:, 0].max())
    assert read(changed) == pytest.approx(full, abs=1e-4)
    assert read(changed) != read(visit.slices)


def test_only_changed_slices_are_reread(network, visit):
    seen = []

    def look(pictures):
        seen.append(len(pictures))
        return network.look(pictures)

    read = RealDetector(network, visit, look)(None)
    read(visit.slices)
    changed = visit.slices.copy()
    changed[1:3] += 5
    read(changed)
    assert seen == [6, 2]


class Trap:
    def __reduce__(self):
        return os.getcwd, ()


def test_the_weight_loader_refuses_hidden_code():
    path = Path(__file__).parents[1] / "studies" / "convert_weights.py"
    spec = importlib.util.spec_from_file_location("convert_weights", path)
    convert = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert)

    def load(content):
        file = io.BytesIO()
        torch.save(content, file, _use_new_zipfile_serialization=False)
        file.seek(0)
        return torch.load(file, map_location="cpu", pickle_module=convert.STRICT, weights_only=False)

    good = load({"state_dict": {"w": torch.arange(3.0)}})
    assert good["state_dict"]["w"].tolist() == [0, 1, 2]
    with pytest.raises(Exception, match="refused"):
        load({"state_dict": Trap()})
