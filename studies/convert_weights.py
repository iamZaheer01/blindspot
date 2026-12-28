"""Turn the authors' old-format checkpoint into a plain, safe file of numbers.

Old PyTorch files can run any code when opened. This opens one while allowing nothing but the few names
needed to rebuild arrays, and stops at anything else.  python studies/convert_weights.py in.pth out.pt
"""

import pickle
import sys
import types
from collections import OrderedDict

import torch

ALLOWED = {
    ("collections", "OrderedDict"): OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "FloatStorage"): torch.FloatStorage,
    ("torch", "HalfStorage"): torch.HalfStorage,
    ("torch", "LongStorage"): torch.LongStorage,
}


class StrictUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused: the file asks for {module}.{name}")
        return ALLOWED[module, name]


def strict_load(file, **kwargs):
    return StrictUnpickler(file, **kwargs).load()


STRICT = types.SimpleNamespace(__name__="strict", Unpickler=StrictUnpickler, load=strict_load)

if __name__ == "__main__":
    checkpoint = torch.load(sys.argv[1], map_location="cpu", pickle_module=STRICT, weights_only=False)
    print({k: v for k, v in checkpoint.items() if not isinstance(v, dict)})
    weights = {k: v.detach().clone() for k, v in checkpoint["state_dict"].items()}
    assert all(torch.isfinite(v).all() for v in weights.values())
    torch.save(weights, sys.argv[2])
    for name in [k for k in weights if "decoder" in k or k.startswith("layer0")]:
        print(name, tuple(weights[name].shape), weights[name].dtype)
