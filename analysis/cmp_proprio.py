import ast
from collections import OrderedDict

import numpy as np
import torch as th


def table(path):
    tree = ast.parse(open(path).read())
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", "") == "PROPRIOCEPTION_INDICES" for t in n.targets))
    return eval(compile(ast.Expression(node.value), path, "eval"), {"np": np, "th": th, "OrderedDict": OrderedDict})


def s(v):
    if isinstance(v, slice):
        return f"slice({v.start},{v.stop})"
    v = np.asarray(v).ravel()
    return f"[{v.min()}..{v.max()}] n={v.size}"


a = table("/tmp/eval_utils_372.py")["R1Pro"]
b = table("/workspace/code/BEHAVIOR-1K/OmniGibson/omnigibson/eval/utils/eval_utils.py")["R1Pro"]
for k in a:
    print(f"{k:22s} 3.7.2 {s(a[k]):30s} main {s(b[k]) if k in b else '-'}")
print("only in main:", [k for k in b if k not in a])
