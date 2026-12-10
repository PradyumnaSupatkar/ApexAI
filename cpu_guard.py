"""Keep this project off the GPU unless a script is run with `--device cuda`.

Import this module before torch. It hides the GPU (CUDA_VISIBLE_DEVICES=-1; an empty value
does not work on Windows, where empty environment variables are dropped) and limits torch
to THREADS CPU threads so other work on the machine keeps its cores.
"""
from __future__ import annotations

import os
import sys

# 4 by default, so a run of another project keeps its cores; APEX_THREADS overrides it
# (e.g. APEX_THREADS=14 on this 16-thread laptop when it is free; leave a couple for a GPU job).
THREADS = int(os.environ.get("APEX_THREADS", "4"))
WANTS_CUDA = any(a == "--device=cuda" for a in sys.argv) or any(
    a == "--device" and i + 1 < len(sys.argv) and sys.argv[i + 1] == "cuda" for i, a in enumerate(sys.argv))

if not WANTS_CUDA:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = str(THREADS)

import torch  # noqa: E402

torch.set_num_threads(THREADS)


def device(requested: str = "cpu") -> torch.device:
    """'cpu' unless 'cuda' was asked for explicitly on the command line."""
    if requested == "cuda":
        if not WANTS_CUDA:
            raise SystemExit("cuda refused: pass --device cuda on the command line to use the GPU")
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda given but no GPU is visible")
        return torch.device("cuda")
    return torch.device("cpu")
