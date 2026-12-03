"""Decision benchmark harness — score any model on a frozen benchmark
version (data/benchmark/vN) without the lab's training stack.

Standard library only. The harness owns the data side: it loads and
verifies a frozen version, renders each row exactly as the lab's student
sees it, derives the shuffled variant from the manifest seed, and scores
whatever probability vector an adapter returns. The model side is an
adapter: anything that maps a batch of rendered items to a probability
(or logit) vector over the row's slots. See bench/README.md.

    python -m bench score --benchmark data/benchmark/v1 --adapter uniform --out-dir results/uniform
    python -m bench score --benchmark data/benchmark/v1 --adapter http --url http://localhost:8080/decide --out-dir results/mine
    python -m bench verify --benchmark data/benchmark/v1
    python -m bench report results/*
"""

from .loader import Benchmark, load_benchmark, render_item, verify_benchmark
from .scorer import fit_temperature, score_rows, softmax

__all__ = [
    "Benchmark",
    "load_benchmark",
    "render_item",
    "verify_benchmark",
    "score_rows",
    "fit_temperature",
    "softmax",
]
