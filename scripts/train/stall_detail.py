"""What happens while one training example is made: stall_detail.py <image> <index> [seconds]"""
import signal
import sys
import time

import numpy as np

from vesuvius.surface_verifier import examples, flatten as flat
from vesuvius.surface_verifier.train import block_datasets, example_settings

image, index = sys.argv[1], int(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 300
offsets = tuple(float(i - 16) for i in range(33))
data = block_datasets("../local/surface_verifier/blocks", example_settings(image), length=8000, evaluation_length=512, seed=0, reuse=32,
                      offsets=offsets, blocks=None, stored=True)["train"]
calls = []
inner = flat.flatten


def counted(xyz, valid, **options):
    start = time.perf_counter()
    layout = inner(xyz, valid, **options)
    calls.append((time.perf_counter() - start, layout.iterations, layout.converged, layout.distortion, int(np.asarray(valid).sum()), np.asarray(valid).shape))
    print("flatten", len(calls), [round(v, 3) if isinstance(v, float) else v for v in calls[-1]], flush=True)
    return layout


flat.flatten = counted
made = examples.example_of
tries = [0]


def tried(*a, **k):
    tries[0] += 1
    out = made(*a, **k)
    print("example_of", tries[0], "gave", None if out is None else "an example", flush=True)
    return out


examples.example_of = tried
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError()))
signal.alarm(limit)
start = time.perf_counter()
try:
    data[index]
    print(f"made in {time.perf_counter() - start:.1f} s")
except TimeoutError:
    print(f"not made in {limit} s; {len(calls)} flatten calls, {tries[0]} tries")
