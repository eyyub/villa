"""Finds a training example that takes too long to make: find_stall.py <image> <first index> <last index> [seconds]"""
import signal
import sys
import time

from vesuvius.surface_verifier.train import block_datasets, example_settings

image, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 60
layers = 33
offsets = tuple((index - layers // 2) * 1.0 for index in range(layers))
data = block_datasets("../local/surface_verifier/blocks", example_settings(image), length=8000, evaluation_length=512, seed=0, reuse=32,
                      offsets=offsets, blocks=None, stored=True)["train"]


class TooLong(Exception):
    pass


def alarm(*_):
    raise TooLong


signal.signal(signal.SIGALRM, alarm)
slowest = (0.0, -1)
for index in range(first, last):
    start = time.perf_counter()
    signal.alarm(limit)
    try:
        data[index]
    except TooLong:
        print(f"index {index}: over {limit} s; block {data.place_of(index)}", flush=True)
        import traceback
        traceback.print_exc()
        break
    finally:
        signal.alarm(0)
    slowest = max(slowest, (time.perf_counter() - start, index))
    if index % 32 == 31:
        print(f"to {index}: slowest so far {slowest[0]:.1f} s (index {slowest[1]})", flush=True)
