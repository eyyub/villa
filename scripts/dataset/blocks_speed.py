"""Where does the time go when examples are made from stored blocks? blocks_speed.py <cells|scale> <workers> <batches>"""
import os, sys, time
import torch
from vesuvius.surface_verifier.blocks import BlockDataset, OFFSETS
from vesuvius.surface_verifier.dataset import Onward, example_loader
from vesuvius.surface_verifier.examples import ExampleSettings

def rss():
    total = 0
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                stat = open(f"/proc/{pid}/stat").read().split()
                if int(stat[3]) == os.getpid() or int(pid) == os.getpid():
                    total += int(open(f"/proc/{pid}/statm").read().split()[1]) * 4096
            except OSError:
                pass
    return total / 2**30

if __name__ == "__main__":
    image, workers, batches = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    data = BlockDataset("../local/surface_verifier/blocks/train", ExampleSettings(image=image), length=batches * 16, seed=int(time.time()), reuse=8, blocks=1037)
    t = time.perf_counter(); data._block(data.place_of(0)); read = time.perf_counter() - t
    t = time.perf_counter(); [data[i] for i in range(8)]; made = time.perf_counter() - t
    print("one process: block read %.2f s, 8 examples %.2f s" % (read, made), flush=True)
    loader = example_loader(data, 16, num_workers=workers, sampler=Onward(len(data)))
    start = last = time.perf_counter()
    for number, batch in enumerate(loader, start=1):
        if number % 10 == 0:
            now = time.perf_counter()
            print("batch %3d: %.1f examples/s in the last 10 batches, %.1f since the start; processes hold %.1f GB" % (number, 160 / (now - last), number * 16 / (now - start), rss()), flush=True)
            last = now
