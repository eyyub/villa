"""Speed of BlockLoader on the stored blocks, without the GPU: block_loader_speed.py <cells|scale> <workers> <reuse> <batches>"""
import os, subprocess, sys, time
from vesuvius.surface_verifier.blocks import BlockDataset, BlockLoader
from vesuvius.surface_verifier.examples import ExampleSettings

def held():
    lines = subprocess.run(["ps", "-eo", "pid,rss,args"], capture_output=True, text=True).stdout.splitlines()
    return sum(int(line.split()[1]) for line in lines if "multiprocessing" in line or line.split()[0] == str(os.getpid())) / 2**20

if __name__ == "__main__":
    image, workers, reuse, batches = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    data = BlockDataset("../local/surface_verifier/blocks/train", ExampleSettings(image=image), length=batches * 16, seed=int(time.time()), reuse=reuse, blocks=1037)
    start = last = time.perf_counter()
    for number, batch in enumerate(BlockLoader(data, 16, num_workers=workers, mixed=128), start=1):
        if number % 20 == 0:
            now = time.perf_counter()
            blocks = len({data.place_of(int(index)) for index in batch["index"]})
            print("%s, %d workers, %d per block: batch %3d: %.1f examples/s in the last 20 batches, %.1f since the start; %d blocks in this batch; %.1f GB held" % (
                image, workers, reuse, number, 320 / (now - last), number * 16 / (now - start), blocks, held()), flush=True)
            last = now
