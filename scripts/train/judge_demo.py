"""The judge on real blocks: a clean extension, then the same one corrupted. judge_demo.py <run folder> <blocks folder> <count>"""
import sys, time
import torch
from vesuvius.surface_verifier.blocks import BlockDataset
from vesuvius.surface_verifier.corruptions import Hinge, Shift
from vesuvius.surface_verifier.judge import Judge
from vesuvius.surface_verifier.sample import draw_sample

judge = Judge.from_run(sys.argv[1], device="cpu")
dataset = BlockDataset(f"{sys.argv[2]}/held_out", judge.settings, length=4096, offsets=judge.offsets)
print("image", judge.settings.image, "layers", len(judge.offsets), "block of", 2 * judge.half(20.0) + 1, "vertices a side")
for number in range(int(sys.argv[3])):
    block, scan, scroll = dataset._block(dataset.places[number * 37 % len(dataset.places)])
    generator = torch.Generator().manual_seed(number)
    sample = draw_sample(block, generator)
    begin = time.time()
    clean = judge(sample, scan)
    took = time.time() - begin
    line = "%s block %d: %d candidates in %.2f s, clean mean %.2f (lowest %.2f)" % (scroll, number, len(clean), took, sum(clean.values()) / max(1, len(clean)), min(clean.values(), default=float("nan")))
    for change in (Shift(distance=(10.0, 10.0)), Hinge(angle=(25.0, 25.0))):
        try:
            moved = judge(change(sample, generator), scan)
        except Exception as error:  # a corruption that cannot be applied here, or one that leaves the stored scan
            line += "; %s: %s" % (type(change).__name__, type(error).__name__)
            continue
        line += "; %s mean %.2f" % (type(change).__name__, sum(moved.values()) / max(1, len(moved)))
    print(line, "; scan missing", scan.missing, flush=True)
