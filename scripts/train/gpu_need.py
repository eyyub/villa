"""GPU memory a training step needs: gpu_need.py <stored examples folder> <batch size> <cap in GB>."""
import sys
import torch
from vesuvius.surface_verifier.dataset import StoredDataset, collate_examples
from vesuvius.surface_verifier.model import CandidateNet
from vesuvius.surface_verifier.train import loss_of, to_device

folder, size, cap = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(cap * (1 << 30) / total)  # an error above the cap, never more memory
dataset = StoredDataset(folder)
model = CandidateNet(int(dataset[0]["image"].shape[0])).to("cuda").train()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
shapes = set()
for step in range(6):
    batch = collate_examples([dataset[step * size + i] for i in range(size)])
    shapes.add(tuple(batch["image"].shape))
    value, _, _ = loss_of(model, to_device(batch, "cuda"))
    optimizer.zero_grad(); value.backward(); optimizer.step()
    print("step %d: allocated at most %.2f GB, reserved %.2f GB" % (step, torch.cuda.max_memory_allocated() / (1 << 30), torch.cuda.memory_reserved() / (1 << 30)), flush=True)
print("image shapes", shapes)
