"""Write the two evaluation sets of runs with the extension anywhere (way C), so that a run starts without making them."""
from vesuvius.surface_verifier.train import block_datasets, example_settings

block_datasets("../local/surface_verifier/blocks", example_settings("cells", True), length=8000, evaluation_length=512, seed=0,
               reuse=32, stored=True, log=lambda line: print(line, flush=True))
print("done", flush=True)
