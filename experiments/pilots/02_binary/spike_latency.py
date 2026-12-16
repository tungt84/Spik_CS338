"""Interleaved batch-one forward timings for the final checkpoints on one device."""
import random
import time
from pathlib import Path

import torch
from spikingjelly.clock_driven import functional

import evcivil_loss_convergence as bench
from convergence_data import file_digest


@torch.inference_mode()
def measure(output, views, protocol, runtime, model_factory=bench.model_for):
    config = protocol["config"]
    arms = list(config["arms"])
    validation = views["fixed"][1]
    indices = random.Random(338).sample(range(len(validation)), 52)
    observations = []
    for seed in config["seeds"]:
        models = {}
        for arm in arms:
            model = model_factory(seed, "cuda")
            path = output / str(seed) / arm / "latest.pth"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["signature"][:3] != (protocol["id"], seed, arm)
                    or len(state["history"]) != config["epochs"]):
                raise ValueError(f"Wrong checkpoint for latency measurement: {path}")
            model.load_state_dict(state["model"])
            models[arm] = model.eval()
            del state
        for i, index in enumerate(indices):
            inputs = {name: val[index][0].unsqueeze(0).cuda() for name, (_, val) in views.items()}
            offset = i % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                model = models[arm]
                images = inputs[config["arms"][arm][0]]
                torch.cuda.synchronize()
                start = time.perf_counter()
                model(images)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                functional.reset_net(model)
                if i >= 4:
                    observations.append(dict(seed=seed, arm=arm, sample=validation.ids[index],
                                             forward_ms=elapsed))
        print(f"Timed all four models at seed {seed}", flush=True)
    bench.write_json(output / "latency.json", dict(protocol=protocol["id"], runtime=runtime,
                     source=file_digest(Path(__file__)), batch=1, warmup=4, samples=observations))
