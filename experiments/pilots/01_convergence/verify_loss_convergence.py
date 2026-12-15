"""Run objectness fixtures and a small, paired CUDA resume test before the full matrix."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import evcivil_loss_convergence as bench
from convergence_data import BinaryWindows, digest, find_domains
from experiment_detector import ExperimentHead


def loss_fixture():
    points = (1, 512, 513, 640, 767, 768, 769, 2048)
    assert [bench.gamma_at("scheduled", s) for s in points] == [1, 1, 255/256, .5, 1/256, 0, 0, 0]
    loss = bench.Objectness()
    for gamma in (0, 1, .5, 1/256):
        loss.gamma = gamma
        for labels in ([[0.], [1.]], [[0.], [0.]]):
            y = torch.tensor(labels)
            for values in ([[-2.], [.8]], [[100.], [-100.]], [[-100.], [100.]]):
                z = torch.tensor(values, requires_grad=True)
                actual = loss(z, y)
                grad, = torch.autograd.grad(actual.sum(), z)
                assert torch.isfinite(actual).all() and torch.isfinite(grad).all()
                if gamma in (0, 1):
                    expected = F.binary_cross_entropy_with_logits(z, y, reduction="none")
                    if gamma == 1:
                        expected = expected * (-torch.expm1(-expected))
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), z)[0])
    for classes in (1, 2):
        torch.manual_seed(123)
        head = ExperimentHead(num_classes=classes, in_channels=(32,64,128))
        features = [torch.rand(2, c, n, n) for c, n in [(32,8), (64,4), (128,2)]]
        labels = torch.tensor([[[0.,20,20,12,12]], [[0.,24,24,12,12]]])
        _, base = head(features, labels)
        head.objectness_loss = bench.Objectness()
        _, equal = head(features, labels)
        for key in base:
            torch.testing.assert_close(equal[key], base[key])
        head.objectness_loss.gamma = 1
        _, focal = head(features, labels)
        for key in ("cls_loss", "giou_loss", "num_fg"):
            torch.testing.assert_close(focal[key], base[key])
        torch.testing.assert_close(focal["loss"] - base["loss"], focal["conf_loss"] - base["conf_loss"])
        optimizer = torch.optim.SGD(head.parameters(), lr=.01)
        prior = head.obj_preds[0].weight.detach().clone()
        focal["loss"].backward()
        optimizer.step()
        assert not torch.equal(head.obj_preds[0].weight, prior)
        _, background = head(features, torch.zeros_like(labels))
        assert torch.isfinite(background["loss"])


def metric_fixture():
    def rows(scores):
        return [dict(step=64*i, coco={"ap50_95":score}) for i,score in enumerate(scores,1)]
    times = range(64,257,64)
    assert bench.confirmed(rows([.011,.009,.01,.011]),times)["step"] == 256
    assert bench.confirmed(rows([0,0,0,.01]),times) is None
    assert bench.censored_median([1024,None,1280]) == 1280
    assert bench.censored_median([1024,None,None]) is None
    try:
        bench.confirmed(rows([0,.01,.01]), times)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete history accepted")


def smoke(root, output):
    source = json.loads(bench.MANIFEST.read_bytes())
    datasets = []
    domains = find_domains(root)
    for split, count in (("train",8),("val",4)):
        sample = source["splits"][split][:count]
        ids = [(f"{source['records'][r]['label']}:{ts}", h) for r, ts, h in sample]
        datasets.append(BinaryWindows(sample,source["records"],domains,digest(ids)))
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for arm in bench.ARMS:
        bench.run_arm(*datasets,output/arm,arm,1234,"smoke", first=638,stop=642,every=2)
    folder = output/"resume"
    bench.run_arm(*datasets,folder,"scheduled",1234,"smoke",first=638,stop=640,every=2)
    bench.run_arm(*datasets,folder,"scheduled",1234,"smoke",first=638,stop=642,every=2)
    actual,reference = [torch.load(p/"latest.pth",weights_only=True,map_location="cpu")
                        for p in (folder,output/"scheduled")]
    for key in ("step","signature"):
        assert actual[key] == reference[key]
    for a,b in zip(actual["rows"],reference["rows"],strict=True):
        for k in ("step","gamma","order_hash","coco","initial_hash","val_count"):
            assert a[k] == b[k], k
    for k in actual["model"]:
        torch.testing.assert_close(actual["model"][k],reference["model"][k],rtol=0,atol=0)
    bench.write_json(output/"checks.json",dict(fixture_steps=[639,640,641,642], gamma_at_resume=bench.gamma_at("scheduled",641),
                                                arms=bench.ARMS, exact_weights=True, metrics_match=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("/kaggle/input"))
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a fresh directory for the smoke test")
    torch.set_num_threads(4)
    loss_fixture()
    metric_fixture()
    smoke(args.data,args.output)
    print("Loss, COCO convergence threshold, all three GPU arms and resume passed.")
