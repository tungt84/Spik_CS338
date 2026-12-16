"""Summarize paired validation histories without loading model weights or training again."""
import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np


NAMES = {"baseline": "BCE chuẩn", "spike": "Phạt spike", "adaptive": "Chia theo event",
         "combined": "Kết hợp"}


def read_runs(folder, config):
    runs = []
    for seed in config["seeds"]:
        reference = None
        for arm in NAMES:
            path = folder / str(seed) / arm / "history.json"
            rows = json.loads(path.read_bytes())
            expected = [(i, i * config["train"] // config["batch"], config["val"])
                        for i in range(1, config["epochs"] + 1)]
            if [(r["epoch"], r["step"], r["val_count"]) for r in rows] != expected:
                raise ValueError(f"Incomplete run: {path}")
            pairing = [(r["initial_hash"], r["order_hash"]) for r in rows]
            if reference is not None and pairing != reference:
                raise ValueError(f"Initialization or sample order differs: {path}")
            reference = pairing
            best = max(rows, key=lambda r: r["coco"]["ap50_95"])
            final = rows[-1]
            runs.append(dict(seed=seed, arm=arm, best_epoch=best["epoch"],
                             best_ap=best["coco"]["ap50_95"], firing=final["firing_rate"],
                             ap=final["coco"]["ap50_95"], ap50=final["coco"]["ap50"],
                             ap75=final["coco"]["ap75"], **final["coco"]["ap50_by_class"]))
    return runs


def paired_effects(runs, seeds):
    # Resample entire matched seeds. Enumerate all 27 ordered resamples for n=3.
    by_key = {(r["seed"], r["arm"]): r for r in runs}
    contrasts = {
        "spike - baseline": [-1, 1, 0, 0],
        "adaptive - baseline": [-1, 0, 1, 0],
        "combined - adaptive": [0, 0, -1, 1],
        "combined - spike": [0, -1, 0, 1],
        "combined - baseline": [-1, 0, 0, 1],
        "interaction": [1, -1, -1, 1],
    }
    result = {}
    for key, weights in contrasts.items():
        result[key] = {}
        for metric in ("ap", "firing"):
            deltas = [sum(w * by_key[seed, arm][metric] for w, arm in zip(weights, NAMES))
                      for seed in seeds]
            samples = [mean(xs) for xs in product(deltas, repeat=len(seeds))]
            result[key][metric] = dict(by_seed=deltas, mean=mean(deltas),
                                       interval=np.percentile(samples, [2.5, 97.5]).tolist())
    return result


def latency_by_arm(folder, protocol):
    timing = json.loads((folder / "latency.json").read_bytes())
    if timing["protocol"] != protocol["id"]:
        raise ValueError("Latency protocol mismatch")
    samples = timing["samples"]
    expected = len(protocol["config"]["seeds"]) * 48
    timings = {}
    reference = None
    for arm in NAMES:
        rows = [r for r in samples if r["arm"] == arm]
        keys = [(r["seed"], r["sample"]) for r in rows]
        if len(keys) != expected or len(set(keys)) != expected or (reference and keys != reference):
            raise ValueError(f"Missing or unmatched timing samples for {arm}")
        reference = keys
        timings[arm] = np.percentile([r["forward_ms"] for r in rows], [50, 95]).tolist()
    return timings


def summarize(folder):
    protocol = json.loads((folder / "protocol.json").read_bytes())
    config = protocol["config"]
    runs = read_runs(folder, config)
    groups = {}
    for arm in NAMES:
        selected = [r for r in runs if r["arm"] == arm]
        groups[arm] = {k: mean(r[k] for r in selected)
                       for k in ("ap", "ap50", "ap75", "Crack", "Spalling", "firing")}
    results = dict(protocol=protocol["id"], groups=groups, runs=runs)
    if config["smoke"]:
        return results
    results["effects"] = paired_effects(runs, config["seeds"])
    results["forward_ms"] = latency_by_arm(folder, protocol)
    base = groups["baseline"]
    candidate = groups["combined"]
    if base["ap"] <= 0 or base["firing"] <= 0:
        raise ValueError("Baseline AP and firing must be positive for a relative comparison")
    results["ap_ratio"] = candidate["ap"] / base["ap"]
    results["firing_ratio"] = candidate["firing"] / base["firing"]
    results["gates"] = dict(quality=results["ap_ratio"] >= config["min_ap_ratio"],
                            activity=results["firing_ratio"] <= config["max_firing_ratio"])
    if config.get("encoder_type") == "LearnableLeakyEventEncoder":
        comparisons = {}
        for arm in ("spike", "adaptive", "combined"):
            quality = groups[arm]["ap"] / base["ap"]
            firing = groups[arm]["firing"] / base["firing"]
            comparisons[arm] = dict(ap_ratio=quality, firing_reduction=1-firing,
                                    quality_pass=quality >= config["min_ap_ratio"],
                                    activity_pass=firing <= config["max_firing_ratio"])
        results["vs_leaky_bce"] = comparisons
    return results


def markdown(folder, results):
    protocol = json.loads((folder / "protocol.json").read_bytes())
    config = protocol["config"]
    val = protocol["input"]
    leaky = config.get("encoder_type") == "LearnableLeakyEventEncoder"
    timing = ("Phép đo bao gồm Learnable Leaky trong mô hình. Chia bin, chuyển dữ liệu, "
              "NMS và reset nằm ngoài khoảng đo. " if leaky else
              "Việc mã hóa, chuyển dữ liệu, NMS và reset nằm ngoài khoảng đo. ")
    verdict = "Đạt" if all(results["gates"].values()) else "Chưa đạt"
    lines = [
        "# Learnable Leaky W60 trên ev-CIVIL" if leaky else "# Mã hóa event và hoạt động phát xung trên ev-CIVIL",
        "",
        f"**{verdict} mục tiêu kết hợp.** So với BCE chuẩn, cấu hình kết hợp giữ "
        f"{results['ap_ratio']:.2%} mAP và thay đổi firing rate {(results['firing_ratio']-1):+.2%}. "
        f"Mục tiêu là giữ ít nhất {config['min_ap_ratio']:.0%} mAP và giảm ít nhất "
        f"{1-config['max_firing_ratio']:.0%} firing rate.",
        "",
        "Mỗi nhánh dùng cùng 3 seed, 1.024 cửa sổ train và 192 cửa sổ validation W60/T16. "
        "Bảng lấy trung bình ở cuối epoch 8, sau 2.048 lần cập nhật. Đơn vị là % trừ hai cột thời gian.",
        "",
        "| Cấu hình | mAP50–95 | AP50 | AP75 | AP50 Crack | AP50 Spalling | Firing | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in results["groups"].items():
        scores = " | ".join(f"{100*row[k]:.3f}" for k in ("ap", "ap50", "ap75", "Crack", "Spalling", "firing"))
        p50, p95 = results["forward_ms"][arm]
        lines.append(f"| {NAMES[arm]} | {scores} | {p50:.2f} | {p95:.2f} |")
    if leaky:
        lines.extend([
            "", "## So với BCE dùng cùng Learnable Leaky", "",
            "Mọi nhánh nhận số event theo pixel và cực tính. Encoder học τ, trọng số event và "
            "ngưỡng phát spike. Mỗi bước mô hình dài 3,75 ms, kể cả khi chia theo thứ hạng event. "
            "Mật độ dưới đây đo tỷ lệ ô có event trước encoder. Firing chỉ đo các neuron LIF ở backbone.",
            "", "| Cấu hình | mAP giữ lại | Giảm firing | Đạt cả hai mục tiêu |",
            "|---|---:|---:|---|",
        ])
        for arm, comparison in results["vs_leaky_bce"].items():
            passed = comparison["quality_pass"] and comparison["activity_pass"]
            lines.append(f"| {NAMES[arm]} | {comparison['ap_ratio']:.2%} | "
                         f"{comparison['firing_reduction']:.2%} | {'Có' if passed else 'Không'} |")
    lines.extend([
        "",
        f"Mật độ đầu vào validation là {val['fixed']['val']['density']:.3%} khi chia đều thời gian "
        f"và {val['adaptive']['val']['density']:.3%} khi chia theo số event. "
        f"Loss tăng thêm {config['weight']:g} × max(0, tỷ lệ phát xung toàn backbone − {config['target']:.3%}).",
        "",
        "Thời gian forward batch 1 FP32 trên cùng GPU, 4 lượt làm nóng rồi đo 48 cửa sổ/seed, "
        "luân phiên thứ tự các nhánh. " + timing +
        "Firing rate là tỷ lệ phần tử phát xung trên toàn bộ đầu ra LIF. Năng lượng thực tế chưa được đo.",
        "",
        "## Thay đổi ghép cặp theo seed",
        "",
        "Các giá trị dưới đây tính theo điểm phần trăm. Khoảng 95% bootstrap trên ba seed "
        "chỉ mô tả độ nhạy với khởi tạo trên cùng tập validation. Tương tác đo thay đổi tác dụng "
        "của phạt spike khi chuyển sang chia theo số event.",
        "",
        "| So sánh | Δ mAP50–95 [95%] | Δ firing [95%] |",
        "|---|---:|---:|",
    ])
    for name, contrasts in results["effects"].items():
        label = "Tương tác" if name == "interaction" else " − ".join(NAMES[v] for v in name.split(" - "))
        values = []
        for row in contrasts.values():
            low, high = row["interval"]
            values.append(f"{100*row['mean']:+.3f} [{100*low:+.3f}, {100*high:+.3f}]")
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend(["", "## Từng lượt huấn luyện", "",
                  "| Seed | Cấu hình | mAP cuối (%) | Firing cuối (%) | Epoch tốt nhất | mAP tốt nhất (%) |",
                  "|---:|---|---:|---:|---:|---:|"])
    for r in results["runs"]:
        link = f"{r['seed']}/{r['arm']}/history.json"
        lines.append(f"| {r['seed']} | [{NAMES[r['arm']]}]({link}) | {100*r['ap']:.3f} | "
                     f"{100*r['firing']:.3f} | {r['best_epoch']} | {100*r['best_ap']:.3f} |")
    lines.extend(["", "Các điểm đều đo trên validation. Mỗi lượt có best.pth và latest.pth.",
                  "", "[Cấu hình](protocol.json) · [Kết quả](results.json) · [Thời gian forward](latency.json)"])
    return "\n".join(lines) + "\n"


def report(folder):
    results = summarize(folder)
    tmp = folder / "results.tmp"
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(folder / "results.json")
    if "gates" in results:
        (folder / "report.md").write_text(markdown(folder, results), encoding="utf8")
        print(results["gates"])
    print(f"Verified {len(results['runs'])} paired runs in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
