"""Render an ev-CIVIL convergence report from the completed matrix."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def readable(value, digits=0):
    return "Chưa đạt" if value is None else f"{value:.{digits}f}"


def render(folder, manifest=None):
    results = json.loads((folder / "results.json").read_bytes())
    protocol = json.loads((folder / "protocol.json").read_bytes())
    local_manifest = folder / "evcivil_w60_manifest.json"
    if manifest is None:
        manifest = local_manifest if local_manifest.exists() else Path(__file__).with_name(local_manifest.name)
    cohort = manifest.read_bytes()
    if hashlib.sha256(cohort).hexdigest() != protocol["protocol"]["manifest"]:
        raise ValueError("Manifest checksum differs from the training protocol")
    if manifest.resolve() != local_manifest.resolve():
        local_manifest.write_bytes(cohort)
    names = {"bce": "BCE", "focal": "Focal", "scheduled": "Focal → BCE"}
    with (folder / "curves.csv").open(encoding="utf-8", newline="") as f:
        curves = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for arm, color in zip(names, ("#286395","#b36c16","#267958")):
        by_step = defaultdict(list)
        for row in curves:
            if row["arm"] == arm:
                by_step[int(row["step"])].append(float(row["ap"]) * 100)
        steps = sorted(by_step)
        ax.plot(steps, [mean(by_step[s]) for s in steps], label=names[arm], color=color)
    ax.axhline(1, color="#666", linestyle=":", label="Ngưỡng 1,0%")
    ax.set(xlabel="Số lần cập nhật", ylabel="COCO mAP50–95 validation (%)",
           title="Spikformer-LIF trên ev-CIVIL · Trung bình ba seed")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(folder/"validation-curves.png", dpi=175)
    plt.close(fig)

    verdict = {"supported":"Đạt", "not supported":"Chưa đạt", "inconclusive":"Chưa đủ bằng chứng"}[results["verdict"]]
    lines = ["# Thử nghiệm hội tụ trên ev-CIVIL", "", f"**Kết luận pilot — {verdict}.**",
             "Mỗi nhánh chạy ba seed với 2.048 updates/seed. Mốc xác nhận là lần thứ hai liên tiếp "
             "đạt mAP50–95 ≥ 1,0% trên validation. Hai lần đo cách nhau 64 updates.", "",
             "| Nhánh | Số seed đạt | Trung vị bước | Trung vị giây | mAP cuối (%) |",
             "|---|---:|---:|---:|---:|"]
    for arm, values in results["groups"].items():
        lines.append(f"| {names[arm]} | {values['hits']}/3 | {readable(values['median_steps'])} | "
                     f"{readable(values['median_seconds'],1)} | {100*values['mean_final_ap']:.3f} |")
    descriptions = dict(speed="Giảm ít nhất 20% số bước trung vị", hits="Ít nhất bằng số seed đạt của BCE",
                        quality="Giữ ít nhất 95% mAP cuối kỳ của BCE")
    lines.append("")
    for key, flag in results["gates"].items():
        status = {True:"Đạt",False:"Chưa đạt",None:"Chưa đủ dữ liệu"}[flag]
        lines.append(f"- {descriptions[key]} — **{status}**.")
    lines.extend(["","![Đường mAP theo số bước](validation-curves.png)","",
                  "| Seed | Nhánh | Bước đạt | Giây đến ngưỡng | mAP cuối (%) | AP50 Crack (%) | AP50 Spalling (%) | Firing rate (%) |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for r in results["runs"]:
        ap = r["ap50_by_class"]
        history = f"{r['seed']}/{r['arm']}/history.json"
        lines.append(f"| {r['seed']} | [{names[r['arm']]}]({history}) | {readable(r['steps'])} | {readable(r['seconds'],1)} | "
                     f"{100*r['final_ap']:.3f} | {100*ap['Crack']:.3f} | {100*ap['Spalling']:.3f} | {100*r['firing_rate']:.3f} |")
    lines.extend(["",f"GPU {protocol['protocol']['gpu']}. Thời gian đến ngưỡng gồm huấn luyện và validation định kỳ. "
                  "Kết luận giới hạn ở cohort validation W60/T16, encoder nhị phân và model width 64, depth 1. "
                  "Ngưỡng và lịch chuyển γ được chọn trong phân tích thăm dò trên cùng cohort.",
                  "", "[Protocol](protocol.json) · [Manifest train/validation](evcivil_w60_manifest.json) · "
                  "[Các điểm validation](curves.csv) · [Kết quả từng seed](results.json)"])
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, help="Manifest used by the training run")
    args = parser.parse_args()
    render(args.output, args.manifest)
