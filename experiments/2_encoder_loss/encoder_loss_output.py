"""Phase 2 descriptive factorial effects, paired intervals and human-readable tables."""
import csv
import io
from pathlib import Path
import re
from statistics import mean

import numpy as np

import loss_comparison_report as ref
from convergence_data import digest, file_digest
from convergence_metrics import CLASS_NAMES
from encoder_loss_analysis import CONTRASTS, baseline, effect
from encoder_loss_data import read, require
from encoder_loss_model import ARMS, LOSSES
from loss_comparison_evaluation import locked

METRICS = ("ap50_95","firing")


def interval_pp(values,minimum):
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    return dict(valid=len(valid),ci95_pp=(100*np.percentile(valid,[2.5,97.5])).tolist()
                if len(valid)>=minimum else None)


def contrast_table(scores,samples=None,minimum=4750):
    table = {}
    for name,letters in CONTRASTS.items():
        row = {}
        for i,metric in enumerate(METRICS):
            points,draws,denoms = {},[],[]
            for seed,g in scores.items():
                values = {a:g[a][metric] for a in ARMS}
                d = effect(values,letters)
                base = baseline(values,letters)
                denoms.append(base)
                point = dict(pp=100*d,relative_pct=100*d/base if base>0 else None)
                if samples is not None:
                    sample = effect({a:samples[seed][a][:,i] for a in ARMS},letters)
                    point.update(interval_pp(sample,minimum))
                    draws.append(sample)
                points[str(seed)] = point
            estimate,denom = mean(p["pp"] for p in points.values()),mean(denoms)
            aggregate = dict(pp=estimate,relative_pct=estimate/denom if denom>0 else None)
            if draws:
                aggregate.update(interval_pp(np.mean(draws,axis=0),minimum))
            row[metric] = dict(seeds=points,mean=aggregate)
        table[name] = row
    return table


def thresholds(group):
    out = {}
    for name,(base,spike,retention) in (("fixed","ABC"),("learnable","DEF")):
        b,s,r = group[base],group[spike],group[retention]
        q = s["ap50_95"]/b["ap50_95"] if b["ap50_95"]>0 else None
        reduction = 1-s["firing"]/b["firing"] if b["firing"]>0 else None
        quality = q is not None and q>=.95
        activity = reduction is not None and s["firing"]<=.8*b["firing"]
        out[name] = dict(quality_ratio=q,reduction=reduction,quality_pass=quality,
                         firing_pass=activity,spike_pass=quality and activity,
                         retention_pass=r["ap50_95"]>b["ap50_95"])
    return out


def validation(r):
    return dict(**r["coco"],firing=r["firing_rate"])


def summarize(scores,samples=None,minimum=4750):
    means = {}
    for c in ARMS:
        group = [g[c] for g in scores.values()]
        means[c] = {k:ref.mean([row[k] for row in group]) for k in ref.MEASURES}
        for key in ref.BY_CLASS:
            if key in group[0]:
                means[c][key] = {a:ref.mean([row[key][a] for row in group]) for a in CLASS_NAMES}
    return dict(mean=means,seeds={str(k):v for k,v in scores.items()},
                contrasts=contrast_table(scores,samples,minimum),goals=thresholds(means),
                goals_by_seed={str(k):thresholds(v) for k,v in scores.items()})


def build_results(p,seal,runs,audit,truth,medians,index,scores,samples,draws):
    final,selected,details = {},{},[]
    for e in seal["runs"]:
        seed,code = e["seed"],e["code"]
        rows = runs[seed][code]
        val = rows[e["epoch"]-1]
        final.setdefault(seed,{})[code] = validation(rows[-1])
        selected.setdefault(seed,{})[code] = validation(val)
        require(e["warmup"]==(e["epoch"]<=2) and e["ap"]==val["coco"]["ap50_95"],
                "Incorrect warm-up flag or selected AP")
        if e["imported"]:
            replay = next(c for c in audit["checks"] if c["entry"]["sha256"]==e["sha256"]
                          and c["entry"]["seed"]==seed and c["entry"]["arm"]==e["arm"])
            fixed = replay["observation"]
        trajectory = []
        for r in rows:
            data = {key:r[key] for key in ("epoch","train_firing","firing_rate","train_spikes",
                    "train_elements","penalized_fraction","penalty","silent_unit_fraction",
                    "first_layer_grad_norm","detection","objectness","weight_stats","elapsed_s","train_s")}
            data["validation"] = r["coco"]
            if e["imported"]:
                data.update(encoder=dict(decay=.3,event_weight=.8,v_th=1.,tau_ms=None),encoder_grad={},
                            val_encoding=fixed,encoding_source="fixed validation replay")
            else:
                data.update(encoder=r["encoder"],encoder_grad=r["encoder_grad"],
                            val_encoding=r["val_encoding"],encoding_source="epoch log")
            trajectory.append(data)
        details.append(dict(**e,loss=LOSSES[e["arm"]],source=index["provenance"][e["key"]],
                            trajectory=trajectory,elapsed_s=sum(r["elapsed_s"] for r in rows),
                            target=rows[-1]["target"],steps=rows[-1]["step"],validations=len(rows),
                            warm_reference=sum(r["train_spikes"] for r in rows[:2])/
                                           sum(r["train_elements"] for r in rows[:2])))
    budget = dict(runs=len(details),epochs=sum(e["validations"] for e in details),
                  steps=sum(e["steps"] for e in details),imported=sum(e["imported"] for e in details),
                  new_steps=sum(e["steps"] for e in details if not e["imported"]),
                  new_elapsed_s=sum(e["elapsed_s"] for e in details if not e["imported"]))
    require((budget["runs"],budget["epochs"],budget["steps"])==(18,144,36864),"Incomplete matrix")
    require(budget["imported"]==audit["budget"]["imported"],"Incorrect import count")
    setup = p["config"]
    require(len(draws["indices"])==setup["bootstrap"]==5000 and draws["seed"]==84017,
            "Unexpected bootstrap protocol")
    return dict(level="pilot",cohort=truth["level"],reason=truth["reason"],protocol=p["id"],
                runtime=p["runtime"],selection=digest(seal),evaluator=seal["evaluator"],
                renderer_sha256=file_digest(Path(__file__)),decision=seal["decision"],budget=budget,
                intensity=seal["intensity"],runs=details,median=medians,
                validation_final=summarize(final),validation_best=summarize(selected),
                evaluation=summarize(scores,samples,setup["min_valid_bootstrap"]),
                diagnostic={c:ref.aggregate_diagnostics(scores,c) for c in ARMS},
                recordings=len(draws["records"]),windows=len(truth["targets"]),
                bootstrap=dict(sha256=digest(draws),seed=draws["seed"],n=len(draws["indices"]),
                               min_valid=setup["min_valid_bootstrap"],level=.95))


def pct(v):
    return "—" if v is None else f"{100*v:.4f}%"


def num(v):
    return "—" if v is None else f"{v:+.5f}"


def yes(v):
    return "đạt" if v else "chưa đạt"


def class_csv(d):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["pilot","cohort","seed","arm","encoder","loss","class","AP50","recall50",
                     "E00_group","gt","before","before_top_class","after_NMS"])
    test = d["evaluation"]
    for seed,group in [*test["seeds"].items(),("mean",test["mean"])]:
        for c,row in group.items():
            diagnostics = d["diagnostic"][c] if seed=="mean" else row["diagnostics"]
            for name in CLASS_NAMES:
                for level in ("all","empty","lost","low","high"):
                    key = name if level=="all" else name+"/retention/"+level
                    g = diagnostics.get(key,{})
                    writer.writerow(["pilot",d["cohort"],seed,c,ARMS[c][0],LOSSES[ARMS[c][1]],name,
                                     row["ap50_by_class"][name],row["recall50_by_class"][name],level,
                                     *[g.get(k,0) for k in ("gt","before","before_top_class","after")]])
    return buf.getvalue()


def render(d):
    b,decision = d["budget"],d["decision"]
    a,l = (decision["validation"][k] for k in "AD")
    ev = d["evaluation"]
    kind = decision["encoder"].title()+" Leaky"
    lines = ["# ev-CIVIL W60/T16 · Fixed và Learnable Leaky · pilot","",
        f"**Chọn {kind} cho Phase 3** theo BCE validation epoch 8. Fixed đạt {pct(a['ap'])} "
        f"mAP50–95 với firing {pct(a['firing'])}. Learnable đạt {pct(l['ap'])} với firing "
        f"{pct(l['firing'])}. Đây là lựa chọn vận hành trên ba seed. Nếu mAP bằng nhau, ưu tiên "
        "firing thấp hơn rồi Fixed.","",
        f"**{d['cohort']}** · {d['recordings']} recording · {d['windows']} cửa sổ. "
        +("Field đã dùng ở Phase 1. Mọi so sánh chỉ mang tính mô tả." if d["cohort"]=="field_reused"
          else "Validation dùng cả chọn lẫn chấm mô hình, có thiên lệch lựa chọn. "+str(d["reason"])),"",
        f"{b['runs']} lượt, {b['steps']:,} cập nhật và {b['epochs']} lần validation. Nhập {b['imported']} "
        f"lượt Fixed. Chạy mới {b['runs']-b['imported']} lượt, {b['new_steps']:,} cập nhật "
        f"trong {b['new_elapsed_s']/3600:.2f} giờ theo log epoch. GPU {d['runtime']['gpu']}. "
        "Firing đo spike LIF backbone trên tổng phần tử, chưa có số đo năng lượng.","",
        "[Quyết định](encoder_selection.json) · [Protocol](protocol.json) · [Kiểm định](reuse_audit.json) · "
        "[Kết quả](results.json) · [Theo lớp](classes.csv) · [Mẫu bootstrap](bootstrap_draws.json) · "
        "[Bằng chứng](evidence.json) · [GT](targets.json)","",
        "## Chất lượng detection và firing","",
        "Mỗi ô là trung bình ba seed. P là COCO mAP50–95. Best lấy P validation cao nhất, hòa lấy epoch sớm. "
        "Các cột chấm dùng best của từng lượt. Score 0,001, NMS từng lớp IoU 0,5, tối đa 300 detection, "
        "COCO maxDets 1/10/100.","",
        "| Mã | Encoder | Loss | P val cuối | P val best | P chấm | AP50 | AP75 | Firing chấm |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for c,(k,loss) in ARMS.items():
        score = ev["mean"][c]
        cells = [d[s]["mean"][c]["ap50_95"] for s in ("validation_final","validation_best")]
        cells.extend(score[m] for m in ref.MEASURES)
        lines.append(f"| {c} | {k} | {LOSSES[loss]} | "+" | ".join(map(pct,cells))+" |")
    lines += ["","### Mục tiêu so với BCE cùng encoder","",
              "| Encoder | P Spike / BCE ≥95% | Giảm firing ≥20% | Spike đồng thời | P Retention > BCE |",
              "|---|---:|---:|---|---|"]
    for k,g in ev["goals"].items():
        lines.append(f"| {k} | {pct(g['quality_ratio'])} | {pct(g['reduction'])} | "
                     f"{yes(g['spike_pass'])} | {yes(g['retention_pass'])} |")
    lines += ["","Các mục tiêu trên dùng ước lượng điểm. Chênh lệch nhỏ trên tập đã dùng cần xác nhận độc lập.",
              "","## Hiệu ứng ghép cặp","",
              "Δ tính bằng điểm phần trăm trong từng seed, rồi lấy trung bình. Số âm ở firing biểu thị giảm "
              "hoạt động. Cột tương đối chia cho trung bình đối chứng, với tương tác chia cho hiệu ứng Fixed "
              "khi dương. Dấu — biểu thị thiếu mẫu số dương hoặc thiếu lượt bootstrap hợp lệ.","",
              "CI 95% mô tả từ 5.000 mẫu ghép cặp theo recording, phân tầng lớp chính, seed 84017. "
              "Mỗi bản sao có ID riêng. Tính lại COCO gộp và tổng spike / phần tử trên cùng mẫu ở mọi nhánh. "
              "Cần ≥4.750 lượt hợp lệ. CI phản ánh biến thiên recording, chưa bao gồm lấy mẫu lại seed.",""]
    for metric,title in (("ap50_95","mAP50–95"),("firing","Firing")):
        lines += [f"### {title}","","| Hiệu ứng | 11027 | 24029 | 37031 | Trung bình | CI 95% | Tương đối | n |",
                  "|---|---:|---:|---:|---:|---|---:|---:|"]
        for effect_name,measures in ev["contrasts"].items():
            row = measures[metric]
            g = row["mean"]
            ci = " đến ".join(map(num,g["ci95_pp"])) if g["ci95_pp"] else "—"
            rel = num(g["relative_pct"])+("%" if g["relative_pct"] is not None else "")
            pp = " | ".join(num(row["seeds"][str(seed)]["pp"]) for seed in decision["seeds"])
            lines.append(f"| {effect_name} | {pp} | {num(g['pp'])} | {ci} | {rel} | {g['valid']} |")
        lines.append("")
    lines += ["## Theo lớp và vùng retention thấp","",
              "Mốc thấp theo trung vị E00 trên train ở từng lớp, với K > 0. Cùng danh sách GT ở mọi nhánh. "
              "Độ bao phủ là tỷ lệ GT có box đúng lớp tại IoU ≥0,5 trước lọc và sau NMS. Trước lọc xét "
              "mọi lớp có score dương. CSV có thêm lớp dự đoán cao nhất, nhóm N = 0, K = 0 và nhóm cao. "
              "AP50 và recall@50 COCO tính cho cả lớp. Số GT gộp ở hàng trung bình tính cả ba seed.","",
              "| Nhánh | Lớp | Mốc E00 | AP50 | Recall@50 | GT thấp × seed | Trước lọc | Sau NMS |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c,r in ev["mean"].items():
        for name in CLASS_NAMES:
            low = d["diagnostic"][c].get(name+"/retention/low",{})
            rates = low.get("rates",{})
            lines.append(f"| {c} | {name} | {pct(d['median'][name])} | {pct(r['ap50_by_class'][name])} "
                         f"| {pct(r['recall50_by_class'][name])} | {low.get('gt',0)} "
                         f"| {pct(rates.get('before'))} | {pct(rates.get('after'))} |")
    lines += ["","## Kiểm tra từng lượt","",
              "Từ bước 513, Spike cộng 100 × max(0, F_batch − θ). θ = 0,8 × firing của 512 bước train "
              "đầu, riêng theo seed và encoder. Retention tính lại K/N từ spike hiện tại, giữ gradient "
              "của đường detector. δ đo trung bình |w − 1| trên mọi positive sau warm-up.","",
              "| Seed | δ Fixed | δ Learnable | So cường độ |","|---|---:|---:|---|"]
    for s,v in d["intensity"].items():
        lines.append(f"| {s} | {v['C']['delta']:.5f} | {v['F']['delta']:.5f} | "
                     +("đạt" if v["comparable"] else "nhiễu cường độ")+" |")
    lines += ["","Cờ nhiễu khi δ < 0,05 hoặc chênh > 0,01 trong cùng seed. Dấu * ở best chỉ checkpoint "
              "warm-up trước can thiệp, không thể quy kết hiệu quả cho loss. Bit đổi so với E00 "
              "tính trên toàn validation tại epoch 8. Tham số Fixed bất biến, dùng thống kê chấm lại. "
              "Cột nguồn ghi nguồn của dự đoán.","",
              "| Seed | Nhánh | Best | P val cuối | P chấm | Firing chấm | θ | Bit đổi | τ cuối (ms) | w | Vth | Nguồn |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in d["runs"]:
        seed,c = str(e["seed"]),e["code"]
        row = e["trajectory"][-1]
        test = ev["seeds"][seed][c]
        enc = row["encoder"]
        tau = f"{enc['tau_ms']:.6f}" if enc["tau_ms"] else "—"
        lines.append(f"| {seed} | [{c}]({e['path']}) | {e['epoch']}{'*' if e['warmup'] else ''} | "
                     f"{pct(row['validation']['ap50_95'])} | {pct(test['ap50_95'])} | {pct(test['firing'])} "
                     f"| {e['target']:.6f} | {row['val_encoding']['bit_delta']:.7%} | {tau} "
                     f"| {enc['event_weight']:.6f} | {enc['v_th']:.6f} | {e['source']} |")
    lines += ["","Các lịch sử, gradient, firing train/validation, histogram retention và số spike theo recording "
              "nằm trong [kết quả chi tiết](results.json). Gói chứa dữ liệu dẫn xuất, giữ riêng tư.",""]
    return "\n".join(lines)


def publish(folder,d):
    md,classes = render(d),class_csv(d)
    locked(folder/"results.json",d)
    require(read(folder/"results.json")==d,"JSON round trip differs")
    for name,text in (("classes.csv",classes),("report.md",md)):
        dest = folder/name
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(text.encode("utf8"))
            tmp.replace(dest)
        require(dest.read_bytes()==text.encode("utf8"),f"Changed publication {name}")
    links = re.findall(r"\]\(([^)]+)\)",md)
    require(len(links)>=26 and "pilot" in md and all((folder/link).is_file() for link in links),
            "Missing pilot flag or broken report link")
