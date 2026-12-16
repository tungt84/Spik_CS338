"""Rebuild all comparisons from sealed predictions without access to Field event files."""
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

import evcivil_loss_comparison as run
from convergence_data import digest, file_digest
from convergence_metrics import CLASS_NAMES, coco_metrics
from loss_comparison_data import cached, read
from loss_comparison_evaluation import diagnostics, evidence_path, latency_summary, load_predictions, locked
from loss_comparison_statistics import decisions, make_draws, multiplicities, payload, score

MEASURES = ("ap50_95","ap50","ap75","firing")
BY_CLASS = ("ap50_by_class","recall50_by_class")


def mean(values):
    return float(np.mean(values)) if all(x is not None for x in values) else None


def average(rows):
    out = {k:mean([r[k] for r in rows]) for k in MEASURES}
    for key in BY_CLASS:
        out[key] = {c:mean([r[key][c] for r in rows]) for c in CLASS_NAMES}
    return out


def delta(x,y):
    if x is None or y is None:
        return dict(pp=None,relative_pct=None)
    return dict(pp=100*(x-y),relative_pct=100*(x-y)/y if y>0 else None)


def comparisons(scores,extra):
    pairs = [("S","B"),("R","B"),("D","B"),("R","D")]
    if extra:
        pairs += [(extra,a) for a in ("B","S",extra[1])]
    return {a+"-"+b:{key:delta(scores[a][key],scores[b][key]) for key in MEASURES} for a,b in pairs}


def verify_truth(truth,seal,field,protocol):
    targets = truth["targets"]
    ids = [x["id"] for x in targets]
    stats = truth["stats"]
    if (truth["selection"]!=digest(seal) or stats["ids_hash"]!=digest(ids)
            or len(set(ids))!=len(targets) or len(ids)!=stats["windows"]):
        raise ValueError("Mismatched cohort or repeated window")
    if seal["evidence"]=="validation_only":
        if stats["sha256"]!=protocol["cache"]["splits"]["val"]["sha256"]:
            raise ValueError("Validation fallback mismatch")
    else:
        if len(targets)!=256 or len({t["record"] for t in targets})!=32:
            raise ValueError("Missing Field samples")
        for (rec,ts,gt),t in zip(field["rows"],targets,strict=True):
            if (rec!=t["record"] or t["id"]!=f'{field["records"][rec]["label"]}:{ts}'
                    or digest([t["boxes"],t["labels"]])!=gt):
                raise ValueError(f"Changed Field labels {rec}")


def score_run(folder,seal,entry,truth,draws,weights,medians):
    p,environment = load_predictions(evidence_path(folder,entry),seal,entry,truth)
    targets = truth["targets"]
    result,dist = score(targets,p,draws,weights)
    original = coco_metrics(*payload(targets,p))
    for key in ("ap50_95","ap50","ap75","ap50_by_class","coco_max_dets"):
        if original[key]!=result[key]:
            raise ValueError(f"COCO mismatch in {entry['path']} {key}")
    repeated = np.flatnonzero((weights>1).any(1) & np.isfinite(dist[:,0]))
    if len(repeated):
        i = int(repeated[0])
        reference = coco_metrics(*payload(targets,p,draws["indices"][i],draws["records"]))
        np.testing.assert_allclose(dist[i,0],reference["ap50_95"],atol=1e-14,rtol=1e-12)
    result.update(prediction_hash=digest(p),runtime=environment,
                  diagnostics=diagnostics(targets,p,medians),verified_repeated_draw=bool(len(repeated)))
    return result,dist


def aggregate_diagnostics(scores,arm):
    groups = defaultdict(lambda:dict(gt=0,before=0,before_top_class=0,after=0))
    for seed in scores:
        for key,counts in scores[seed][arm]["diagnostics"].items():
            for measure,count in counts.items():
                groups[key][measure] += count
    for d in groups.values():
        d["rates"] = {k:d[k]/d["gt"] for k in ("before","before_top_class","after")}
    return dict(groups)


def generate(folder,protocol,seal,runs):
    cfg = protocol["config"]
    field = run.field_status(folder,cfg["smoke"])
    fit = read(folder/"train_fit.json")
    val = cached(folder,protocol["cache"],"val")
    latency = read(folder/"latency.json")
    timings = latency_summary(latency,seal,val)
    truth = read(folder/"targets.json")
    verify_truth(truth,seal,field,protocol)
    draws = make_draws(truth["targets"],field["records"],cfg["bootstrap"],cfg["bootstrap_seed"])
    locked(folder/"bootstrap_draws.json",draws)
    draws = read(folder/"bootstrap_draws.json")
    weights = multiplicities(draws)
    extra = seal["decision"]["extra"]
    arms = list("BSRD")+([extra] if extra else [])
    samples = defaultdict(list)
    scores, details = {},[]
    denominators = None
    for e in seal["runs"]:
        seed,arm = e["seed"],e["arm"]
        rows = runs[seed][arm]
        selected = rows[e["epoch"]-1]
        result,dist = score_run(folder,seal,e,truth,draws,weights,fit["retention_median"])
        counts = {r:t[1] for r,t in result["activity"].items()}
        if denominators is not None and counts!=denominators:
            raise ValueError("Recording activity denominators changed")
        denominators = counts
        scores.setdefault(str(seed),{})[arm] = result
        samples[arm].append(dist)
        reference = sum(r["train_spikes"] for r in rows[:2])/sum(r["train_elements"] for r in rows[:2])
        ws = run.summarize_weights([b for row in rows[2:] for b in row["anchor_batches"]])
        active = any(r["penalized_fraction"]>0 for r in rows[2:]) if arm=="S" else ws["changed"]>0
        details.append(dict(**e,validation_selected=dict(**selected["coco"],firing=selected["firing_rate"]),
                            validation_last=dict(**rows[-1]["coco"],firing=rows[-1]["firing_rate"]),
                            reference=reference,target=rows[-1]["target"],updates=rows[-1]["step"],
                            validation_count=len(rows),elapsed_s=sum(r["elapsed_s"] for r in rows),
                            weights_summary=ws,intervention_active=active if arm!="B" else None,
                            train=[{k:r[k] for k in ("epoch","train_firing","firing_rate","penalty",
                                   "penalized_fraction","silent_unit_fraction","first_layer_grad_norm",
                                   "objectness","detection","runtime")} for r in rows]))
        print(seed,arm,"AP",result["ap50_95"],"firing",result["firing"],flush=True)
    means = {arm:average([g[arm] for g in scores.values()]) for arm in arms}
    val_means = {split:{a:{k:mean([e[split][k] for e in details if e["arm"]==a]) for k in MEASURES}
                       for a in arms} for split in ("validation_selected","validation_last")}
    differences = {seed:comparisons(group,extra) for seed,group in scores.items()}
    differences["mean"] = comparisons(means,extra)
    points = {a:[means[a]["ap50_95"],means[a]["firing"]] for a in arms}
    distribution = {a:np.mean(samples[a],axis=0) for a in arms}
    environments = {digest(s["runtime"]) for group in scores.values() for s in group.values()}
    mixed = len(environments.union(seal["environments"]))>1
    independent = seal["evidence"]=="field_independent" and not mixed
    inference = decisions(points,distribution,seal["decision"]["conditions"]["intensity"],
                          independent,cfg["min_valid_bootstrap"])
    result = dict(protocol=protocol["id"],selection=digest(seal),evidence=seal["evidence"],
                  reasons=field.get("reasons",["Smoke only"]),mixed_runtime=mixed,independent=independent,
                  sampling=dict(bootstrap=cfg["bootstrap"],seed=draws["seed"],sha256=digest(draws)),
                  controls=dict(records=truth["stats"],train=fit["histogram"],medians=fit["retention_median"]),
                  seeds=scores,means=means,changes=differences,runs=details,**val_means,**inference,
                  latency=timings,latency_runtime=latency["runtime"],combination=seal["decision"],
                  files=read(folder/"evidence.json"),report_source_sha256=file_digest(Path(__file__)),
                  diagnostics={a:aggregate_diagnostics(scores,a) for a in arms})
    text = render(result)
    for link in re.findall(r"\]\(([^)]+)\)",text):
        if link!="results.json" and not (folder/link).is_file():
            raise FileNotFoundError(link)
    locked(folder/"results.json",result)
    report = folder/"report.md"
    if report.exists() and report.read_text(encoding="utf8")!=text:
        raise ValueError("Report differs from previous calculation")
    tmp = report.with_suffix(".tmp")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(report)
    print("All evidence, metrics, draw checks and report links verified.",report)


def pct(v):
    return "—" if v is None else f"{100*v:.4f}%"


def change(v):
    return "—" if v is None else f"{v:+.4f}"


def render(data):
    rows = []
    def line(s=""):
        rows.append(s)
    def header(s):
        line()
        line("## "+s)
        line()
    def table(head):
        line("| "+" | ".join(head.split("|"))+" |")
        line("|" + "---|"*len(head.split("|")))
    def row(*items):
        line("| "+" | ".join(map(str,items))+" |")
    def interval_text(bounds):
        return "—" if not bounds else "["+", ".join(change(x*100) for x in bounds)+"]"
    def yes(v):
        return "chưa xét được" if v is None else "đạt" if v else "không đạt"
    arms = list(data["means"])
    extra = data["combination"]["extra"]
    split = "Validation" if data["evidence"]=="validation_only" else "Field"
    line(f"# So sánh loss SNN trên ev-CIVIL · W60/T16 · {split}")
    line()
    line(f"**{data['evidence']}** · {data['controls']['records']['windows']} cửa sổ từ "
         f"{data['controls']['records']['recordings']} recording · {len(data['seeds'])} seed.")
    line()
    if not data["independent"]:
        line("**BLOCKED cho xác nhận độc lập.** Các so sánh và khoảng tin cậy dưới đây chỉ mô tả pilot.")
        for reason in data["reasons"]:
            line("- "+reason)
        if data["mixed_runtime"]:
            line("- Có thay đổi môi trường. Cần chạy lại đủ các nhánh trong môi trường đồng nhất.")
    line()
    line("B là BCE gốc, S thêm phạt spike, R dùng retention và D dùng mật độ event gốc. "
         "Cả bốn giữ nguyên E00 và detector Spikformer-LIF + YOLOX. "
         "Chọn mAP50–95 validation cao nhất, hòa lấy epoch sớm nhất. Mọi tỷ lệ tính theo từng seed rồi lấy trung bình.")
    header(f"{split} tại checkpoint được chọn")
    def accuracy(arm_list):
        table("Nhánh|mAP50–95|AP50|AP75|Firing|AP50 Crack|Recall50 Crack|AP50 Spalling|Recall50 Spalling|p50 / p95 ms")
        for arm in arm_list:
            g=data["means"][arm]
            ms=data["latency"][arm]
            row(arm,*(pct(g[k]) for k in MEASURES),*(pct(g[k][c]) for c in CLASS_NAMES for k in BY_CLASS),
                f'{ms["p50"]:.2f} / {ms["p95"]:.2f}')
    accuracy(list("BSRD"))
    line()
    line("COCO maxDets 1/10/100, recall ở IoU 0,5 với tối đa 100 dự đoán mỗi lớp/ảnh. "
         "Điểm bằng objectness × xác suất lớp, lọc từ 0,001, NMS theo lớp ở 0,5, tối đa 300 dự đoán/ảnh.")
    line()
    line(f"Forward FP32 batch 1 trên {data['latency_runtime']['gpu']}, 4 lượt làm nóng và 48 cửa sổ validation "
         f"luân phiên mỗi seed/nhánh, tổng {sum(data['latency'][a]['n'] for a in 'BSRD')} mẫu chính. "
         "Đồng bộ CUDA, loại thời gian dựng E00, truyền dữ liệu, reset và NMS. Chưa đo năng lượng.")
    header("Mục tiêu và độ bất định")
    table("Biên|Điểm %|CI 95%|CI 99%|Lượt hợp lệ|Mục tiêu điểm|Chiều CI 99%")
    for key,m in data["margins"].items():
        label={"positive":"dương","negative":"âm","uncertain":"chưa rõ"}[m["direction"]]
        row(key,change(m["value"]*100),interval_text(m["ci95"]),interval_text(m["ci99"]),
            m["valid"],yes(m["point_met"]),m["reason"] or label)
    line()
    line("S_quality = P_S − 0,95 P_B, S_activity = 0,80 F_B − F_S. Ba biên còn lại là chênh lệch mAP50–95. "
         "Giá trị dương thuận lợi cho phương pháp đứng trước. S cần đạt đồng thời cả hai mục tiêu. "
         "R−D chỉ diễn giải khi cường độ đạt điều kiện ở mọi seed.")
    line()
    for name,objective in data["objectives"].items():
        line(f"- **{name}** {yes(objective['point_met'])} theo điểm. "
             f"Mức xác nhận độc lập {objective['confirmation']}.")
    line()
    line("Bootstrap 5.000 lượt ghép cặp theo recording trong từng tầng lớp chính, seed 84017. "
         "Các bản sao nhận ID ảnh riêng. Chấm lại COCO gộp và tỷ lệ tổng spike/tổng phần tử mỗi lượt. "
         "CI 99% hiệu chỉnh Bonferroni cho năm biên. Yêu cầu ≥4.750 lượt hợp lệ. CI chỉ phản ánh biến thiên "
         "recording với các seed đã cố định. Cận chạm 0 chưa phân định được.")
    header("Chênh lệch ghép cặp")
    def diff_table(prefix):
        table("Seed|Cặp|Δ mAP điểm %|Δ mAP tương đối %|Δ firing điểm %|Δ firing tương đối %")
        for seed,group in data["changes"].items():
            for pair,g in group.items():
                if (len(pair.split("-")[0])>1)==prefix:
                    row(seed,pair,*(change(g[k][v]) for k in ("ap50_95","firing") for v in ("pp","relative_pct")))
    diff_table(False)
    header("Validation và ngưỡng lấy từ train")
    table("Seed|Nhánh|Epoch chọn|Warm-up|R_ref|τ|P chọn|F chọn|P cuối|F cuối|Giây")
    for e in data["runs"]:
        row(e["seed"],e["arm"],e["epoch"],"Có" if e["warmup"] else "Không",pct(e["reference"]),pct(e["target"]),
            *(pct(e[g][k]) for g in ("validation_selected","validation_last") for k in ("ap50_95","firing")),
            round(e["elapsed_s"],1))
    line()
    line("Checkpoint chọn ở epoch 1–2 chỉ phản ánh BCE trước can thiệp. Lịch sử từng epoch chứa số đếm spike, "
         "neuron im lặng, gradient, tỷ lệ batch bị phạt và trọng số từng anchor dương.")
    line()
    table("Seed|δ R|δ D|Chạm giới hạn R / D|Đủ điều kiện R−D")
    for seed,d in data["combination"]["intensity"].items():
        row(seed,round(d["R"]["delta"],6),round(d["D"]["delta"],6),
            pct(d["R"]["at_limit"])+" / "+pct(d["D"]["at_limit"]),"Có" if d["valid"] else "Không")
    header("Nhánh kết hợp thăm dò")
    if extra:
        line(f"Chọn {extra} theo validation cuối trước khi chấm Field. So sánh riêng với từng thành phần.")
        line()
        accuracy([extra])
        line()
        diff_table(True)
    else:
        reasons=dict(quality="S giữ dưới 95% mAP",activity="S giảm dưới 20% firing",
                     intensity="cường độ R/D chưa tương đương",box_improved="cả R và D chưa vượt B")
        line("Bỏ qua theo validation cuối vì "+", ".join(reasons[k] for k in data["combination"]["failed"])+".")
    header(f"{split} theo seed")
    table("Seed|Nhánh|mAP50–95|AP50|AP75|Firing|AP50 Crack|Recall50 Crack|AP50 Spalling|Recall50 Spalling")
    for seed,group in data["seeds"].items():
        for arm in arms:
            g=group[arm]
            row(seed,arm,*(pct(g[k]) for k in MEASURES),*(pct(g[k][c]) for c in CLASS_NAMES for k in BY_CLASS))
    header("Chẩn đoán lỗi")
    line("Tỷ lệ GT có ứng viên đúng lớp IoU ≥ 0,5 trước lọc điểm và sau NMS. Mỗi ô ghi trước / sau. "
         "Trước lọc xét mọi cặp anchor–lớp có điểm dương. Tỷ lệ chỉ xét lớp cao nhất cũng có trong JSON. "
         "Đây là độ bao phủ GT, một dự đoán có thể phủ nhiều GT. Kích thước phân theo mốc 32² và 96² pixel. "
         "Retention thấp khi không vượt trung vị train của lớp. Mẫu rỗng và mất tín hiệu tách riêng.")
    line()
    table("Nhóm|GT/seed|"+"|".join(arms))
    for key in sorted(data["diagnostics"]["B"]):
        groups=[data["diagnostics"][a][key] for a in arms]
        row(key,groups[0]["gt"]//len(data["seeds"]),*(pct(g["rates"]["before"])+" / "+pct(g["rates"]["after"]) for g in groups))
    header("Truy vết")
    for f in ("protocol","cache","train_fit","field_manifest","candidates","exclusions","selection",
              "combination","evidence","targets","latency","bootstrap_draws","results"):
        if f in ("field_manifest","candidates","exclusions","combination") and len(data["seeds"])==1:
            continue
        line(f"- [{f}.json]({f}.json)")
    for e in data["runs"]:
        base=str(e["seed"])+"/"+e["arm"]+"/"
        line(f"- {e['seed']} {e['arm']} · [lịch sử]({base}history.json) · [dự đoán]({base}predictions.json.gz) "
             f"· [best]({base}best.pth) · [latest]({base}latest.pth)")
    return "\n".join(rows)+"\n"
