"""Bilingual metric names and descriptive pilot report for the locked Phase 3 study."""
import csv
import io
import json
from pathlib import Path
from statistics import mean

from convergence_data import file_digest
from convergence_metrics import CLASS_NAMES
from encoder_loss_data import read, require
from loss_comparison_evaluation import locked
from spatial_evaluation import weights_and_activity, summarize_region
from spatial_protocol import ARMS, SEEDS

LABEL = {"BCE":"BCE","S":"Spike toàn cục","EQ":"Hai vùng đồng trọng số","SP":"Nền/vật thể 4:1",
         "PAD":"Giãn một ô","R":"Retention","DEN":"Density","H":"Retention + Density",
         "SPH":"SP + H (thăm dò)"}
REASON = {"valid_reference":"thiếu mốc hoặc nhóm yếu","quality":"không giữ 95% mAP BCE",
          "firing":"chưa giảm 20% firing","beats_global":"mAP chưa vượt S",
          "intensity":"cường độ chưa tương đương","beats_controls":"mAP chưa vượt cả BCE, R và DEN",
          "Crack":"giảm độ bao phủ Crack yếu","Spalling":"giảm độ bao phủ Spalling yếu",
          "improves_one":"chưa tăng độ bao phủ ở lớp nào"}


def diagnostics(data,arm,label):
    return data["means"][arm]["diagnostics"].get(label+"/retention/low")


def safety(data,candidate,control):
    summary = {}
    for c in CLASS_NAMES:
        a = diagnostics(data,candidate,c)
        b = diagnostics(data,control,c)
        if not a or not b:
            summary[c] = dict(gt=0,pp=None)
            continue
        require(a["gt"]==b["gt"] and a["gt"]%3==0,"Wrong weak GT count")
        summary[c] = dict(gt=a["gt"]//3,pp=100*(a["rates"]["after"]-b["rates"]["after"]))
    return summary


def details(lock,runs):
    result = []
    for e in lock["runs"]:
        s,a = str(e["seed"]),e["arm"]
        rows = runs[s][a]
        stats,active = weights_and_activity(a,rows)
        require(active and e["warmup"]==(e["epoch"]<=2),"Unusable run")
        pairs = [(r["epoch"],summarize_region(r["regions"])) for r in rows if r.get("regions")]
        result.append(dict(**e,weight_summary=stats,steps=rows[-1]["step"],epochs=len(rows),
                    target=rows[-1]["target"],theta=rows[-1].get("theta"),regional=pairs,
                    seconds=sum(r["elapsed_s"] for r in rows),peak_bytes=rows[-1].get("peak_bytes") and
                    max(r["peak_bytes"] for r in rows),intervention=active,
                    epochs_log=[{k:r.get(k) for k in ("epoch","detection","penalty","penalized_fraction",
                                "first_layer_grad_norm","encoder","encoder_grad","firing_rate","train_firing",
                                "weight_stats","probe","elapsed_s","silent_unit_fraction","coco")} for r in rows]))
    return result


def assemble(folder,p,lock,runs,metrics):
    decision = lock["decision"]
    entries = details(lock,runs)
    independent = [e for e in entries if e["arm"] in ARMS]
    new = [e for e in entries if not e["imported"]]
    budget = dict(arms=8,runs=len(independent),imported=len(entries)-len(new),
                  validations=sum(e["epochs"] for e in independent),updates=sum(e["steps"] for e in independent),
                  new_runs=len(new),new_updates=sum(e["steps"] for e in new),hours=sum(e["seconds"] for e in new)/3600,
                  extra_runs=len(entries)-len(independent),extra_updates=sum(e["steps"] for e in entries if e["arm"]=="SPH"))
    require((budget["runs"],budget["validations"],budget["updates"])==(24,192,49152)
            and budget["extra_runs"]==3*int(decision["run_sph"]) and
            budget["imported"]==3*len(p["plan"]["imported"]),"Unexpected experiment budget")
    for sub,data in metrics.items():
        data["weak_deltas"] = {a+"-"+b:safety(data,a,b) for a,b in (
            ("SP","S"),("SP","BCE"),("H","R"),("H","BCE"),("PAD","SP"),("SP","EQ"))}
        ref = data["means"]["BCE"]
        data["ratios"] = {a:dict(quality=v["ap50_95"]/ref["ap50_95"] if ref["ap50_95"] else None,
                                 reduction=1-v["firing"]/ref["firing"] if ref["firing"] else None)
                          for a,v in data["means"].items()}
    return dict(level="pilot",protocol=p["id"],encoder=lock["encoder"],seeds=lock["seeds"],
                runtime=lock["runtime"],decision=decision,candidates=lock["candidates"],
                candidate_sha256=file_digest(folder/"candidates_locked.json"),budget=budget,
                medians=read(folder/"train_fit.json")["retention_median"],runs=entries,
                renderer=file_digest(Path(__file__)),files=read(folder/"evidence.json"),**metrics)


def class_table(d):
    buf = io.StringIO(newline="")
    w = csv.writer(buf,lineterminator="\n")
    w.writerow(["level","split","seed","arm","class","AP50","recall50","group",
                "gt","before","before_top_class","after_nms","coverage_after_nms"])
    for data in (d["val"],d["evaluation"]):
        for seed,g in [*data["seeds"].items(),("mean",data["means"])]:
            for a,v in g.items():
                for c in CLASS_NAMES:
                    for group in ("all","low","high","empty","lost"):
                        key = c if group=="all" else c+"/retention/"+group
                        obs = v["diagnostics"].get(key,{})
                        n = obs.get("gt",0)
                        w.writerow(["pilot",data["split"],seed,a,c,v["ap50_by_class"][c],
                                    v["recall50_by_class"][c],group,n,obs.get("before",0),
                                    obs.get("before_top_class",0),obs.get("after",0),obs["after"]/n if n else None])
    return buf.getvalue()


def pct(x):
    return f"{x*100:.4f}%" if x is not None else "—"


def delta(x):
    return f"{x:+.4f}" if x is not None else "—"


def table(data):
    lines = ["| Mã | Phương pháp | mAP50–95 | AP50 | AP75 | Firing | Giảm so BCE | Firing FG | Firing BG |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,r in data["means"].items():
        fields = [r[k] for k in ("ap50_95","ap50","ap75","firing")]
        fields += [data["ratios"][a]["reduction"],r["region"]["fg"],r["region"]["bg"]]
        lines.append(f"| {a} | {LABEL[a]} | "+" | ".join(map(pct,fields))+" |")
    lines += ["","**Nhóm retention thấp.** Tính trên cùng GT theo mốc E00 của train. N là số GT mỗi seed. "
              "Độ bao phủ là tỷ lệ GT có dự đoán đúng lớp với IoU ≥0,5, tách khỏi recall COCO.","",
              "| Mã | Lớp | AP50 | Recall@50 | N | Trước lọc | Sau NMS |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for a,r in data["means"].items():
        for c in CLASS_NAMES:
            g = diagnostics(data,a,c) or {}
            rate = g.get("rates",{})
            lines.append(f"| {a} | {c} | {pct(r['ap50_by_class'][c])} | {pct(r['recall50_by_class'][c])} "
                         f"| {g.get('gt',0)//3} | {pct(rate.get('before'))} | {pct(rate.get('after'))} |")
    lines += ["","**Thay đổi độ bao phủ sau NMS** tính theo điểm phần trăm. "
              "Mức âm cho thấy độ bao phủ nhóm đó giảm, kể cả khi mAP tổng tăng.","",
              "| So sánh | Crack | Spalling |","|---|---:|---:|"]
    for key,v in data["weak_deltas"].items():
        lines.append(f"| {key} | {delta(v['Crack']['pp'])} | {delta(v['Spalling']['pp'])} |")
    for metric,title in (("ap","mAP50–95"),("firing","firing")):
        lines.extend(["",f"**Chênh lệch {title}** theo điểm phần trăm.","",
                      "| Cặp | 11027 | 24029 | 37031 | TB | CI 95% | Tương đối | n |",
                      "|---|---:|---:|---:|---:|---|---:|---:|"])
        for key,row in data["effects"].items():
            r = row[metric]
            ci = " đến ".join(map(delta,r["ci95_pp"])) if r["ci95_pp"] else "—"
            by_seed = " | ".join(delta(r["seeds"][str(s)]["pp"]) for s in SEEDS)
            rel = "—" if r["relative_pct"] is None else f"{r['relative_pct']:+.2f}%"
            lines.append(f"| {key} | {by_seed} | {delta(r['pp'])} | {ci} | {rel} | {r['valid']} |")
    return lines


def render(d):
    decision,b = d["decision"],d["budget"]
    selected = ", ".join(decision["candidates"])
    handoff = (f"Chuyển **{selected}** sang Phase 4 để kiểm định độc lập." if selected else
               "**Không có ứng viên cho Phase 4.** Giữ nguyên tập độc lập.")
    lines = ["# Phase 3 · ev-CIVIL W60/T16 · Pilot", "", handoff, "",
             "## Kết luận từ validation cuối epoch 8", "",
             "Cố định Learnable Leaky theo Phase 2. Quyết định dựa trên trung bình ba seed, "
             "dùng điểm chưa làm tròn. Mốc BCE là loss detection gốc.", ""]
    for a,control in (("SP","S"),("H","R")):
        row = d["val"]["means"][a]
        ratios = d["val"]["ratios"][a]
        failed = decision["failed"][a]
        note = "Đạt các điều kiện." if not failed else "Loại vì "+", ".join(REASON[k] for k in failed)+"."
        if not decision["evaluable"]:
            note = "Chưa xét được vì thiếu mốc hoặc nhóm yếu."
        lines += [f"- **{a}** đạt mAP50–95 {pct(row['ap50_95'])}, bằng {pct(ratios['quality'])} mức BCE. "
                  f"Mức giảm firing so với BCE là {pct(ratios['reduction'])}. {note}"]
        contrast = d["val"]["weak_deltas"][a+"-"+control]
        lines.append(f"  So với {control}, độ bao phủ thay đổi {delta(contrast['Crack']['pp'])} điểm "
                     f"phần trăm ở Crack yếu và {delta(contrast['Spalling']['pp'])} ở Spalling yếu.")
        weak = d["val"]["weak_deltas"][a+"-BCE"]
        if any(v["pp"] is not None and v["pp"]<0 for v in weak.values()):
            lines.append(f"  Độ bao phủ giảm so với BCE ở "+
                         ", ".join(k for k,v in weak.items() if v["pp"] is not None and v["pp"]<0)+".")
    lines += ["", "SP phải giữ ≥95% mAP BCE, giảm ≥20% firing và vượt mAP của S. "
              "H phải vượt mAP của cả BCE, R, DEN với cường độ tương đương. "
              "Độ bao phủ sau NMS ở nhóm yếu của cả hai lớp phải giữ hoặc tăng, ít nhất một lớp tăng. "
              "Đối chứng tương ứng là S cho SP và R cho H.","",
              ("SP vượt EQ về mAP. So sánh SP−EQ bên dưới tách thay đổi tỷ lệ phạt."
               if decision["sp_beats_eq"] else "SP chưa vượt EQ về mAP. Chưa thể quy lợi ích riêng cho tỷ lệ phạt 4:1."),
              "PAD chỉ kiểm tra độ nhạy khi giãn mask.",
              ("SPH là thăm dò. Tương tác tính bằng SPH − SP − H + BCE."
               if decision["run_sph"] else "Bỏ qua SPH vì hai hướng chưa cùng đạt điều kiện."),"",
              "## Cách đọc kết quả","",
              "Phase 3A tách spike backbone theo vùng. Từ epoch 3, EQ phạt hai vùng cùng hệ số, "
              "SP giảm hệ số vùng vật thể còn 1/4. PAD giãn vùng vật thể thêm một ô trên mỗi lưới. "
              "Phase 3B dùng mật độ (DEN), retention (R) hoặc phối hợp 50/50 (H) để chỉnh trọng số "
              "BCE objectness dương sau SimOTA. Nhãn dùng để tính loss và chấm điểm. "
              "Khi suy luận, mô hình chỉ nhận event. Mask biểu thị vị trí trên lưới feature, "
              "một neuron ở vùng vật thể vẫn có thể nhận thông tin từ nền.","",
              "CI 95% mô tả từ 5.000 lần bootstrap ghép cặp theo bản ghi, cùng lượt rút cho mọi seed và nhánh. "
              "n là số lần hợp lệ, bỏ CI khi n < 4.750. CI chỉ phản ánh biến thiên do lấy mẫu bản ghi. "
              "Firing là tỷ lệ spike toàn backbone, chưa đo điện năng. Giảm firing dương nghĩa là ít spike hơn. "
              "Trong bảng chênh lệch, lấy nhánh bên trái trừ nhánh bên phải.","",
              "Ngưỡng retention thấp theo E00 trên train là "+
              ", ".join(f"{k} {pct(v)}" for k,v in d["medians"].items())+
              ". Chỉ xét retention dương đến ngưỡng của từng lớp. "
              "Xem [chi tiết theo lớp](classes.csv) để tách không có event (empty) và mất hết tín hiệu (lost). "
              "Dòng mean cộng số đếm của ba seed.",""]
    for key in ("val","evaluation"):
        data = d[key]
        if key=="val":
            title,desc = "Validation phục vụ sàng lọc", "Dùng checkpoint cuối epoch 8."
        else:
            title = "Đánh giá bổ sung sau khi khóa ứng viên"
            desc = ("Field đã dùng ở các phase trước. Chỉ dùng để mô tả khả năng chuyển miền."
                    if data["split"]=="field_reused" else f"Chỉ đánh giá trên validation. {data['reason'] or ''}")
            desc += (" Chọn checkpoint có mAP50–95 validation cao nhất, lấy epoch sớm nhất khi hòa. "
                     "Dấu * chỉ checkpoint trong warm-up, chưa chịu tác động của loss mới.")
        lines += ["## "+title,"",f"{desc} Có {data['windows']} cửa sổ từ {data['bootstrap']['records']} bản ghi.",
                  "",*table(data),""]
    lines += ["## Theo seed và checkpoint","",
              "| Seed | Nhánh | Nguồn | mAP cuối | Epoch chọn | mAP bổ sung | Firing bổ sung | θ FG | θ BG | Phút |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for e in d["runs"]:
        s,a = str(e["seed"]),e["arm"]
        x = d["evaluation"]["seeds"][s][a]
        f,g = e["theta"] or (None,None)
        lines.append(f"| {s} | [{a}]({e['path']}) | {'Phase 2' if e['imported'] else 'Mới'} "
                     f"| {pct(e['last_ap'])} | {e['epoch']}{'*' if e['warmup'] else ''} "
                     f"| {pct(x['ap50_95'])} | {pct(x['firing'])} | {pct(f)} | {pct(g)} | {e['seconds']/60:.1f} |")
    lines += ["","### Cường độ thay đổi objectness","",
              "δ là trung bình |w−1| trên mọi positive epoch 3–8. Mỗi δ phải ≥0,05. "
              "Chênh lệch tuyệt đối giữa H với từng đối chứng phải ≤0,01.","",
              "| Seed | δ R | δ DEN | δ H | H − R | H − DEN | Đạt |", "|---|---:|---:|---:|---:|---:|---|"]
    for seed in SEEDS:
        w = {e["arm"]:e["weight_summary"]["delta"] for e in d["runs"] if e["seed"]==seed}
        good = decision["valid_intensity"][str(seed)]
        lines.append(f"| {seed} | {w['R']:.6f} | {w['DEN']:.6f} | {w['H']:.6f} | "
                     f"{w['H']-w['R']:+.6f} | {w['H']-w['DEN']:+.6f} | {'Có' if good else 'Không'} |")
    lines += ["","### Đối chiếu trọng số epoch 3–8","",
              "GT và anchor đếm theo lượt xuất hiện, không khử trùng giữa các epoch. "
              "Cột mất tín hiệu ghi số GT / số anchor có K = 0 khi N > 0. DEN vẫn dùng được mật độ. "
              "Dấu — ở R do lịch sử Phase 2 chỉ lưu trọng số và số positive đủ điều kiện. "
              "Histogram và các phân vị đầy đủ nằm trong weight_summary của results.json.","",
              "| Seed | Mã | Positive | Trung tính | Chạm biên | P10 | P50 | P90 | Mất tín hiệu |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for e in d["runs"]:
        w = e["weight_summary"]
        if not w["positive"]:
            continue
        lost = (f"{w['gt'].get('lost',0)} / {w['matched'].get('lost',0)}" if "gt" in w else "—")
        q = " | ".join(f"{v:.5f}" for v in w["q0_10_50_90_100"][1:4])
        lines.append(f"| {e['seed']} | {e['arm']} | {w['positive']} | {pct(w['neutral_fraction'])} | "
                     f"{pct(w['at_limit'])} | {q} | {lost} |")
    lines += ["","### Hoạt động của hệ số phạt epoch 3–8","",
              "Đo chuẩn gradient ở convolution đầu tiên của backbone. Cột tổng lấy trung bình mọi bước. "
              "Cột riêng lấy batch có phạt đầu tiên mỗi epoch rồi tính trung bình. "
              "Lượt nhập S thiếu phép đo riêng.","",
              "| Seed | Mã | Penalty | Tỷ lệ batch có phạt | Gradient tổng | Gradient riêng |",
              "|---|---|---:|---:|---:|---:|"]
    for e in d["runs"]:
        if e["arm"] not in ("S","SP","PAD","EQ","SPH"):
            continue
        log = e["epochs_log"][2:]
        probes = [r["probe"]["penalty_grad_norm"] for r in log if r["probe"]]
        probe = f"{mean(probes):.5f}" if probes else "—"
        lines.append(f"| {e['seed']} | {e['arm']} | {mean(r['penalty'] for r in log):.5f} "
                     f"| {pct(mean(r['penalized_fraction'] for r in log))} "
                     f"| {mean(r['first_layer_grad_norm'] for r in log):.5f} | {probe} |")
    lines += ["","## Chi phí và hồ sơ bàn giao","",
              f"{b['runs']} lượt riêng, {b['updates']:,} cập nhật, {b['validations']} mốc validation. "
              f"SPH thêm {b['extra_runs']} lượt và {b['extra_updates']:,} cập nhật. "
              f"Tái sử dụng {b['imported']} lượt. Tổng thời gian các epoch của {b['new_runs']} lượt mới là "
              f"{b['hours']:.2f} giờ trên {d['runtime']['gpu']}, gồm {b['new_updates']:,} cập nhật. "
              "Không tính smoke, replay và đánh giá bổ sung.","",
              "- [Protocol](protocol.json) · [Kiểm tra tái sử dụng](reuse_audit.json) · "
              "[Nhóm validation](validation_groups.json) · [Ngưỡng train](train_fit.json)",
              "- [Quyết định từ validation](screening.json) · [Ứng viên đã khóa](candidates_locked.json) · "
              "[Hash chứng cứ](evidence.json)",
              "- [Kết quả và log từng epoch](results.json) · [Theo lớp](classes.csv) · "
              "[Bootstrap validation](val/bootstrap_draws.json) · [Bootstrap bổ sung](evaluation/bootstrap_draws.json)",
              "- Chi tiết theo lớp LIF và số lần thiếu vùng có trong regions.json cạnh từng tệp dự đoán "
              "và history.json cạnh checkpoint mới.","",f"SHA-256 hồ sơ ứng viên {d['candidate_sha256']}",""]
    return "\n".join(lines)


def publish(folder,p,lock,runs,metrics):
    d = json.loads(json.dumps(assemble(folder,p,lock,runs,metrics),allow_nan=False))
    outputs = {"classes.csv":class_table(d),"report.md":render(d)}
    locked(folder/"results.json",d)
    for name,content in outputs.items():
        path = folder/name
        if path.exists():
            require(path.read_bytes()==content.encode("utf8"),"Different report "+name)
        else:
            temp = path.with_suffix(".partial")
            temp.write_bytes(content.encode("utf8"))
            temp.replace(path)
    print("Phase 3 pilot",d["budget"],"candidates",d["candidates"],folder/"report.md")
