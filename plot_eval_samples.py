#!/usr/bin/env python3
"""eval_detail_iou*.csv -> (1) 날짜별 GT vs 검출 타임라인(TP/FP/FN 색), (2) 오류 블록 표(csv+LaTeX), (3) 데이터 통계.

사용:
  python plot_eval_samples.py data_sample/AD/result/MBC_5day/eval_detail_iou0.5.csv --out sample_out
컬럼: date,type,pred_start,pred_end,gt_start,gt_end,iou  (type: TP/FP/FN/IGN 등)
"""
import argparse, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COL = {"TP": "#2ca02c", "FP": "#d62728", "FN": "#7f7f7f", "IGN": "#c9c9c9"}
TOTAL = 7200.0

def ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))

def fmt(sec):
    sec = int(round(sec)); return f"{sec//3600}:{sec%3600//60:02d}:{sec%60:02d}"

def draw_day(ax, d, title):
    # 윗줄(y=1): GT  /  아랫줄(y=0): 검출
    for _, r in d.iterrows():
        t = r["type"]
        c = COL.get(t, "#999999")
        if t in ("TP", "FN") and pd.notna(r.gt_start):
            ax.barh(1, r.gt_end - r.gt_start, left=r.gt_start, height=0.6,
                    color=c if t == "TP" else "white", edgecolor=c, hatch="//" if t == "FN" else None, lw=1.2)
        if t in ("TP", "FP") and pd.notna(r.pred_start):
            ax.barh(0, r.pred_end - r.pred_start, left=r.pred_start, height=0.6, color=c, edgecolor="k", lw=0.4)
        if t == "IGN":
            s, e = (r.pred_start, r.pred_end) if pd.notna(r.pred_start) else (r.gt_start, r.gt_end)
            ax.barh(0, e - s, left=s, height=0.6, color=c)
    ax.set_xlim(0, TOTAL); ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Detected", "Ground truth"])
    ax.set_xticks(range(0, 7201, 900)); ax.set_xticklabels([fmt(x)[:-3] for x in range(0, 7201, 900)])
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--out", default="sample_out")
    ap.add_argument("--iou", default="0.5", help="그림 제목에 표시할 IoU 임계값")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv)
    df["date"] = df["date"].astype(str)
    dates = sorted(df.date.unique())

    # 통계
    rows = []
    for dt in dates:
        d = df[df.date == dt]; n = lambda t: int((d.type == t).sum())
        tp, fp, fn = n("TP"), n("FP"), n("FN")
        rows.append(dict(date=dt, n_gt=tp + fn, n_det=tp + fp, TP=tp, FP=fp, FN=fn))
    st = pd.DataFrame(rows); st.to_csv(f"{a.out}/stats.csv", index=False)
    print(st.to_string(index=False))

    # 날짜별 그림 + 전체 한 장
    fig, axes = plt.subplots(len(dates), 1, figsize=(11, 1.6 * len(dates) + 0.8), sharex=True)
    axes = [axes] if len(dates) == 1 else list(axes)
    for ax, dt in zip(axes, dates):
        d = df[df.date == dt]; r = st[st.date == dt].iloc[0]
        draw_day(ax, d, f"{dt}  GT={r.n_gt}  TP={r.TP} FP={r.FP} FN={r.FN}")
    axes[-1].set_xlabel("Time in broadcast (h:mm)")
    fig.legend(handles=[Patch(color=COL["TP"], label="TP"), Patch(color=COL["FP"], label="FP"),
                        Patch(facecolor="white", edgecolor=COL["FN"], hatch="//", label="FN (missed GT)")],
               loc="upper right", ncol=3, fontsize=9)
    fig.suptitle(f"Ad block detection vs ground truth (IoU >= {a.iou})", x=0.02, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{a.out}/timeline_all.png", dpi=200); plt.close(fig)
    for dt in dates:
        fig, ax = plt.subplots(figsize=(11, 1.9))
        draw_day(ax, df[df.date == dt], f"{dt} (IoU >= {a.iou})")
        fig.tight_layout(); fig.savefig(f"{a.out}/timeline_{dt}.png", dpi=200); plt.close(fig)

    # 오류 블록 표 (FP/FN) + 자동 1차 사유
    errs = []
    for dt in dates:
        d = df[df.date == dt]
        fps = d[d.type == "FP"]; fns = d[d.type == "FN"]; tps = d[d.type == "TP"]
        for _, r in fns.iterrows():
            L = r.gt_end - r.gt_start
            best = None
            for _, p in fps.iterrows():
                o = ov(r.gt_start, r.gt_end, p.pred_start, p.pred_end)
                if o > 0:
                    u = max(r.gt_end, p.pred_end) - min(r.gt_start, p.pred_start)
                    if best is None or o / u > best[0]: best = (o / u, p)
            if best:
                reason = f"경계 불일치 (겹치는 FP와 IoU={best[0]:.2f}<{a.iou})"
            else:
                reason = "미검출 (겹치는 검출 없음)"
            errs.append(dict(date=dt, type="FN", start=fmt(r.gt_start), end=fmt(r.gt_end), length_s=round(L), reason=reason, note=""))
        for _, r in fps.iterrows():
            L = r.pred_end - r.pred_start
            hit = [g for _, g in fns.iterrows() if ov(g.gt_start, g.gt_end, r.pred_start, r.pred_end) > 0]
            if hit:
                reason = "경계 불일치 (겹치는 FN과 짝)"
            else:
                reason = "오검출 (정답 광고와 겹침 없음)"
            errs.append(dict(date=dt, type="FP", start=fmt(r.pred_start), end=fmt(r.pred_end), length_s=round(L), reason=reason, note=""))
    ev = pd.DataFrame(errs)
    ev.to_csv(f"{a.out}/error_blocks.csv", index=False, encoding="utf-8-sig")
    print("\n[오류 블록]"); print(ev.to_string(index=False) if len(ev) else "(없음)")
    with open(f"{a.out}/error_blocks.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{llllrl}\n\\hline\n날짜 & 유형 & 시작 & 끝 & 길이(s) & 원인 \\\\\n\\hline\n")
        for _, r in ev.iterrows():
            f.write(f"{r.date} & {r.type} & {r.start} & {r.end} & {r.length_s} & {r.reason} \\\\\n".replace("<", "$<$").replace("%", "\\%"))
        f.write("\\hline\n\\end{tabular}\n")
    print(f"\n저장: {a.out}/ (timeline_all.png, timeline_<날짜>.png, stats.csv, error_blocks.csv, error_blocks.tex)")

if __name__ == "__main__":
    main()