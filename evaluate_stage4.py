"""
Stage 4 (Panako 광고 검출) 평가 스크립트
- Ground truth: ground_truth_all.csv (date, start, end)
- Detected:     results_mbc/{date}_monitor-cluster-info.csv (Cluster Start, Cluster Stop)
- 지표: IoU 기반 Precision / Recall / F1 (segment-level)

사용:
  python evaluate_stage4.py \
    --gt ground_truth_all.csv \
    --results_dir results_mbc/ \
    --iou_thresh 0.3 \
    --start_day 20260603     # D3부터 (D1=store전용, D2=monitor실패)
"""

import os, csv, argparse
from pathlib import Path

def iou(a_s, a_e, b_s, b_e):
    inter = max(0, min(a_e, b_e) - max(a_s, b_s))
    union = max(a_e, a_s) + max(b_e, b_s) - min(a_s, b_s) - min(a_e, b_e)  # wrong
    union = (a_e - a_s) + (b_e - b_s) - inter
    if union <= 0: return 0.0
    return inter / union

def load_gt(gt_path):
    gt = {}
    with open(gt_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            date = row["date"]
            gt.setdefault(date, []).append((float(row["start"]), float(row["end"])))
    return gt

def load_detected(results_dir, date):
    """cluster-info.csv에서 Cluster Start/Stop 읽기"""
    fpath = Path(results_dir) / f"{date}_monitor-cluster-info.csv"
    if not fpath.exists():
        return []
    segs = []
    with open(fpath) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                s = float(row["Cluster Start"])
                e = float(row["Cluster Stop"])
                if e - s >= 10:   # 10초 미만 노이즈 제거
                    segs.append((s, e))
            except (ValueError, KeyError):
                continue
    return segs

def evaluate_day(gt_segs, det_segs, iou_thresh):
    """한 날치 TP/FP/FN 계산"""
    matched_gt = set()
    tp = 0
    for d_s, d_e in det_segs:
        best_iou = 0.0
        best_j   = -1
        for j, (g_s, g_e) in enumerate(gt_segs):
            if j in matched_gt: continue
            v = iou(d_s, d_e, g_s, g_e)
            if v > best_iou:
                best_iou = v
                best_j   = j
        if best_iou >= iou_thresh:
            tp += 1
            matched_gt.add(best_j)
    fp = len(det_segs) - tp
    fn = len(gt_segs)  - tp
    return tp, fp, fn

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt",          default="ground_truth_all.csv")
    parser.add_argument("--results_dir", default="results_mbc/")
    parser.add_argument("--iou_thresh",  type=float, default=0.3)
    parser.add_argument("--start_day",   default="20260603",
                        help="평가 시작 날짜 (D1=store전용, D2=monitor실패이면 20260603)")
    args = parser.parse_args()

    gt_all = load_gt(args.gt)

    dates = sorted(d for d in gt_all if d >= args.start_day)
    print(f"평가 기간: {dates[0]} ~ {dates[-1]}  ({len(dates)}일)")
    print(f"IoU threshold: {args.iou_thresh}")
    print()

    total_tp = total_fp = total_fn = 0
    day_results = []

    for date in dates:
        gt_segs  = gt_all.get(date, [])
        det_segs = load_detected(args.results_dir, date)

        if not det_segs:
            # monitor 결과 없음 → 전부 FN
            tp, fp, fn = 0, 0, len(gt_segs)
        else:
            tp, fp, fn = evaluate_day(gt_segs, det_segs, args.iou_thresh)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2*p*r / (p+r) if (p+r) > 0 else 0.0
        flag = "⚠" if not det_segs else ""
        day_results.append((date, len(gt_segs), len(det_segs), tp, fp, fn, p, r, f, flag))

    # ---- 일별 출력 ----
    print(f"{'날짜':12} {'GT':>3} {'Det':>4} {'TP':>3} {'FP':>3} {'FN':>3}  {'P':>5}  {'R':>5}  {'F1':>5}")
    print("-" * 65)
    for (date, n_gt, n_det, tp, fp, fn, p, r, f, flag) in day_results:
        print(f"{date}  {n_gt:3d}  {n_det:4d}  {tp:3d}  {fp:3d}  {fn:3d}  "
              f"{p:5.3f}  {r:5.3f}  {f:5.3f}  {flag}")

    # ---- 전체 집계 ----
    P  = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    R  = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    F1 = 2*P*R / (P+R) if (P+R) > 0 else 0.0

    print("-" * 65)
    print(f"\n{'[전체 집계]':}")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"  Precision : {P:.4f}  ({P*100:.1f}%)")
    print(f"  Recall    : {R:.4f}  ({R*100:.1f}%)")
    print(f"  F1        : {F1:.4f}  ({F1*100:.1f}%)")
    print()
    print(f"  * 평가 기준: IoU ≥ {args.iou_thresh}")
    print(f"  * D1(20260601): store 전용 제외")
    print(f"  * D2(20260602): monitor 실패 — FN으로 집계")

    # CSV 저장
    out = "stage4_eval_results.csv"
    with open(out, "w") as f:
        f.write("date,n_gt,n_det,tp,fp,fn,precision,recall,f1\n")
        for (date, n_gt, n_det, tp, fp, fn, p, r, fval, _) in day_results:
            f.write(f"{date},{n_gt},{n_det},{tp},{fp},{fn},{p:.4f},{r:.4f},{fval:.4f}\n")
    print(f"\n일별 결과 저장: {out}")

if __name__ == "__main__":
    import sys
    # --sweep 플래그: 여러 IoU threshold 한번에 비교
    if "--sweep" in sys.argv:
        parser2 = argparse.ArgumentParser()
        parser2.add_argument("--gt",          default="ground_truth_all.csv")
        parser2.add_argument("--results_dir", default="results_mbc/")
        parser2.add_argument("--start_day",   default="20260603")
        parser2.add_argument("--sweep",       action="store_true")
        args2 = parser2.parse_args()
        gt_all = load_gt(args2.gt)
        dates  = sorted(d for d in gt_all if d >= args2.start_day)
        print(f"평가 기간: {dates[0]} ~ {dates[-1]}  ({len(dates)}일)\n")
        print(f"{'IoU':>6} {'TP':>5} {'FP':>5} {'FN':>5}  {'P':>6}  {'R':>6}  {'F1':>6}")
        print("-" * 50)
        for thresh in [0.1, 0.2, 0.3, 0.4, 0.5]:
            total_tp = total_fp = total_fn = 0
            for date in dates:
                gt_segs  = gt_all.get(date, [])
                det_segs = load_detected(args2.results_dir, date)
                if not det_segs:
                    total_fn += len(gt_segs)
                else:
                    tp, fp, fn = evaluate_day(gt_segs, det_segs, thresh)
                    total_tp += tp; total_fp += fp; total_fn += fn
            P  = total_tp/(total_tp+total_fp) if (total_tp+total_fp) else 0
            R  = total_tp/(total_tp+total_fn) if (total_tp+total_fn) else 0
            F1 = 2*P*R/(P+R) if (P+R) else 0
            print(f"{thresh:>6.1f} {total_tp:>5} {total_fp:>5} {total_fn:>5}  "
                  f"{P*100:>5.1f}%  {R*100:>5.1f}%  {F1*100:>5.1f}%")
    else:
        main()
