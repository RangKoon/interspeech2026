#!/usr/bin/env python3
"""
{date}-adrefs-compare-ad-result-by-ad.csv (검출 결과) 를
data_sample/AD/input/MBC/{date}-truth_block.csv (GT) 와 비교해서
구간 탐지 IoU 기반 P/R/F1과, 회사명까지 맞은 개별 광고 식별 P/R/F1을 계산한다.

사용법:
  python ad/evaluate_by_ad.py \
      --dates 20241125 20241126 20260102 20260103 20260104 20260105 20260106 20260107 \
      --gt_dir data_sample/AD/input/MBC \
      --iou_thresh 0.3
"""
import argparse
import os
import pandas as pd


def normalize(name: str) -> str:
    return str(name).replace(" ", "").replace("\u3000", "").strip().lower()


def company_match(a: str, b: str) -> bool:
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def iou(a_s, a_e, b_s, b_e) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    union = (a_e - a_s) + (b_e - b_s) - inter
    return inter / union if union > 0 else 0.0


def load_detected(date: str):
    path = f"{date}-adrefs-compare-ad-result-by-ad.csv"
    if not os.path.exists(path):
        print(f"[경고] {path} 없음, 건너뜀")
        return []
    df = pd.read_csv(path)
    return [
        {"start": r["Start (Broadcast)"], "end": r["Stop (Broadcast)"], "company": r["company"]}
        for _, r in df.iterrows()
    ]


def load_gt(date: str, gt_dir: str):
    path = os.path.join(gt_dir, f"{date}-truth_block.csv")
    if not os.path.exists(path):
        print(f"[경고] {path} 없음, 건너뜀")
        return []
    df = pd.read_csv(path)
    df["ad_start"] = pd.to_numeric(df["ad_start"], errors="coerce")
    df["ad_end"]   = pd.to_numeric(df["ad_end"],   errors="coerce")
    df = df.dropna(subset=["ad_start", "ad_end"])
    return [
        {"start": r["ad_start"], "end": r["ad_end"], "company": r["company"]}
        for _, r in df.iterrows()
    ]


def evaluate_day(det, gt, iou_thresh):
    """반환: (interval_tp, id_tp, fp, fn)"""
    matched_gt = set()
    interval_tp = 0
    id_tp = 0
    for d in det:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt):
            if j in matched_gt:
                continue
            v = iou(d["start"], d["end"], g["start"], g["end"])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh:
            interval_tp += 1
            matched_gt.add(best_j)
            if company_match(d["company"], gt[best_j]["company"]):
                id_tp += 1
    fp = len(det) - interval_tp
    fn = len(gt) - interval_tp
    return interval_tp, id_tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--gt_dir", default="data_sample/AD/input/MBC")
    ap.add_argument("--iou_thresh", type=float, default=0.3)
    args = ap.parse_args()

    tot_itp = tot_idtp = tot_fp = tot_fn = 0
    rows = []

    for date in args.dates:
        det = load_detected(date)
        gt  = load_gt(date, args.gt_dir)
        if not det and not gt:
            continue
        itp, idtp, fp, fn = evaluate_day(det, gt, args.iou_thresh)
        ip, ir, iF1 = prf(itp, fp, fn)
        dp, dr, dF1 = prf(idtp, fp, fn)  # 식별까지 맞은 것만 TP로 본 P/R/F1 (같은 fp/fn 분모 사용)
        rows.append({
            "date": date, "검출": len(det), "GT": len(gt),
            "구간P": round(ip, 3), "구간R": round(ir, 3), "구간F1": round(iF1, 3),
            "식별P": round(dp, 3), "식별R": round(dr, 3), "식별F1": round(dF1, 3),
        })
        tot_itp += itp; tot_idtp += idtp; tot_fp += fp; tot_fn += fn

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    ip, ir, iF1 = prf(tot_itp, tot_fp, tot_fn)
    dp, dr, dF1 = prf(tot_idtp, tot_fp, tot_fn)
    print(f"\n=== 전체 ({len(args.dates)}일치, IoU>={args.iou_thresh}) ===")
    print(f"구간 탐지(회사 무관)   P={ip:.3f} R={ir:.3f} F1={iF1:.3f}")
    print(f"개별 광고 식별(회사 일치) P={dp:.3f} R={dr:.3f} F1={dF1:.3f}")


if __name__ == "__main__":
    main()
