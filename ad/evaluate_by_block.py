"""
방법 B 결과(cluster-info.csv)를 truth_block.csv의 '블록' 단위로 평가.

기존 1:1 IoU 매칭의 문제: 하나의 GT 블록이 여러 클러스터로 쪼개져 탐지된 경우
(예: 중간에 반복 안 된 광고가 있어서 클러스터가 두 개로 나뉜 경우),
1:1 매칭에서는 그중 하나만 TP로 인정되고 나머지는 FP로 잘못 카운트됨.

수정된 방식 (many-to-one):
  - GT 블록 recall: 겹치는 클러스터가 하나라도 있으면 그 블록은 '찾음'(TP)
  - 클러스터 precision: 어느 GT 블록과도 안 겹치면 그때만 FP
"""
import argparse
import os
import pandas as pd


def load_gt_blocks(date, gt_dir):
    path = os.path.join(gt_dir, f"{date}-truth_block.csv")
    df = pd.read_csv(path)
    return df[["block_start", "block_end"]].drop_duplicates().reset_index(drop=True)


def load_detected(date, result_dir):
    path = os.path.join(result_dir, f"{date}_monitor_raw-filtered-cluster-info.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["Cluster Start", "Cluster Stop"])
    df = pd.read_csv(path)
    return df[["Cluster Start", "Cluster Stop"]]


def overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def evaluate_day(date, gt_dir, result_dir, min_overlap):
    gt = load_gt_blocks(date, gt_dir)
    det = load_detected(date, result_dir)

    gt_hit = [False] * len(gt)
    det_hit = [False] * len(det)

    for gi, g in gt.iterrows():
        for di, d in det.iterrows():
            ov = overlap(g["block_start"], g["block_end"], d["Cluster Start"], d["Cluster Stop"])
            if ov >= min_overlap:
                gt_hit[gi] = True
                det_hit[di] = True

    tp = sum(gt_hit)          # 찾은 GT 블록 수
    fn = len(gt) - tp         # 못 찾은 GT 블록 수
    fp = len(det) - sum(det_hit)  # 어느 블록과도 안 겹치는 클러스터 수

    return tp, fp, fn, len(gt), len(det)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--gt_dir", default="data_sample/AD/input/MBC")
    ap.add_argument("--result_dir", default=".")
    ap.add_argument("--min_overlap", type=float, default=1.0,
                     help="이 초 이상 겹쳐야 매칭으로 인정 (기본 1초)")
    args = ap.parse_args()

    total_tp = total_fp = total_fn = 0
    print(f"{'date':10s} {'GT':>4s} {'Det':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for date in args.dates:
        tp, fp, fn, n_gt, n_det = evaluate_day(date, args.gt_dir, args.result_dir, args.min_overlap)
        p, r, f1 = prf(tp, fp, fn)
        print(f"{date:10s} {n_gt:4d} {n_det:4d} {tp:4d} {fp:4d} {fn:4d} {p:6.3f} {r:6.3f} {f1:6.3f}")
        total_tp += tp
        total_fp += fp
        total_fn += fn

    p, r, f1 = prf(total_tp, total_fp, total_fn)
    print("-" * 60)
    print(f"{'TOTAL':10s} {'':4s} {'':4s} {total_tp:4d} {total_fp:4d} {total_fn:4d} {p:6.3f} {r:6.3f} {f1:6.3f}")


if __name__ == "__main__":
    main()
