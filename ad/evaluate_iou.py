"""
Stage 4 광고 블록 검출 평가 (IoU 기반, ignore 구간 지원)

입력
  GT      : {gt_dir}/{날짜}-truth_block.csv    (date,block_start,block_end)
  ignore  : {gt_dir}/{날짜}-ignore_block.csv   (date,block_start,block_end)  없으면 무시 구간 없음
  예측    : {result_dir}/{날짜}_monitor_raw-filtered-cluster-info.csv
            (Cluster ID,Cluster Start,Cluster Stop,Cluster Size,Duration)

규칙
  - 매칭: IoU >= 임계값인 (GT, 예측) 쌍을 IoU 큰 순서로 1:1 그리디 매칭 -> TP
  - 매칭 안 된 GT  -> FN
  - 매칭 안 된 예측 -> 기본은 FP, 단 ignore 구간과 조금이라도 겹치면 FP에서 제외(IGN)
  - 예측 파일이 없는 날짜는 건너뜀 (FN으로 세지 않음)
  - 전체 점수는 날짜별 TP/FP/FN을 합산(micro)해서 계산
  - 시간 단위 지표(초 단위 P/R)도 함께 출력: ignore 시간은 예측에서 제외

사용 예 (interspeech2026 폴더에서)
  python ad/evaluate_iou.py --start 20260601 --end 20260605
  python ad/evaluate_iou.py --start 20260601 --end 20260605 --iou 0.3 0.5 0.7
"""
import argparse
import csv
import os
from datetime import datetime, timedelta


def date_range(start, end):
    d = datetime.strptime(start, "%Y%m%d")
    e = datetime.strptime(end, "%Y%m%d")
    while d <= e:
        yield d.strftime("%Y%m%d")
        d += timedelta(days=1)


def read_intervals(path, start_col, stop_col):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                s, e = float(r[start_col]), float(r[stop_col])
            except (ValueError, KeyError, TypeError):
                continue
            if e > s:
                rows.append((s, e))
    return sorted(rows)


def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def iou(a, b):
    inter = overlap(a, b)
    if inter <= 0:
        return 0.0
    return inter / ((a[1] - a[0]) + (b[1] - b[0]) - inter)


def merge_union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def total_len(intervals):
    return sum(e - s for s, e in intervals)


def intersect_len(a_list, b_list):
    a_list, b_list = merge_union(a_list), merge_union(b_list)
    i = j = 0
    tot = 0.0
    while i < len(a_list) and j < len(b_list):
        s = max(a_list[i][0], b_list[j][0])
        e = min(a_list[i][1], b_list[j][1])
        if e > s:
            tot += e - s
        if a_list[i][1] < b_list[j][1]:
            i += 1
        else:
            j += 1
    return tot


def match(gt, pred, thr):
    pairs = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            v = iou(g, p)
            if v >= thr:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, matched = set(), set(), []
    for v, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, v))
    return matched, used_g, used_p


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", default="./data_sample/AD/truth/MBC")
    ap.add_argument("--result_dir", default="./data_sample/AD/result/MBC_5day")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--iou", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--min_len", type=float, default=0.0,
                    help="이 길이(초)보다 짧은 예측 클러스터는 평가에서 제외 (기본 0 = 사용 안 함)")
    ap.add_argument("--out_dir", default=None, help="TP/FP/FN 상세 CSV 저장 폴더 (기본: result_dir)")
    args = ap.parse_args()

    out_dir = args.out_dir or args.result_dir
    os.makedirs(out_dir, exist_ok=True)

    days = []
    for date in date_range(args.start, args.end):
        gt_path = os.path.join(args.gt_dir, f"{date}-truth_block.csv")
        ig_path = os.path.join(args.gt_dir, f"{date}-ignore_block.csv")
        pr_path = os.path.join(args.result_dir, f"{date}_monitor_raw-filtered-cluster-info.csv")
        if not os.path.exists(gt_path):
            print(f"[건너뜀] {date}: GT 없음 ({gt_path})")
            continue
        if not os.path.exists(pr_path):
            print(f"[건너뜀] {date}: 예측 파일 없음 ({pr_path})")
            continue
        gt = read_intervals(gt_path, "block_start", "block_end")
        ig = read_intervals(ig_path, "block_start", "block_end") if os.path.exists(ig_path) else []
        pr = read_intervals(pr_path, "Cluster Start", "Cluster Stop")
        if args.min_len > 0:
            pr = [p for p in pr if p[1] - p[0] >= args.min_len]
        days.append((date, gt, ig, pr))

    if not days:
        print("평가할 날짜가 없습니다.")
        return

    for thr in args.iou:
        print(f"\n===== IoU >= {thr} =====")
        print(f"{'date':10} {'GT':>3} {'PRED':>4} {'TP':>3} {'FP':>3} {'FN':>3} {'IGN':>3} {'P':>6} {'R':>6} {'F1':>6}")
        TP = FP = FN = IGN = 0
        detail = []
        for date, gt, ig, pr in days:
            matched, used_g, used_p = match(gt, pr, thr)
            tp = len(matched)
            fn_idx = [i for i in range(len(gt)) if i not in used_g]
            fp_idx, ign_idx = [], []
            for pi, p in enumerate(pr):
                if pi in used_p:
                    continue
                if any(overlap(p, r) > 0 for r in ig):
                    ign_idx.append(pi)
                else:
                    fp_idx.append(pi)
            fp, fn, ign = len(fp_idx), len(fn_idx), len(ign_idx)
            p, r, f = prf(tp, fp, fn)
            print(f"{date:10} {len(gt):>3} {len(pr):>4} {tp:>3} {fp:>3} {fn:>3} {ign:>3} {p:>6.3f} {r:>6.3f} {f:>6.3f}")
            TP += tp; FP += fp; FN += fn; IGN += ign
            for gi, pi, v in matched:
                detail.append([date, "TP", pr[pi][0], pr[pi][1], gt[gi][0], gt[gi][1], round(v, 3)])
            for pi in fp_idx:
                detail.append([date, "FP", pr[pi][0], pr[pi][1], "", "", ""])
            for pi in ign_idx:
                detail.append([date, "IGN", pr[pi][0], pr[pi][1], "", "", ""])
            for gi in fn_idx:
                detail.append([date, "FN", "", "", gt[gi][0], gt[gi][1], ""])
        p, r, f = prf(TP, FP, FN)
        print(f"{'TOTAL':10} {'':>3} {'':>4} {TP:>3} {FP:>3} {FN:>3} {IGN:>3} {p:>6.3f} {r:>6.3f} {f:>6.3f}")

        path = os.path.join(out_dir, f"eval_detail_iou{thr}.csv")
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "type", "pred_start", "pred_end", "gt_start", "gt_end", "iou"])
            w.writerows(detail)
        print(f"상세 저장: {path}")

    # 시간 단위 지표 (IoU 임계값과 무관)
    # 예측에서 "ignore 이면서 GT가 아닌" 시간은 제외하고 계산한다.
    print("\n===== 시간 단위 (초) =====")
    print(f"{'date':10} {'GT(s)':>8} {'PRED(s)':>8} {'겹침(s)':>8} {'P':>6} {'R':>6} {'F1':>6}")
    sum_g = sum_p = sum_i = 0.0
    for date, gt, ig, pr in days:
        ig_only = subtract_intervals(ig, gt)
        pr_eval = subtract_intervals(pr, ig_only)
        g_len = total_len(merge_union(gt))
        p_len = total_len(merge_union(pr_eval))
        inter = intersect_len(pr_eval, gt)
        p_ = inter / p_len if p_len > 0 else 0.0
        r_ = inter / g_len if g_len > 0 else 0.0
        f_ = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
        print(f"{date:10} {g_len:>8.1f} {p_len:>8.1f} {inter:>8.1f} {p_:>6.3f} {r_:>6.3f} {f_:>6.3f}")
        sum_g += g_len; sum_p += p_len; sum_i += inter
    p_ = sum_i / sum_p if sum_p else 0.0
    r_ = sum_i / sum_g if sum_g else 0.0
    f_ = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    print(f"{'TOTAL':10} {sum_g:>8.1f} {sum_p:>8.1f} {sum_i:>8.1f} {p_:>6.3f} {r_:>6.3f} {f_:>6.3f}")


def subtract_intervals(a_list, b_list):
    """a 구간들에서 b 구간들을 뺀 나머지 구간 목록"""
    out = []
    b_list = merge_union(b_list)
    for s, e in merge_union(a_list):
        cur = s
        for bs, be in b_list:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return out


if __name__ == "__main__":
    main()