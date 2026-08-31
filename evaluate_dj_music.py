"""
DJ / Music 평가 스크립트 (frame-level, pseudo-GT)

pseudo-GT 구성:
  - DJ   : 각 날짜에서 총 발화시간 1위 + 방송 초반 600초 이내 등장 스피커의 모든 구간
  - Music: with_speaker_ratio.csv Type="Music" 구간
           + blocks.csv UNKNOWN 블록(speaker 없음, 무음) → 음악으로 간주
  - AD   : ground_truth_all.csv (키워드 기반)

예측값:
  - blocks.csv의 block_type (DJ / MUSIC / AD / GUEST / UNKNOWN)

평가: 1초 단위 frame-level P / R / F1 (각 클래스 이진 분류)

사용:
  python evaluate_dj_music.py \
    --data_root ./data_sample/MBC \
    --gt_ad ground_truth_all.csv \
    --start_day 20260601
"""

import csv, argparse
from pathlib import Path
from collections import defaultdict

FRAME_RES = 1  # 1초 단위


# ── 유틸 ─────────────────────────────────────────────────────────────

def mark_frames(label_arr, start, end, label):
    s = max(0, int(start))
    e = min(len(label_arr) - 1, int(end) + 1)
    for i in range(s, e):
        label_arr[i] = label


def prf(gt_arr, pred_arr, pos_label):
    tp = fp = fn = 0
    for g, p in zip(gt_arr, pred_arr):
        g_pos = (g == pos_label)
        p_pos = (p == pos_label)
        if g_pos and p_pos:  tp += 1
        elif p_pos and not g_pos: fp += 1
        elif g_pos and not p_pos: fn += 1
    P  = tp / (tp + fp) if (tp + fp) else 0.0
    R  = tp / (tp + fn) if (tp + fn) else 0.0
    F1 = 2 * P * R / (P + R) if (P + R) else 0.0
    return tp, fp, fn, P, R, F1


# ── 로더 ─────────────────────────────────────────────────────────────

def load_with_speaker_ratio(path):
    """with_speaker_ratio.csv → (type, start, end, duration, transcript, speakers) 목록"""
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "type": row.get("Type", "").strip(),
                    "start": float(row["Start Time"]),
                    "end": float(row["Stop Time"]),
                    "transcript": row.get("Transcript", "").strip(),
                    "speakers": row.get("Speakers", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def load_blocks(path):
    """blocks.csv → 예측 블록 목록"""
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "type": row["block_type"].strip(),
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "speakers": row.get("speakers", "").strip(),
                })
            except (ValueError, KeyError):
                continue
    return rows


def load_gt_ad(gt_path, date):
    segs = []
    with open(gt_path) as f:
        for row in csv.DictReader(f):
            if row["date"] == date:
                segs.append((float(row["start"]), float(row["end"])))
    return segs


# ── pseudo-GT 빌더 ────────────────────────────────────────────────────

def build_dj_gt(wsr_rows, broadcast_len):
    """발화량 1위 + 방송 초반 600초 이내 등장 스피커 → DJ pseudo-GT"""
    # 스피커별 누적 발화시간 + 최초 등장 시각
    spk_time  = defaultdict(float)
    spk_first = {}
    for row in wsr_rows:
        if row["type"] != "speech" or not row["speakers"]:
            continue
        spk = row["speakers"].split(":")[0].strip()
        if not spk:
            continue
        dur = row["end"] - row["start"]
        spk_time[spk]  += dur
        if spk not in spk_first or row["start"] < spk_first[spk]:
            spk_first[spk] = row["start"]

    # 방송 초반 600초 이내 등장한 스피커 중 발화량 1위 = DJ
    candidates = {s: t for s, t in spk_time.items()
                  if spk_first.get(s, 9999) <= 600}
    if not candidates:
        candidates = spk_time  # fallback
    dj_spk = max(candidates, key=lambda s: candidates[s])

    # DJ 스피커 구간 → DJ GT
    gt = ["O"] * broadcast_len
    for row in wsr_rows:
        if row["type"] != "speech":
            continue
        spk = row["speakers"].split(":")[0].strip()
        if spk == dj_spk:
            mark_frames(gt, row["start"], row["end"], "DJ")
    return gt, dj_spk


def build_music_gt(wsr_rows, blocks_rows, broadcast_len):
    """Type=Music 구간 + UNKNOWN(무음) 블록 → Music pseudo-GT"""
    gt = ["O"] * broadcast_len
    # with_speaker_ratio Music 구간
    for row in wsr_rows:
        if row["type"] == "Music":
            mark_frames(gt, row["start"], row["end"], "MUSIC")
    # blocks UNKNOWN(speaker 없음) → 무음 → 음악으로 처리
    for blk in blocks_rows:
        if blk["type"] == "UNKNOWN" and not blk["speakers"]:
            mark_frames(gt, blk["start"], blk["end"], "MUSIC")
    return gt


def build_ad_gt(ad_segs, broadcast_len):
    gt = ["O"] * broadcast_len
    for s, e in ad_segs:
        mark_frames(gt, s, e, "AD")
    return gt


def build_pred(blocks_rows, broadcast_len):
    pred = ["O"] * broadcast_len
    for blk in blocks_rows:
        t = blk["type"].upper()
        if t in ("DJ", "MUSIC", "AD", "GUEST"):
            mark_frames(pred, blk["start"], blk["end"], t)
        elif t == "UNKNOWN":
            mark_frames(pred, blk["start"], blk["end"], "MUSIC")
    return pred


# ── 메인 ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",
        default="./data_sample/MBC")
    parser.add_argument("--gt_ad", default="ground_truth_all.csv")
    parser.add_argument("--start_day", default="20260601")
    parser.add_argument("--broadcast_len", type=int, default=7300,
                        help="방송 길이(초) 상한, 기본 7300 (≈2시간)")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    dates = sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and d.name >= args.start_day
    )

    total = {"DJ": [0,0,0], "MUSIC": [0,0,0], "AD": [0,0,0]}

    print(f"{'날짜':12}  {'DJ_P':>6} {'DJ_R':>6} {'DJ_F1':>6}  "
          f"{'MUS_P':>6} {'MUS_R':>6} {'MUS_F1':>6}  "
          f"{'AD_P':>6}  {'AD_R':>6} {'AD_F1':>6}  DJ스피커")
    print("-" * 105)

    for date in dates:
        wsr_path    = data_root / date / "transcript" / f"{date}_with_speaker_ratio.csv"
        blocks_path = data_root / date / "transcript" / f"{date}-blocks.csv"
        if not wsr_path.exists() or not blocks_path.exists():
            continue

        wsr_rows    = load_with_speaker_ratio(wsr_path)
        blocks_rows = load_blocks(blocks_path)
        ad_segs     = load_gt_ad(args.gt_ad, date)
        L           = args.broadcast_len

        gt_dj,   dj_spk = build_dj_gt(wsr_rows, L)
        gt_music         = build_music_gt(wsr_rows, blocks_rows, L)
        gt_ad            = build_ad_gt(ad_segs, L)
        pred             = build_pred(blocks_rows, L)

        tp_dj, fp_dj, fn_dj, P_dj, R_dj, F_dj = prf(gt_dj,    pred, "DJ")
        tp_mu, fp_mu, fn_mu, P_mu, R_mu, F_mu  = prf(gt_music, pred, "MUSIC")
        tp_ad, fp_ad, fn_ad, P_ad, R_ad, F_ad  = prf(gt_ad,    pred, "AD")

        for key, (tp, fp, fn) in zip(
            ["DJ","MUSIC","AD"],
            [(tp_dj,fp_dj,fn_dj),(tp_mu,fp_mu,fn_mu),(tp_ad,fp_ad,fn_ad)]
        ):
            total[key][0] += tp
            total[key][1] += fp
            total[key][2] += fn

        print(f"{date}  "
              f"{P_dj*100:5.1f}% {R_dj*100:5.1f}% {F_dj*100:5.1f}%  "
              f"{P_mu*100:5.1f}% {R_mu*100:5.1f}% {F_mu*100:5.1f}%  "
              f"{P_ad*100:5.1f}%  {R_ad*100:5.1f}% {F_ad*100:5.1f}%  "
              f"{dj_spk}")

    print("-" * 105)
    print("\n[전체 집계]")
    for cls in ["DJ", "MUSIC", "AD"]:
        tp, fp, fn = total[cls]
        P  = tp/(tp+fp) if (tp+fp) else 0
        R  = tp/(tp+fn) if (tp+fn) else 0
        F1 = 2*P*R/(P+R) if (P+R) else 0
        print(f"  {cls:5s}: P={P*100:.1f}%  R={R*100:.1f}%  F1={F1*100:.1f}%  "
              f"(TP={tp} FP={fp} FN={fn})")

    print()
    print("* 평가 방식: frame-level (1초 단위), pseudo-GT")
    print("* DJ  pseudo-GT: 발화량 1위 + 방송 초반 600초 이내 등장 스피커")
    print("* Music pseudo-GT: Type=Music 구간 + UNKNOWN(무음) 블록")
    print("* AD  pseudo-GT: 키워드 기반 자동 추출 (ground_truth_all.csv)")


if __name__ == "__main__":
    main()
