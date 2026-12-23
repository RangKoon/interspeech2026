# build_gt_from_blocks.py
# 사용법: 각 날짜의 {날짜}-blocks-reviewed.csv 를 검토·수정한 뒤,
# 이 스크립트로 전체 날짜의 AD 블록만 모아 새 ground_truth CSV를 만든다.
# 이 스크립트는 block_type 컬럼을 그대로 신뢰만 할 뿐 판단하지 않는다 —
# 판단(라벨링 기준 적용)은 검토 절차 2~3단계에서 사람이 미리 끝내야 한다.

import csv, glob, os, argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./data_sample/MBC")
    p.add_argument("--out", default="ground_truth_manual.csv")
    p.add_argument("--blocks_suffix", default="-blocks-reviewed.csv")
    args = p.parse_args()

    rows_out = []
    for date_dir in sorted(glob.glob(os.path.join(args.data_root, "2026*"))):
        date = os.path.basename(date_dir)
        blocks_path = None
        for cand in glob.glob(os.path.join(date_dir, "**", f"*{args.blocks_suffix}"), recursive=True):
            blocks_path = cand
            break
        if not blocks_path:
            print(f"[경고] {date}: reviewed 파일 없음, 건너뜀")
            continue
        block_id = 0
        with open(blocks_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["block_type"].strip().upper() == "AD":
                    block_id += 1
                    start = float(row["start"])
                    end = float(row["end"])
                    rows_out.append([date, block_id, f"{start:.2f}", f"{end:.2f}", f"{end-start:.2f}"])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "block_id", "start", "end", "duration"])
        w.writerows(rows_out)
    print(f"{len(rows_out)}개 AD 블록 → {args.out}")

if __name__ == "__main__":
    main()