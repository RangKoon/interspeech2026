"""
blocks-reviewed.csv 에서 block_type == AD 인 행만 뽑아 {날짜}-truth_block.csv 로 저장한다.

사용 예 (interspeech2026 폴더에서):
  python extract_truth_block.py --start 20260601 --end 20260610

입력 : {data_root}/{날짜}/transcript/{날짜}-blocks-reviewed.csv  (컬럼: block_type, start, end, ...)
출력 : {out_dir}/{날짜}-truth_block.csv   (헤더: date,block_start,block_end)
"""
import argparse
import csv
import os
from datetime import datetime, timedelta

HEADER = ["date", "block_start", "block_end"]


def date_range(start, end):
    d = datetime.strptime(start, "%Y%m%d")
    e = datetime.strptime(end, "%Y%m%d")
    while d <= e:
        yield d.strftime("%Y%m%d")
        d += timedelta(days=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./data_sample/MBC")
    p.add_argument("--out_dir", default="./data_sample/AD/truth/MBC")
    p.add_argument("--start", required=True, help="예: 20260601")
    p.add_argument("--end", required=True, help="예: 20260610")
    p.add_argument("--force", action="store_true", help="이미 있는 출력 파일을 덮어쓴다")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for date in date_range(args.start, args.end):
        src = os.path.join(args.data_root, date, "transcript", f"{date}-blocks.csv")
        dst = os.path.join(args.out_dir, f"{date}-truth_block.csv")

        if not os.path.exists(src):
            print(f"[건너뜀] {date}: {src} 없음")
            continue
        if os.path.exists(dst) and not args.force:
            print(f"[건너뜀] {date}: {dst} 이미 있음 (덮어쓰려면 --force)")
            continue

        rows = []
        with open(src, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["block_type"].strip().upper() == "AD":
                    rows.append((round(float(row["start"]), 2), round(float(row["end"]), 2)))
        rows.sort()

        with open(dst, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for s, e in rows:
                w.writerow([date, s, e])
        print(f"[저장] {date}: AD {len(rows)}개 -> {dst}")


if __name__ == "__main__":
    main()