"""
with_speaker_ratio.csv 에서 '함께하는 날씨와 생활' 문구가 든 행(날씨 코너 오프닝/클로징)을 찾아
{날짜}-ignore_block.csv 로 저장한다. 행 start/end 에 앞뒤 pad 초를 더한다.

사용 예 (interspeech2026 폴더에서):
  python ad/extract_ignore_block.py --start 20260601 --end 20260610

입력 : {data_root}/{날짜}/transcript/{날짜}_with_speaker_ratio.csv
       (행 형식: speech,start,end,duration,text,speaker)
출력 : {out_dir}/{날짜}-ignore_block.csv   (헤더: date,block_start,block_end)

주의: FM4U 징글, "지금 시각은..." 같은 것은 전사에 없거나 문구가 일정하지 않아 이 스크립트로는 안 뽑힌다.
      그런 것은 들으면서 손으로 추가한다. (--force 없이 다시 돌리면 기존 파일은 건드리지 않는다)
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
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--phrase", default="함께하는 날씨와 생활")
    p.add_argument("--pad", type=float, default=1.0, help="앞뒤 여유(초)")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for date in date_range(args.start, args.end):
        src = os.path.join(args.data_root, date, "transcript", f"{date}_with_speaker_ratio.csv")
        dst = os.path.join(args.out_dir, f"{date}-ignore_block.csv")

        if not os.path.exists(src):
            print(f"[건너뜀] {date}: {src} 없음")
            continue
        if os.path.exists(dst) and not args.force:
            print(f"[건너뜀] {date}: {dst} 이미 있음 (덮어쓰려면 --force)")
            continue

        rows = []
        with open(src, encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 5:
                    continue
                try:
                    s, e = float(row[1]), float(row[2])
                except ValueError:
                    continue  # 헤더 등
                if args.phrase in row[4]:
                    rows.append((round(max(0.0, s - args.pad), 2), round(e + args.pad, 2)))
        rows.sort()

        with open(dst, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for s, e in rows:
                w.writerow([date, s, e])
        print(f"[저장] {date}: 무시 구간 {len(rows)}개 -> {dst}")


if __name__ == "__main__":
    main()