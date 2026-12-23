"""
방법 B(cluster-max.py) 결과의 클러스터 내부를
'어느 날짜 방송과 매칭됐는지 + 시간 오프셋'을 기준으로
개별 광고 후보 단위로 재분할합니다.
방법 A의 split_by_company.py와 짝을 이루는 스크립트입니다.

원리: 같은 광고가 계속 재생 중이면
  1) Match path(매칭된 다른 날짜 파일)가 동일하게 유지되고
  2) Query Start - Match Start (두 방송 간 시간 오프셋)도 거의 일정합니다.
이 둘 중 하나라도 바뀌면 다른 광고로 넘어간 것으로 판단합니다.
"""
import argparse
import os
import re
import pandas as pd


def extract_match_date(match_path: str) -> str:
    m = re.search(r"(\d{8})", str(match_path))
    return m.group(1) if m else os.path.basename(str(match_path))


def split_segments(df: pd.DataFrame, offset_tol: float, gap_tol: float):
    df = df.sort_values("Query Start (Broadcast)").reset_index(drop=True)
    segments = []
    cur = None

    for _, row in df.iterrows():
        match_date = extract_match_date(row["Match path"])
        offset = row["Query Start (Broadcast)"] - row["Match Start"]
        q_start = row["Query Start (Broadcast)"]
        q_stop = row["Query Stop (Broadcast)"]

        if cur is None:
            cur = {"match_date": match_date, "offset": offset, "start": q_start,
                   "stop": q_stop, "n": 1, "best_score": row["Match Score"],
                   "match_path": row["Match path"]}
            continue

        same_source = match_date == cur["match_date"]
        same_offset = abs(offset - cur["offset"]) <= offset_tol
        no_gap = (q_start - cur["stop"]) <= gap_tol

        if same_source and same_offset and no_gap:
            cur["stop"] = max(cur["stop"], q_stop)
            cur["n"] += 1
            cur["best_score"] = max(cur["best_score"], row["Match Score"])
            cur["offset"] = offset
        else:
            segments.append(cur)
            cur = {"match_date": match_date, "offset": offset, "start": q_start,
                   "stop": q_stop, "n": 1, "best_score": row["Match Score"],
                   "match_path": row["Match path"]}

    if cur is not None:
        segments.append(cur)
    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_file", help="{date}_monitor_raw-filtered-ad-result.csv")
    ap.add_argument("--offset_tol", type=float, default=3.0)
    ap.add_argument("--gap_tol", type=float, default=25.0)
    args = ap.parse_args()

    df = pd.read_csv(args.input_file)
    if df.empty:
        print("입력이 비어있습니다.")
        return

    rows = []
    for cluster_id, group in df.groupby("Cluster ID"):
        segs = split_segments(group, args.offset_tol, args.gap_tol)
        for i, s in enumerate(segs, 1):
            rows.append({
                "Cluster ID": cluster_id,
                "Sub-segment": i,
                "Match Date": s["match_date"],
                "Start (Broadcast)": round(s["start"], 2),
                "Stop (Broadcast)": round(s["stop"], 2),
                "Duration": round(s["stop"] - s["start"], 2),
                "N Supporting Matches": s["n"],
                "Best Score": s["best_score"],
                "Match path": s["match_path"],
            })

    out = pd.DataFrame(rows)
    output_file = os.path.splitext(args.input_file)[0] + "-by-source.csv"
    out.to_csv(output_file, index=False)

    print(f"클러스터 {df['Cluster ID'].nunique()}개 -> 개별 광고 후보 {len(out)}개로 분할")
    print(out.to_string(index=False))
    print(f"\n저장: {output_file}")


if __name__ == "__main__":
    main()
