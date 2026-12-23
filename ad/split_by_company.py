#!/usr/bin/env python3
"""
cluster-max.py가 만든 {date}-adrefs-compare-ad-result.csv를 읽어서,
같은 클러스터 안에서도 서로 다른 광고(Match path)가 섞여있는 걸
개별 광고 단위(회사 기준)로 재분할한다.

사용법:
  python ad/split_by_company.py 20241125-adrefs-compare-ad-result.csv
"""
import argparse
import os
import re
import pandas as pd

AD_NAME_RE = re.compile(r"^(\d{8})_ad(\d+)_(.+)\.mp3$", re.IGNORECASE)


def parse_ad_name(match_path: str):
    base = os.path.basename(str(match_path).strip())
    m = AD_NAME_RE.match(base)
    if m:
        ref_date, ad_id, company = m.groups()
        return ref_date, ad_id, company
    return None, None, os.path.splitext(base)[0]


def resolve_overlaps(df: pd.DataFrame) -> pd.DataFrame:
    """
    "같은 클립(Query Path)"이 여러 광고 후보와 동시에 매칭된 경우에만
    Match Score가 가장 높은 것을 남긴다.
    (서로 다른 클립끼리는 20초 창/3초 스텝 슬라이딩 특성상 인접한 서로 다른
     광고끼리도 자연스럽게 시간이 겹쳐 보일 수 있으므로 그건 경쟁으로 취급하지 않음 --
     오직 "동일 클립이 여러 광고와 매칭"되는 진짜 애매한 경우만 정리)
    """
    return (
        df.sort_values("Match Score", ascending=False)
          .drop_duplicates(subset=["Query Path"], keep="first")
          .sort_values("Query Start (Broadcast)")
          .reset_index(drop=True)
    )


def split_segments(df: pd.DataFrame, gap_tolerance: float = 9.0):
    """회사가 같고 시간이 이어지는(gap_tolerance 이내) 매칭들을 하나의 광고 등장으로 묶는다."""
    segments = []
    current = None

    for _, row in df.iterrows():
        company = row["company"]
        q_start = row["Query Start (Broadcast)"]
        q_stop  = row["Query Stop (Broadcast)"]

        if current is None:
            current = {
                "company": company, "ref_date": row["ref_date"], "ad_id": row["ad_id"],
                "start": q_start, "stop": q_stop,
                "best_score": row["Match Score"], "n_clips": 1,
                "match_path": row["Match path"],
            }
            continue

        same_company = (company == current["company"])
        contiguous   = (q_start <= current["stop"] + gap_tolerance)

        if same_company and contiguous:
            current["stop"] = max(current["stop"], q_stop)
            current["best_score"] = max(current["best_score"], row["Match Score"])
            current["n_clips"] += 1
        else:
            segments.append(current)
            current = {
                "company": company, "ref_date": row["ref_date"], "ad_id": row["ad_id"],
                "start": q_start, "stop": q_stop,
                "best_score": row["Match Score"], "n_clips": 1,
                "match_path": row["Match path"],
            }
    if current is not None:
        segments.append(current)
    return segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_file")
    ap.add_argument("--gap_tolerance", type=float, default=9.0,
                     help="같은 회사 매칭들을 하나의 광고로 이어붙일 때 허용하는 최대 간격(초)")
    args = ap.parse_args()

    df = pd.read_csv(args.input_file)
    df[["ref_date", "ad_id", "company"]] = df["Match path"].apply(
        lambda p: pd.Series(parse_ad_name(p))
    )

    out_rows = []
    for cid, g in df.groupby("Cluster ID"):
        g2 = resolve_overlaps(g)
        for seg in split_segments(g2, args.gap_tolerance):
            out_rows.append({
                "Cluster ID": cid,
                "company": seg["company"],
                "ref_date": seg["ref_date"],
                "ad_id": seg["ad_id"],
                "Start (Broadcast)": round(seg["start"], 2),
                "Stop (Broadcast)": round(seg["stop"], 2),
                "Duration": round(seg["stop"] - seg["start"], 2),
                "Best Score": seg["best_score"],
                "N Supporting Clips": seg["n_clips"],
                "Match path": seg["match_path"],
            })

    out_df = pd.DataFrame(out_rows).sort_values(["Cluster ID", "Start (Broadcast)"])
    out_base = os.path.splitext(args.input_file)[0]
    out_file = out_base + "-by-ad.csv"
    out_df.to_csv(out_file, index=False)

    print(f"입력 매칭 {len(df)}개 -> 겹침 해소 후 -> 개별 광고 세그먼트 {len(out_df)}개")
    print(f"저장: {out_file}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
