# ad/extract_ad_refs_baechulsu.py
import os
import subprocess
import pandas as pd

GT_DIR = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026/data_sample/AD/input/MBC"
MP3_DIR = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026/data_sample/MBC"
OUT_DIR = "/NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026/ad_refs_baechulsu"

DATES = ["20241124","20241125","20241126","20260101","20260102",
         "20260103","20260104","20260105","20260106","20260107"]

os.makedirs(OUT_DIR, exist_ok=True)

for date in DATES:
    gt_path = os.path.join(GT_DIR, f"{date}-truth_block.csv")
    mp3_path = os.path.join(MP3_DIR, date, "mp3", f"{date}.mp3")
    if not os.path.exists(gt_path) or not os.path.exists(mp3_path):
        print(f"[SKIP] {date}: gt={os.path.exists(gt_path)} mp3={os.path.exists(mp3_path)}")
        continue

    df = pd.read_csv(gt_path)
    df["ad_start"] = pd.to_numeric(df["ad_start"], errors="coerce")
    df["ad_end"]   = pd.to_numeric(df["ad_end"], errors="coerce")
    df = df.dropna(subset=["ad_start", "ad_end"])
    df = df[df["ad_end"] > df["ad_start"]].reset_index(drop=True)

    for i, row in df.iterrows():
        start = float(row["ad_start"])
        dur = float(row["ad_end"]) - start
        company = str(row.get("company", "unknown")).strip().replace("/", "_").replace(" ", "")
        out_name = f"{date}_ad{i+1}_{company}.mp3"
        out_path = os.path.join(OUT_DIR, out_name)

        cmd = ["ffmpeg", "-y", "-ss", str(start), "-t", str(dur),
               "-i", mp3_path, "-c", "copy", out_path]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[OK] {out_name} ({dur:.1f}s)")

print("done")