"""
Panako monitor 원본 출력(raw semicolon CSV)에서
'자기 자신과의 매칭'(self-match)을 제거합니다.

self-match 판정: Query path에서 "-{start}_{stop}" 접미사를 뗀 경로가
Match path와 정확히 같으면 = 같은 파일이 자기 자신과 매칭된 것.
"""
import sys
import re


def extract_base_path(query_path: str) -> str:
    # ".../20241125.mp3-700.0_725.0" -> ".../20241125.mp3"
    return re.sub(r"-[\d.]+_[\d.]+$", "", query_path.strip())


def main():
    if len(sys.argv) < 2:
        print("Usage: python ad/filter_self_match.py <monitor_raw.txt>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = input_file.rsplit(".", 1)[0] + "-filtered.txt"

    with open(input_file, encoding="utf-8") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Index"):
            header_idx = i
            break
    if header_idx is None:
        print("헤더(Index로 시작하는 줄)를 찾을 수 없습니다.")
        sys.exit(1)

    cols = [c.strip() for c in lines[header_idx].strip().split(";")]
    qp_idx = cols.index("Query path")
    mp_idx = cols.index("Match path")

    kept = lines[: header_idx + 1]
    total = 0
    dropped = 0

    for line in lines[header_idx + 1:]:
        if not line.strip():
            continue
        parts = line.strip().split(";")
        if len(parts) <= max(qp_idx, mp_idx):
            continue
        total += 1
        query_path = parts[qp_idx].strip()
        match_path = parts[mp_idx].strip()
        base_query = extract_base_path(query_path)

        if base_query == match_path:
            dropped += 1
            continue
        kept.append(line)

    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(kept)

    print(f"전체 {total}개 중 self-match {dropped}개 제거 -> {total - dropped}개 남음")
    print(f"저장: {output_file}")


if __name__ == "__main__":
    main()
