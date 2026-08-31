#!/bin/bash
# =====================================================
# 1) cluster-max.py 버그 수정 (trailing space + $ 앵커)
# 2) 모든 monitor.csv 재클러스터링
# B200 interspeech2026/ 에서 실행
# =====================================================

cd "$(dirname "$0")" || { echo "경로 없음"; exit 1; }

echo "=== 1. cluster-max.py 패치 ==="
python3 << 'PYEOF'
with open("ad/cluster-max.py") as f:
    code = f.read()

# 버그 있는 버전: r"-([\d.]+)_[\d.]+$"  ($ 로 인해 trailing space 있으면 매칭 실패)
# 수정 버전:      r"-([\d.]+)_[\d.]+"    ($ 제거) + str(query_path).strip()

patched = False

# Case 1: B200 버전 (monitor 형식 있으나 $ 버그)
if 'r"-([\d.]+)_[\\d.]+$"' in code or "r\"-([\d.]+)_[\d.]+$\"" in code:
    code = code.replace(
        'r"-([\d.]+)_[\\d.]+$"',
        'r"-([\d.]+)_[\\d.]+"'
    ).replace(
        'str(query_path))',
        'str(query_path).strip())'
    )
    patched = True
    print("패치 완료 ($ 제거 + .strip() 추가)")

# Case 2: 이미 패치됨
elif 'str(query_path).strip()' in code and '-([\d.]+)_' in code:
    patched = True
    print("이미 패치됨 — 재실행 진행")

if not patched:
    print("WARNING: 예상 패턴 없음. 현재 함수:")
    import re
    m = re.search(r'def extract_query_start.*?return 0\.0', code, re.DOTALL)
    print(m.group(0) if m else "함수 못 찾음")
    exit(1)

with open("ad/cluster-max.py", "w") as f:
    f.write(code)
PYEOF

echo ""
echo "=== 패치 후 extract_query_start 확인 ==="
grep -A 12 "def extract_query_start" ad/cluster-max.py

echo ""
echo "=== 2. 전체 monitor.csv 재클러스터링 ==="
for f in results_mbc/*_monitor.csv; do
    nlines=$(wc -l < "$f")
    if [ "$nlines" -le 1 ]; then
        echo "SKIP (매치없음): $f"
        continue
    fi
    PYTHONPATH=. python ad/cluster-max.py "$f" 2>/dev/null \
        && echo "OK: $f" \
        || echo "ERR: $f"
done

echo ""
echo "=== 완료. 결과 파일 목록 ==="
ls -la results_mbc/*ad-result.csv 2>/dev/null
echo "총 $(ls results_mbc/*ad-result.csv 2>/dev/null | wc -l)개 날짜"

echo ""
echo "=== cluster-info (광고 구간 요약) ==="
for f in results_mbc/*cluster-info.csv; do
    date=$(basename "$f" | cut -c1-8)
    nclusters=$(tail -n +2 "$f" | wc -l)
    echo "$date: ${nclusters}개 광고 블록"
done
