# B200 라디오 파이프라인 실행 가이드

> NHN Cloud GPU Hub B200 서버 (Apptainer 컨테이너) 기준  
> 작업 경로: `/NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026`

---

## 환경 변수 (최초 1회 설정)

```bash
echo 'export HF_TOKEN=YOUR_HF_TOKEN' >> ~/.bashrc
echo 'export RADIO_DATA_ROOT=$RADIO_DATA_ROOT' >> ~/.bashrc
echo 'export OPENAI_API_KEY=<your_key>' >> ~/.bashrc
source ~/.bashrc
```

---

## 최초 1회 적용한 패치 목록

이미 적용 완료. 새 서버에서 재설치할 때 참고용.

### 1. torch.load weights_only 패치

```python
# venv/lib/python3.12/site-packages/lightning_fabric/utilities/cloud_io.py
# weights_only: Optional[bool] = None  →  = False

# venv/lib/python3.12/site-packages/pytorch_lightning/core/saving.py
# weights_only: Optional[bool] = None  →  = False
```

### 2. VAD CPU 강제 (B200 CUDA 크래시 방지)

```python
# venv/lib/python3.12/site-packages/whisperx/asr.py
# device_vad = f'cuda:{device_index}'  →  device_vad = "cpu"
```

### 3. pyannote hf_hub_download token 인자 패치

```python
# venv/lib/python3.12/site-packages/pyannote/audio/core/pipeline.py
# use_auth_token=use_auth_token  →  token=use_auth_token
```

### 4. cuDNN 8 라이브러리 경로 (venv/bin/activate 하단에 추가)

```bash
export LD_LIBRARY_PATH=/NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
```

### 5. huggingface_hub use_auth_token monkey-patch (dj/whisperX.py 상단)

```python
import huggingface_hub as _hfh; _orig = _hfh.hf_hub_download
def _patched(*a, **kw): kw["token"] = kw.pop("use_auth_token", kw.get("token")); return _orig(*a, **kw)
_hfh.hf_hub_download = _patched
```

### 6. Panako alias (~/.bashrc)

```bash
alias panako="java --add-opens java.base/java.nio=ALL-UNNAMED --add-opens java.base/sun.nio.ch=ALL-UNNAMED -Djava.io.tmpdir=/NHNHOME/WORKSPACE/26moe002_H/mhjin/tmp -jar ~/panako/Panako-2.1-all.jar"
export PATH=~/jdk21/bin:$PATH
```

### 7. music/config.py

```python
import os
OUTPUT_DIR = os.environ.get("RADIO_DATA_ROOT", "$RADIO_DATA_ROOT") + "/"
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
```

---

## 데이터 준비 (날짜별)

방송 MP3를 아래 경로에 위치시킨다:

```
data_sample/KBS/{YYYYMMDD}/mp3/{YYYYMMDD}.mp3
```

---

## 파이프라인 실행 (날짜별)

`DATE=20260108` 로 설정 후 순서대로 실행.

```bash
cd /NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026
source venv/bin/activate
DATE=20260108
```

### Stage 1 — ASR + 화자 분리

약 30~60분 소요 (2시간 방송 기준).

```bash
PYTHONPATH=. python dj/whisperX.py $DATE
```

출력: `data_sample/KBS/$DATE/transcript/` 하위 CSV

### Stage 2 — 화자 역할 분류 + 블록 병합

```bash
PYTHONPATH=. python dj/speaker_ratio.py $DATE
PYTHONPATH=. python dj/dj_stat.py $DATE
PYTHONPATH=. python dj/merge_block.py $DATE
```

출력: `data_sample/KBS/$DATE/transcript/` 하위 merged CSV

### Stage 3-1 — 음원 분리 (Demucs)

Stage 3 음악 검출 전에 반드시 실행. GPU 사용, 약 10~20분 소요.

```bash
python -m demucs --two-stems=vocals \
  data_sample/KBS/$DATE/mp3/$DATE.mp3 \
  -o data_sample/KBS/$DATE/
```

출력: `data_sample/KBS/$DATE/htdemucs/$DATE/vocals.wav`, `no_vocals.wav`

Demucs 완료 후 detect_selection_music.py가 읽는 형식으로 변환 필요:

```bash
ffmpeg -i data_sample/KBS/$DATE/htdemucs/$DATE/no_vocals.wav \
       data_sample/KBS/$DATE/${DATE}_musics.mp3

ffmpeg -i data_sample/KBS/$DATE/htdemucs/$DATE/vocals.wav \
       data_sample/KBS/$DATE/${DATE}_vocals.mp3
```

### Stage 3-2 — 음악 구간 검출

```bash
PYTHONPATH=. python music/detect_selection_music.py $DATE
```

### Stage 3-3 — 플레이리스트 추출 (OpenAI API 사용)

```bash
PYTHONPATH=. python music/extract_playlist.py $DATE
```

### Stage 4-1 — 광고 클립 분할

```bash
PYTHONPATH=. python ad/mp3-segmentation.py --broadcaster kbs --date $DATE
```

출력: `data_sample/KBS/$DATE/clips/` 하위 약 2400개 MP3 클립

### Stage 4-2 — Panako 쿼리

Panako DB는 `ad_refs/` 폴더 기준으로 최초 1회만 구축하면 됨 (아래 참고).

```bash
panako query data_sample/KBS/$DATE/clips/*.mp3 > ad_panako_$DATE.csv 2>/dev/null
```

### Stage 4-3 — 광고 클러스터링

```bash
PYTHONPATH=. python ad/cluster-max.py $DATE
```

출력: `data_sample/KBS/$DATE/transcript/` 하위 광고 구간 CSV

---

## Panako DB 구축 (최초 1회)

광고 레퍼런스 MP3 파일들을 DB에 등록.

```bash
cd /NHNHOME/WORKSPACE/26moe002_H/mhjin/interspeech2026/ad_refs
for f in *.mp3; do panako store "$f"; done
```

DB 확인:

```bash
panako stats
```

307개 파일, ~274000개 핑거프린트가 등록돼야 정상.

---

## 주의사항

- **20260101은 신정 공휴일**로 특별 편성. 레퍼런스 광고(20260102~20260115)와 매칭이 안 될 수 있음. 평일 에피소드(20260108, 20260115)로 테스트 권장.
- Panako 쿼리 결과가 전부 `null`이면 DB가 비어있는 것. `panako stats`로 확인 후 store 재실행.
- Stage 1은 GPU 메모리를 많이 씀. `batch_size`는 `dj/whisperX.py`에서 조정 가능 (현재 64).
- `PYTHONPATH=.`을 빠뜨리면 `config` 모듈을 못 찾아서 에러 남.