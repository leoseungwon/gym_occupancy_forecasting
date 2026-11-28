# 헬스장 혼잡도 예측

UC 버클리 RSF 웨이트룸의 10분 단위 센서 기록에서 한 시간 뒤 인원을 예측한다. 2024년 상·하반기와 2025년 상반기의 시간순 검증으로 CatBoost L1을 선택하였다. 최종 테스트 39,468건에서 MAE는 10.04명, RMSE는 14.30명이었다.

## 파일 구성

| 경로 | 내용 |
|---|---|
| `gym_occupancy_forecasting.ipynb` | 전처리, 검증, 최종 평가 및 결과 해석. 실행 결과 포함 |
| `data/` | RSF 센서 스냅샷과 이전 주제의 PR 곡선 재현용 점수표 |
| `api.py`, `features.py`, `train.py` | 서버, 입력 변수 처리, 학습·모델 내보내기 |
| `auditor_*.py`, `audit_presets.py`, `guardrails.py` | 감사 도구, 고정 실험, 입력 검사 |
| `dist/` | FastAPI가 제공하는 웹 화면 |
| `artifacts/`, `figures/` | 저장 모델과 검증 결과, 보고서에 사용한 그림 |
| `scripts/`, `tests/` | 재현 스크립트, API·감사 테스트 |
| `docs/AI_USAGE.md` | AI 활용 내역 |

## 설치와 웹 시연

Python 3.12에서 실행하였다. 저장소 루트에서 다음 명령을 실행한다.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

브라우저에서 <http://127.0.0.1:8000>을 연다. 버클리 현지 2026년 6월 30일 16:20 사례에서 17:20 예측을 확인한 뒤 실측을 공개할 수 있다. 서버는 동봉한 데이터와 모델을 사용하여 추론한다.

## 노트북 재현

노트북은 저장소 루트에서 Python 커널로 열면 저장된 표와 그림을 볼 수 있다. 아래 명령은 시간순 검증, 모델 학습, 평가를 다시 실행하고 현재 디렉터리의 모델·그림·결과를 갱신한다. 제출 당시 파일과 비교하려면 별도 복사본에서 실행한다. 학습 시간은 실행 환경에 따라 달라질 수 있다.

```sh
python scripts/run_notebook.py
python -m pytest -q
```

## 확장 B 모델 감사

웹 시연의 감사 화면은 키 없이 저장된 프리셋을 보여 준다. 프리셋을 로컬 모델에서 다시 계산하려면 `python audit_presets.py`를 실행한다.

웹앱에서 자유 질문을 쓰려면 `.env.example`을 `.env`로 복사하고 `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LLM_MODEL`에 사용할 제공자의 값과 모델을 설정한 뒤 서버를 재시작한다. 실험에서는 Google의 호환 주소 `https://generativelanguage.googleapis.com/v1beta/openai`와 `gemini-2.5-flash`를 사용하였다. `python scripts/capture_live_audit.py --provider gemini --case domain`은 `GEMINI_API_KEY`와 `GEMINI_MODEL`을 읽어 급변 입력 재계획 실험을 실행한다. 제출 기록은 `artifacts/audit_live_domain.json`에 있다.

## 데이터 출처

- [UC 버클리 RSF 웨이트룸 센서 기록](https://aozerov.com/berkeley/weightroom/)의 316,944행 스냅샷을 사용하였다.
- [Kaggle Gym Customers Features and Churn](https://www.kaggle.com/datasets/adrianvinueza/gym-customers-features-and-churn)의 4,000명으로 계산한 익명 순위표를 포함하였다. 순위표는 연구 주제 변경을 설명한 PR 곡선에 사용한다.
