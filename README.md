# Momento | 편지 기반 이미지 생성

Momento는 편지에 담긴 장면을 사용자가 선택한 화풍으로 그려 기념일에 공개하는 이미지 타임캡슐입니다. 이 저장소에는 X:AI 11인 팀 프로젝트에서 개발한 **AI 이미지 생성 서버와 Cozy 학습 데이터 구축 코드**가 들어 있습니다.

## 생성 예시

같은 편지와 시드로 화풍만 바꿔 생성했습니다.

| 파스텔 | 수채화 | Cozy | 빈티지 | 애니메이션 | 민화 |
| --- | --- | --- | --- | --- | --- |
| ![](docs/styles/pastel.jpg) | ![](docs/styles/watercolor.jpg) | ![](docs/styles/cozy.jpg) | ![](docs/styles/vintage.jpg) | ![](docs/styles/animation.jpg) | ![](docs/styles/minhwa.jpg) |

## 파이프라인

`편지 → 감정·맥락 분석 → 장면 프롬프트 → 화풍별 이미지 생성`

Qwen3-8B로 편지의 맥락을 분석하고 장면을 구성한 뒤, FLUX.2-klein-base-4B와 화풍별 LoRA로 이미지를 생성합니다. 최종 생성에서는 색이나 질감을 자연어로 다시 지시하는 대신, 장면 설명에 화풍별 트리거 단어를 추가하고 해당 LoRA를 적용합니다.

## 실험과 설계

- **장면과 화풍 분리:** 학습 캡션에는 트리거 단어와 장면 묘사만 남겼습니다. Cozy는 50개 장면을 설계하고, Qwen2.5-VL 검수와 수동 확인을 거쳐 학습 이미지 43장을 골랐습니다.
- **채도 조정:** 파스텔 LoRA의 CFG를 3.5 → 2.5 → 1.5로 낮추자 평균 채도가 0.42 → 0.36 → 0.31로 줄었습니다.
- **GPU 메모리 관리:** 단일 24GB GPU에서 두 모델을 동시에 띄우기 어려워, 요청마다 Qwen을 불러와 장면을 만든 뒤 메모리에서 내리고 이미지를 생성하도록 구성했습니다.

## 역할과 기여

AI 팀장으로서 생성 파이프라인을 설계하고, Cozy와 민화의 학습 데이터 구축 및 LoRA 학습을 맡았습니다. AI 서버를 서비스 백엔드와 연결했으며, 나머지 화풍의 LoRA는 AI 팀원들이 학습했습니다.

## 실행

Python 3.12와 CUDA GPU가 필요합니다. 모델과 화풍별 LoRA 가중치는 이 저장소에 포함되어 있지 않습니다. LoRA 배치 방법은 [가중치 안내](momento_service/loras/README.md), 데이터 구축 과정은 [학습 데이터 문서](training/README.md)를 참고하세요.

```bash
pip install -r momento_service/requirements.txt
cd momento_service
python run.py --letter "생일 축하해!" --event birthday --style cozy --out out.png
```

기반 모델은 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)와 [FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)의 각 라이선스를 따릅니다.
