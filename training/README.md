# 화풍 LoRA 학습 데이터 구축

이 폴더는 `mmt_cozy` 화풍 LoRA의 학습 데이터셋을 구축하는 파이프라인입니다. 직접 설계한 장면 목록을 검수된 이미지–캡션 쌍으로 변환합니다.

```text
scenes_cozy50.txt ──▶ 프롬프트 ──▶ FLUX 이미지 ──▶ VLM 검수 ──▶ 실패 이미지 재생성 ──▶ 최종 데이터셋
    50개 장면          batch_generate    Diffusion/FLUX.py    Caption/verify_captions.py    finalize_dataset.py regen    finalize_dataset.py build
```

설계한 장면 50개 중 VLM 검수와 최종 수동 검토를 거쳐 43장의 이미지를 채택했습니다.

이미지, 캡션, LoRA 가중치는 **포함하지 않습니다.** LoRA 학습 자체(rank 32)도 이 폴더에 포함되지 않습니다.

## 핵심 아이디어: 트리거 단어에 화풍을 연결

화풍 LoRA는 트리거 단어(`mmt_cozy`)와 화풍이 연결되도록 학습하는 것을 목표로 합니다. 캡션에 `gouache`, `ink linework`, `cozy`, `rosy cheeks` 같은 화풍 표현이 들어가면 화풍이 트리거 외의 단어와도 연관될 수 있습니다. 이를 줄이기 위해 두 요소를 분리했습니다.

- **이미지:** 상세한 화풍 프리셋으로 생성합니다(`LLM_prompt_to_Diffusion/restyle_prompts.py`의 `cozy_lora`).
- **캡션:** `mmt_cozy, <장면 내용>` 형식만 사용하며 화풍, 표현 매체, 분위기 표현을 넣지 않습니다. 캡션 생성기와 검수기 모두 지정한 화풍 표현 목록을 차단합니다.

## 장면 설계

`scenes_cozy50.txt`에는 평가에 사용한 편지와 독립적으로 설계한 장면 50개를 담았습니다. 특정 내용이 아니라 화풍을 트리거와 연결하는 것이 목적입니다.

- **인물 유무:** 인물이 있는 장면 33개(상호작용 15개, 단독 인물 10개, 얼굴·상반신 클로즈업 5개, 손 클로즈업 3개)와 인물이 없는 장면 17개(배경·풍경 9개, 사물·음식 8개).
- **다양성:** 낮 30개와 저녁·밤 20개, 계절은 고르게 배분하고 실내외는 약 절반씩 구성했습니다. 클로즈업, 중간 거리, 넓은 구도를 섞었습니다.
- **제외 대상:** 가짜 글자가 생성되기 쉬운 신문, 간판, 책 표지, 휴대전화 화면과 평가용 편지와 겹치는 생일, 크리스마스, 연인 장면.
- **인물 구분:** 같은 성별의 두 인물이 등장하면 서로 다른 머리 모양과 의상을 명시해 비슷한 얼굴이 생성되는 현상을 줄였습니다.

프리셋의 얼굴 묘사는 인물이 있는 장면에만 추가합니다. 모든 장면에 추가했을 때 FLUX가 배경이나 사물 장면에도 인물을 생성하는 문제가 있었습니다.

## VLM 이미지 검수

`Caption/verify_captions.py`는 Qwen2.5-VL-7B로 각 이미지가 생성에 사용된 장면과 일치하는지 확인하고 세 가지 판정 중 하나를 반환합니다.

| 판정 | 의미 | 처리 |
|---|---|---|
| PASS | 이미지와 장면이 일치 | 이미지 및 캡션 유지 |
| REVISE | 사용 가능한 이미지지만 배경, 사물 또는 세부 사항이 다름 | 이미지를 유지하고 캡션을 최소한으로 수정 |
| REGENERATE | 인원 오류, 주요 피사체·행동 누락, 심각한 해부학적 오류 또는 가짜 글자 | 해당 이미지를 제외하고 새 시드로 재생성 |

7B 모델에 체크리스트 전체를 한꺼번에 주면 예시 JSON을 모방해 대부분 PASS로 판정하는 문제가 있었습니다. 따라서 검수 항목을 독립적인 질문으로 분리했습니다.

- **인원수:** 장면 텍스트만으로 예상 인원수를 읽고, 이미지만으로 실제 인원수를 확인한 다음 코드에서 두 값을 비교합니다.
- **문자 및 결함:** 프롬프트 없이 이미지에 대해서만 각각 별도의 예/아니요 질문을 합니다.
- **장면 의미:** 피사체, 행동, 배경, 사물 및 명시된 세부 사항을 프롬프트와 비교합니다. 미리 값이 입력되지 않은 빈 템플릿에 항목별 `ok` 또는 불일치 내용을 답하도록 합니다.

각 결과는 `<id>_verify.json`에 저장합니다. 검수 이후 이미지나 장면이 변경되면 해시 비교로 기존 판정을 무효화하므로, 재생성된 이미지만 다시 검수합니다.

## 실행 방법

```bash
bash build_dataset.sh              # 모든 단계 실행; 재실행 시 이어서 진행
bash build_dataset.sh verify       # 개별 단계: prompts | images | verify | regen | final
PY=/path/to/python NGPU=2 MAX_ATTEMPTS=4 bash build_dataset.sh
```

- `prompts`: `batch_generate.py`가 장면별 `<id>_prompt.json`과 초기 캡션 `<id>.txt`를 생성합니다.
- `images`: `Diffusion/FLUX.py`가 누락된 이미지만 1024 × 1024 해상도로 여러 GPU에 나눠 생성합니다.
- `verify`: 위 VLM 검수 단계를 실행합니다.
- `regen`: REGENERATE 이미지를 `rejected/`로 옮기고 새 시드로 생성 및 재검수합니다. 최대 `MAX_ATTEMPTS`회 반복합니다.
- `final`: PASS 및 REVISE 이미지와 검수된 캡션을 `dataset_mmt_cozy/`에 복사합니다. 이 폴더에는 `<id>.png` 및 `<id>.txt`만 포함됩니다.

수동으로 판정을 변경하려면 `<id>_verify.json`의 `verdict` 또는 `caption`을 수정하고 `final`을 다시 실행합니다.

## 구형 GPU에서 FLUX.2 실행

데이터셋은 TITAN Xp GPU(Pascal, 12 GB)에서 생성했습니다. 해당 환경에서는 fp16 메모리 효율 어텐션 커널이 math 경로보다 약 11배 느렸으나, math 경로는 전체 어텐션 행렬을 생성하므로 1024 × 1024 해상도에서 메모리가 부족했습니다. 이에 `Diffusion/FLUX.py`에서 math 경로를 유지하고 어텐션을 헤드 단위로 나누어 계산해 최대 메모리 사용량을 줄였습니다. 텍스트 인코더처럼 짧거나 형태가 다른 어텐션 호출은 그대로 처리합니다.

## 파일 구성

```text
training/
├── build_dataset.sh               # 위 단계 실행
├── scenes_cozy50.txt              # 설계한 장면 50개
├── batch_generate.py             # 장면 → FLUX 프롬프트 및 초기 캡션
├── finalize_dataset.py           # 상태 확인 / 재생성 / 데이터셋 구축
├── Caption/
│   ├── Qwen2.5-VL_caption.py      # 화풍 단어 필터를 포함한 캡션 생성 (검수기에서도 사용)
│   └── verify_captions.py         # PASS / REVISE / REGENERATE 검수
├── LLM_prompt_to_Diffusion/
│   └── restyle_prompts.py         # cozy_lora 등 화풍 프리셋
└── Diffusion/
    └── FLUX.py                   # 배치 이미지 생성 (GPU 분할 및 Pascal 환경 어텐션)
```

코드 주석은 한국어로 작성되어 있습니다.
