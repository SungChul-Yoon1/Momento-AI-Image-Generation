#!/bin/bash
# mmt_cozy LoRA 학습 데이터셋: scenes_cozy50.txt 장면 50개 -> cozy_lora 화풍 이미지 50장
# -> Qwen2.5-VL 검수 -> 불합격 재생성 -> 최종 학습 폴더. LoRA 학습 자체는 하지 않는다.
#
# 단계:
#   prompts  batch_generate.py --prompts-only
#            장면마다 FLUX 프롬프트(0001_prompt.json)와 초기 캡션(0001.txt = "mmt_cozy, {scene}")
#   images   FLUX.py로 아직 없는 이미지만 1024x1024 생성. GPU 수만큼 나눠 돌린다
#   verify   Caption/verify_captions.py -> 0001_verify.json (PASS / REVISE / REGENERATE)
#   regen    REGENERATE를 새 시드로 다시 뽑고 다시 검수. 이미지당 MAX_ATTEMPTS회까지
#   final    finalize_dataset.py build -> dataset_mmt_cozy/ (PASS·REVISE 이미지 + 검수된 캡션)
#
# 폴더:
#   dataset_cozy_lora/   작업 폴더 (프롬프트, 검수 기록, rejected/, logs/)
#   dataset_mmt_cozy/    학습에 쓸 폴더 (0001.png + 0001.txt 만)
#
# 사용법 (프로젝트 폴더 어디에 올렸든 상관없다):
#   bash build_dataset.sh         # 전체. 중간에 끊겨도 다시 돌리면 이어서 한다
#   bash build_dataset.sh verify  # 해당 단계만
#   PY=/path/to/python NGPU=1 MAX_ATTEMPTS=3 bash build_dataset.sh

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
STAGE=${1:-all}

PY=${PY:-python}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[ "$NGPU" -ge 1 ] || NGPU=1
MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}

WORK="$ROOT/dataset_cozy_lora"
FINAL="$ROOT/dataset_mmt_cozy"

missing_images() {
    for prompt in "$WORK"/*_prompt.json; do
        [ -e "$prompt" ] || continue
        [ -f "${prompt%_prompt.json}.png" ] || echo "$prompt"
    done
}

run_images() {
    if [ -z "$(missing_images)" ]; then
        echo "생성할 이미지 없음"
        return
    fi
    mkdir -p "$WORK/logs"
    cd "$ROOT/Diffusion"
    echo "FLUX 생성: $(missing_images | wc -l)장, GPU ${NGPU}개 (진행: tail -f $WORK/logs/flux_gpu*.log)"
    for gpu in $(seq 0 $((NGPU - 1))); do
        CUDA_VISIBLE_DEVICES=$gpu \
        FLUX_SHARD="$gpu/$NGPU" \
        FLUX_WIDTH=1024 FLUX_HEIGHT=1024 \
        FLUX_INPUT_DIR="$WORK" \
        FLUX_OUTPUT_DIR="$WORK" \
            "$PY" FLUX.py >> "$WORK/logs/flux_gpu$gpu.log" 2>&1 &
    done
    wait
    if [ -n "$(missing_images)" ]; then
        echo "경고: 아직 없는 이미지 $(missing_images | wc -l)장. $WORK/logs/flux_gpu*.log 확인"
    fi
}

run_verify() {
    cd "$ROOT/Caption"
    "$PY" verify_captions.py "$WORK"
}

echo "ROOT=$ROOT  PY=$PY  NGPU=$NGPU  STAGE=$STAGE"

if [ "$STAGE" = all ] || [ "$STAGE" = prompts ]; then
    cd "$ROOT"
    "$PY" batch_generate.py cozy_lora \
        --scenes scenes_cozy50.txt \
        --trigger mmt_cozy \
        --out "$WORK" \
        --width 1024 --height 1024 \
        --prompts-only
fi

if [ "$STAGE" = all ] || [ "$STAGE" = images ]; then
    run_images
fi

if [ "$STAGE" = all ] || [ "$STAGE" = verify ]; then
    run_verify
fi

if [ "$STAGE" = all ] || [ "$STAGE" = regen ]; then
    for round in $(seq 2 "$MAX_ATTEMPTS"); do
        "$PY" "$ROOT/finalize_dataset.py" regen "$WORK" --max-attempts "$MAX_ATTEMPTS"
        [ -n "$(missing_images)" ] || break
        echo "=== 재생성 라운드 $round/$MAX_ATTEMPTS ==="
        run_images
        run_verify
    done
fi

if [ "$STAGE" = all ] || [ "$STAGE" = final ]; then
    "$PY" "$ROOT/finalize_dataset.py" build "$WORK" --out "$FINAL"
    "$PY" "$ROOT/finalize_dataset.py" status "$WORK"
fi
