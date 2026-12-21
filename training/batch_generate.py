"""화풍 하나를 골라 장면 리스트 전체를 그 화풍으로 대량 생성한다.

LoRA 학습 데이터를 만드는 진입점이다. 카탈로그(catalog.html)에서 화풍을 고른 뒤
이 스크립트에 프리셋 이름만 넘기면 된다.

만들어지는 것:
    dataset_<preset>/
        0001.png          이미지
        0001.txt          캡션 (트리거 + 장면, 화풍 단어 없음)
        0001_prompt.json  생성에 쓴 전체 프롬프트 기록
        manifest.json     프리셋·설정·트리거 워드 기록

캡션에 화풍 단어를 넣지 않는 것이 핵심이다. 캡션이 화풍을 설명해 버리면
LoRA가 화풍을 트리거 워드에 흡수하지 못한다.

사용법:
    python batch_generate.py bg                    # scenes.txt 전체
    python batch_generate.py bg --limit 5          # 앞 5개만 (시험용)
    python batch_generate.py bg --prompts-only     # 이미지 없이 프롬프트만
    python batch_generate.py bg --trigger mmtstyle --scenes my_scenes.txt
"""

import argparse
import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "LLM_prompt_to_Diffusion"))

from restyle_prompts import STYLES, DEFAULT_NEGATIVE, DEFAULT_TAIL  # noqa: E402


def load_scenes(path):
    """장면 리스트를 읽는다. 한 줄 = 장면 하나, #으로 시작하면 주석."""
    with open(path, encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip() and not line.lstrip().startswith("#")
        ]


# 이 표현이 있는 장면에는 프리셋의 인물 묘사(figure)를 붙이지 않는다.
# 얼굴 묘사가 붙으면 FLUX가 배경·사물 장면에도 사람을 그려 넣는다.
NO_FIGURE_PATTERN = re.compile(r"\bno people\b|\bout of frame\b", re.IGNORECASE)


def build_prompts(preset_name, scenes, trigger, event):
    preset = STYLES[preset_name]
    rows = []
    for index, scene in enumerate(scenes, start=1):
        scene_clean = scene.rstrip(".")
        style = preset["style"]
        if preset.get("figure") and not NO_FIGURE_PATTERN.search(scene_clean):
            style = f"{style}, {preset['figure']}"
        flux_prompt = (
            f"A {preset['lead']} of {event}, {style}. "
            f"{scene_clean}. "
            f"{preset.get('tail', DEFAULT_TAIL)}"
        )
        rows.append(
            {
                "id": f"{index:04d}",
                "scene": scene_clean,
                "flux_prompt": flux_prompt,
                "negative_prompt": preset.get("negative", DEFAULT_NEGATIVE),
                # 캡션에는 화풍 단어를 넣지 않는다. 내용만 적는다.
                "caption": f"{trigger}, {scene_clean}",
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", help=f"화풍 프리셋 ({', '.join(STYLES)})")
    parser.add_argument("--scenes", default=os.path.join(BASE_DIR, "scenes.txt"))
    parser.add_argument("--trigger", default="mmtstyle", help="LoRA 트리거 워드")
    parser.add_argument("--event", default="a quiet everyday moment")
    parser.add_argument("--limit", type=int, help="앞에서 N개만 처리")
    parser.add_argument("--out", help="출력 폴더 (기본 dataset_<preset>)")
    parser.add_argument("--prompts-only", action="store_true", help="이미지 생성 건너뜀")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    args = parser.parse_args()

    if args.preset not in STYLES:
        parser.error(f"알 수 없는 프리셋: {args.preset}. 사용 가능: {', '.join(STYLES)}")

    scenes = load_scenes(args.scenes)
    if args.limit:
        scenes = scenes[: args.limit]

    out_dir = args.out or os.path.join(BASE_DIR, f"dataset_{args.preset}")
    os.makedirs(out_dir, exist_ok=True)

    rows = build_prompts(args.preset, scenes, args.trigger, args.event)

    preset = STYLES[args.preset]
    manifest = {
        "preset": args.preset,
        "trigger_word": args.trigger,
        "event": args.event,
        "lead": preset["lead"],
        "style": preset["style"],
        "tail": preset.get("tail", DEFAULT_TAIL),
        "negative_prompt": preset.get("negative", DEFAULT_NEGATIVE),
        "settings": {
            "model": "black-forest-labs/FLUX.2-klein-base-4B",
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "guidance_scale": args.guidance,
        },
        "count": len(rows),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    for row in rows:
        json_path = os.path.join(out_dir, f"{row['id']}_prompt.json")
        # finalize_dataset.py regen이 올려 둔 재생성 시드는 프롬프트를 다시 써도 유지한다.
        # 0으로 돌아가면 이미 버린 시드를 다시 뽑게 된다.
        if os.path.exists(json_path):
            with open(json_path, encoding="utf-8") as f:
                previous = json.load(f)
            if "seed_offset" in previous:
                row["seed_offset"] = previous["seed_offset"]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, f"{row['id']}.txt"), "w", encoding="utf-8") as f:
            f.write(row["caption"] + "\n")

    print("=" * 60)
    print(f"프리셋 : {args.preset}")
    print(f"트리거 : {args.trigger}")
    print(f"장면   : {len(rows)}개")
    print(f"출력   : {out_dir}")
    print("=" * 60)
    print()
    print("[예시 프롬프트]")
    print(rows[0]["flux_prompt"])
    print()
    print("[예시 캡션]")
    print(rows[0]["caption"])
    print()

    if args.prompts_only:
        print("--prompts-only: 이미지 생성 건너뜀")
        return

    generate_images(rows, out_dir, args)


def generate_images(rows, out_dir, args):
    """FLUX.py의 FluxGenerator를 그대로 재사용해 이미지를 만든다."""
    import hashlib
    import importlib.util
    import torch

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # FLUX.py는 임포트 시점에 모델을 로드하고 전체 루프를 실행하므로 그대로
    # import 할 수 없다. FluxGenerator 클래스 정의부만 떼어내 실행한다.
    flux_path = os.path.join(BASE_DIR, "Diffusion", "FLUX.py")
    with open(flux_path, encoding="utf-8") as f:
        source = f.read()
    marker = "# 2. 경로 및 환경 설정"
    class_source = source.split(marker)[0]

    namespace = {"__name__": "flux_generator"}
    exec(compile(class_source, flux_path, "exec"), namespace)
    FluxGenerator = namespace["FluxGenerator"]

    print("모델 로드 중...")
    generator = FluxGenerator(
        "black-forest-labs/FLUX.2-klein-base-4B", "cuda:0", cpu_offload=True
    )
    generator.load()
    print("로드 완료")
    print()

    try:
        for index, row in enumerate(rows, start=1):
            image_path = os.path.join(out_dir, f"{row['id']}.png")
            if os.path.exists(image_path):
                print(f"[{index}/{len(rows)}] {row['id']} 이미 있음, 건너뜀")
                continue

            print(f"[{index}/{len(rows)}] {row['id']}  {row['scene'][:60]}...")
            seed = int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16)

            try:
                image, seconds = generator.generate(
                    prompt=row["flux_prompt"],
                    seed=seed,
                    width=args.width,
                    height=args.height,
                    steps=args.steps,
                    guidance=args.guidance,
                    negative_prompt=row["negative_prompt"],
                )
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("   CUDA OOM, 건너뜀")
                continue

            image.save(image_path)
            print(f"   저장 ({seconds:.0f}초)")
    finally:
        generator.unload()

    print()
    print("완료:", out_dir)


if __name__ == "__main__":
    main()
