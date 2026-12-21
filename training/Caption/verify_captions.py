"""FLUX로 만든 LoRA 학습 이미지가 원래 장면 프롬프트와 맞는지 Qwen2.5-VL-7B로 검수한다.

캡션을 처음부터 새로 쓰지 않는다. batch_generate.py가 만든 "mmt_cozy, {scene}"이
실제 이미지를 제대로 설명하는지 보고 셋 중 하나로 판정한다.

    PASS        그대로 학습에 쓴다
    REVISE      이미지는 쓰고, 장면 문장만 이미지에 맞게 최소한으로 고친다
    REGENERATE  인원 수·핵심 대상/행동 오류, 심한 인체·사물 깨짐, 가짜 글자.
                캡션으로 덮지 않고 finalize_dataset.py regen으로 다른 시드를 뽑는다

7B 모델에게 체크리스트를 한꺼번에 주고 true/false로 채우게 하면 예시 JSON을 그대로
베껴 전부 PASS가 나온다. 그래서
    - 인원 수: 프롬프트가 요구하는 수(텍스트만 보고)와 이미지에 보이는 수(프롬프트 없이)를
      따로 숫자로 받아 코드가 비교한다
    - 글자·인체/사물 깨짐: 프롬프트 없이 이미지만 보고 yes/no로 따로 묻는다
    - 대상·행동·장소·사물·명시된 디테일만 프롬프트와 대조하게 하고, 항목마다
      "ok" 또는 틀린 내용을 글로 쓰게 한다 (빈칸 양식, 미리 채운 값 없음)

결과는 이미지 옆 0001_verify.json에 남긴다. 이미지와 장면 문장이 그대로면
다음 실행 때 건너뛴다 (재생성된 이미지만 다시 검수된다).

사용법:
    python verify_captions.py ../dataset_cozy_lora
    VERIFY_OVERWRITE=1 python verify_captions.py ../dataset_cozy_lora   # 전부 다시
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

# 모델 로드·생성 함수와 화풍 금지어는 캡션 스크립트 것을 그대로 쓴다.
# 파일 이름에 점이 있어 import 문으로는 읽을 수 없다.
_spec = importlib.util.spec_from_file_location("qwen_caption", BASE_DIR / "Qwen2.5-VL_caption.py")
qwen_caption = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qwen_caption)

OVERWRITE = os.environ.get("VERIFY_OVERWRITE") == "1"

VERDICTS = ["PASS", "REVISE", "REGENERATE"]  # 뒤로 갈수록 무겁다

# 프롬프트와 대조하는 항목. 앞의 둘은 틀리면 캡션으로 덮을 수 없다.
SEMANTIC_CHECKS = ["subjects", "action", "setting", "objects", "specified_details"]
REGENERATE_CHECKS = ["subjects", "action"]

DESCRIBE = """Describe this image factually for a quality check.
1. People: who is visible? For each person give the apparent age group and gender and what they are doing.
2. Place and background.
3. Main objects.
4. Time of day, weather and season, only if clearly visible.
5. Shot size: close-up, medium, full body or wide.
Answer as a short numbered list."""

COUNT_VISIBLE = """How many different people appear in this image?
Count a person even if only their hands or part of their body is visible. Ignore tiny figures far in the background.
Answer with a single number."""

COUNT_EXPECTED = """Scene description:
"{scene}"

How many different people does this scene description show?
Count a person even if only their hands are shown. "no people" means 0.
Answer with a single number."""

TEXT_QUESTION = """Is there any writing in this image: letters, numbers, words, characters on signs or objects, or scribbles that look like text?
Answer "no", or "yes: <where it is>"."""

DEFECT_QUESTION = """Look closely at every face, hand and body, and at the objects in this image.
Is there a clear, serious defect that a viewer would notice immediately: extra or missing fingers, melted or fused hands, a distorted or duplicated face, extra or missing limbs, bodies merged together, objects fused into each other or floating unnaturally?
Simplified hands and faces that are normal for an illustration are fine.
Answer "no", or "yes: <the defect>"."""

JUDGE = """You are checking one image of a training dataset against the scene prompt it was generated from.
The number of people, anatomy and text have already been checked separately; do not judge them here.

Scene prompt:
"{scene}"

Your own description of the image:
{description}

For each item write "ok" when the image matches the prompt, otherwise write briefly what is different.
- subjects: the main people or subjects are what the prompt says (age group, gender, animals, main things).
- action: the key action of the prompt is visibly happening.
- setting: the main place or background matches.
- objects: no important object of the prompt is missing, and no prominent object that changes the meaning was added.
- specified_details: clothing, hair, time of day, weather, season and shot size match. Check them ONLY when the prompt mentions them; otherwise write "ok".
Ordinary background details that the prompt does not mention (tables, chairs, windows, trees, lamps, plants and so on) are fine.

Verdict:
- PASS: every item is ok.
- REVISE: the image is usable, but the prompt is wrong about setting, objects or specified details. Rewrite the prompt with the smallest change that makes it match the image, keeping the rest of its wording and order.
- REGENERATE: a main subject or the key action is missing or wrong.

revised_scene describes scene content only. Never add art style, medium, rendering or mood words (painterly, illustration, gouache, watercolor, ink, linework, brushwork, texture, palette, anime, cozy, nostalgic, rosy cheeks, closed eyes).

Answer with JSON only. Use exactly these keys and replace every <...> with your own answer:
{{"subjects": "<ok or what is different>", "action": "<ok or what is different>", "setting": "<ok or what is different>", "objects": "<ok or what is different>", "specified_details": "<ok or what is different>", "verdict": "<PASS or REVISE or REGENERATE>", "revised_scene": "<corrected prompt, only for REVISE>"}}"""

JSON_RETRY = (
    "Answer again with the JSON object only. Use exactly the requested keys and replace "
    "every <...> with your own answer."
)

REVISE_RETRY = """Your verdict was REVISE, but {problem}.
Write the corrected scene prompt: keep the original wording and order, change only what does not match the image ({issues}), and never use art style, medium or mood words.
Output only the corrected scene prompt on one line."""

OK_PATTERN = re.compile(
    r"(ok|okay|yes|true|correct|fine|matches|match|n/?a|not mentioned|none)\b", re.IGNORECASE
)
NUMBER_WORDS = {
    word: n
    for n, word in enumerate("zero one two three four five six seven eight nine ten".split())
}
NUMBER_WORDS.update(none=0, no=0)


def file_hash(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def parse_count(answer):
    match = re.search(r"\d+", answer)
    if match:
        return int(match.group())
    for word in re.findall(r"[a-z]+", answer.lower()):
        if word in NUMBER_WORDS:
            return NUMBER_WORDS[word]
    return None


def said_yes(answer):
    return answer.strip().lower().startswith("yes")


def is_placeholder(value):
    return isinstance(value, str) and value.strip().startswith("<")


def judge_ok(value):
    if isinstance(value, bool):
        return value
    return bool(OK_PATTERN.match(str(value).strip()))


def valid_judge(result):
    """키가 다 있고 양식의 <...>를 그대로 둔 값이 없어야 판정으로 쓴다."""
    return (
        isinstance(result, dict)
        and all(k in result and not is_placeholder(result[k]) for k in SEMANTIC_CHECKS)
        and not is_placeholder(result.get("verdict", ""))
    )


def clean_scene(text, trigger):
    if is_placeholder(text):
        return ""
    text = " ".join(str(text).split()).strip().strip('"').strip()
    text = re.sub(rf"^{re.escape(trigger)}\s*,?\s*", "", text, flags=re.IGNORECASE)
    return text.rstrip(".").strip()


def new_style_words(text, scene):
    """원래 장면에 없던 화풍 단어만 잡는다 (brushing hair, sketchbook처럼 장면에 원래 있는 건 통과)."""
    def found(s):
        return {m.lower() for m in qwen_caption.STYLE_PATTERN.findall(s)}
    return sorted(found(text) - found(scene))


def revision_problem(revised, scene):
    if not revised:
        return "revised_scene is empty"
    if revised.lower() == scene.lower():
        return "revised_scene is identical to the original prompt"
    words = new_style_words(revised, scene)
    if words:
        return f"revised_scene uses style words ({', '.join(words)})"
    return None


def user_turn(text, with_image=False):
    content = [{"type": "image"}] if with_image else []
    return {"role": "user", "content": content + [{"type": "text", "text": text}]}


def assistant_turn(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def ask(model, processor, image, messages, max_new_tokens):
    return qwen_caption.generate(model, processor, image, messages, max_new_tokens=max_new_tokens)


def ask_image(model, processor, image, question, max_new_tokens):
    return ask(model, processor, image, [user_turn(question, with_image=True)], max_new_tokens)


@torch.inference_mode()
def ask_text(model, processor, question, max_new_tokens):
    """이미지 없이 묻는다. 프롬프트가 요구하는 인원 수를 이미지에 끌려가지 않고 세게 한다."""
    text = processor.apply_chat_template([user_turn(question)], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(
        output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0].strip()


def verify_image(model, processor, image_path, scene, trigger):
    image = Image.open(image_path).convert("RGB")

    # 1) 프롬프트를 보여주기 전에 이미지만 보고 답하게 한다.
    description = ask_image(model, processor, image, DESCRIBE, 300)
    visible_answer = ask_image(model, processor, image, COUNT_VISIBLE, 10)
    text_answer = ask_image(model, processor, image, TEXT_QUESTION, 40)
    defect_answer = ask_image(model, processor, image, DEFECT_QUESTION, 60)
    expected_answer = ask_text(model, processor, COUNT_EXPECTED.format(scene=scene), 10)

    visible = parse_count(visible_answer)
    expected = parse_count(expected_answer)

    issues, hard_failed = [], []
    if visible is not None and expected is not None and visible != expected:
        hard_failed.append("people_count")
        issues.append(f"people_count: prompt {expected}, image {visible}")
    if said_yes(text_answer):
        hard_failed.append("text")
        issues.append(f"text: {text_answer}")
    if said_yes(defect_answer):
        hard_failed.append("defect")
        issues.append(f"defect: {defect_answer}")

    # 2) 대상·행동·장소·사물·명시된 디테일만 프롬프트와 대조한다.
    messages = [user_turn(JUDGE.format(scene=scene, description=description), with_image=True)]
    raw = ask(model, processor, image, messages, 400)
    result = parse_json(raw)
    if not valid_judge(result):
        messages += [assistant_turn(raw), user_turn(JSON_RETRY)]
        raw = ask(model, processor, image, messages, 400)
        result = parse_json(raw)

    answers = {
        "description": description,
        "visible_people": visible_answer,
        "expected_people": expected_answer,
        "text": text_answer,
        "defect": defect_answer,
        "judge": raw,
    }
    people = {"expected": expected, "visible": visible}
    if not valid_judge(result):
        return {"verdict": "ERROR", "people": people, "issues": issues, "answers": answers,
                "note": "대조 판정 JSON을 읽지 못함. 다시 실행하면 재검수한다"}

    checks = {k: result[k] for k in SEMANTIC_CHECKS}
    failed = [k for k in SEMANTIC_CHECKS if not judge_ok(checks[k])]
    issues += [f"{k}: {checks[k]}" for k in failed]

    # 모델 판정과 항목 결과가 어긋나면 더 무거운 쪽을 따른다.
    model_verdict = str(result.get("verdict", "")).strip().upper()
    if hard_failed or any(k in REGENERATE_CHECKS for k in failed):
        rule_verdict = "REGENERATE"
    elif failed:
        rule_verdict = "REVISE"
    else:
        rule_verdict = "PASS"
    verdict = max(
        rule_verdict,
        model_verdict if model_verdict in VERDICTS else "PASS",
        key=VERDICTS.index,
    )

    revised = None
    note = None
    if verdict == "REVISE":
        revised = clean_scene(result.get("revised_scene") or "", trigger)
        problem = revision_problem(revised, scene)
        if problem:
            messages += [
                assistant_turn(raw),
                user_turn(REVISE_RETRY.format(
                    problem=problem,
                    issues="; ".join(issues) or "the mismatches you found",
                )),
            ]
            retry = ask(model, processor, image, messages, 200)
            retry_json = parse_json(retry)
            if retry_json and retry_json.get("revised_scene"):
                retry = retry_json["revised_scene"]
            revised = clean_scene(retry, trigger)
            problem = revision_problem(revised, scene)
        if problem:
            # 캡션을 제대로 고치지 못했으면 틀린 캡션을 남기지 않고 다시 뽑는다.
            verdict = "REGENERATE"
            note = f"캡션 수정 실패 ({problem}), 재생성으로 돌림"
            revised = None

    if verdict == "PASS":
        caption = f"{trigger}, {scene}"
    elif verdict == "REVISE":
        caption = f"{trigger}, {revised}"
    else:
        caption = None

    return {
        "verdict": verdict,
        "model_verdict": model_verdict,
        "people": people,
        "checks": checks,
        "failed_checks": hard_failed + failed,
        "issues": issues,
        "revised_scene": revised,
        "caption": caption,
        "note": note,
        "answers": answers,
    }


def load_trigger(work_dir):
    manifest = work_dir / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))["trigger_word"]
    return qwen_caption.TRIGGER


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    work_dir = Path(sys.argv[1]).resolve()
    trigger = load_trigger(work_dir)

    todo, missing = [], []
    prompt_paths = sorted(work_dir.glob("*_prompt.json"))
    for prompt_path in prompt_paths:
        item_id = prompt_path.name[: -len("_prompt.json")]
        image_path = work_dir / f"{item_id}.png"
        if not image_path.exists():
            missing.append(item_id)
            continue
        prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
        verify_path = work_dir / f"{item_id}_verify.json"
        record = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.exists() else None
        image_hash = file_hash(image_path)
        stale = (
            record is None
            or record.get("verdict") == "ERROR"
            or record.get("scene") != prompt["scene"]
            or record.get("image_sha1") != image_hash
        )
        if OVERWRITE or stale:
            todo.append((item_id, image_path, verify_path, prompt, image_hash))

    print(f"{len(prompt_paths)} prompts in {work_dir}, {len(todo)} to verify.")
    if missing:
        print(f"이미지 없음 (건너뜀): {', '.join(missing)}")
    if not todo:
        return

    model, processor = qwen_caption.load_model()
    # do_sample=False인데 모델 기본 설정의 temperature 때문에 질문마다 경고가 찍혀 로그를 덮는다.
    model.generation_config.temperature = None
    counts = Counter()
    for i, (item_id, image_path, verify_path, prompt, image_hash) in enumerate(todo, start=1):
        result = verify_image(model, processor, image_path, prompt["scene"], trigger)
        record = {
            "id": item_id,
            "image": image_path.name,
            "image_sha1": image_hash,
            "seed_offset": int(prompt.get("seed_offset", 0)),
            "scene": prompt["scene"],
            **result,
        }
        verify_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        counts[record["verdict"]] += 1

        people = record.get("people") or {}
        print(
            f"[{i}/{len(todo)}] {item_id}: {record['verdict']}"
            f"  (people {people.get('expected')}/{people.get('visible')})"
        )
        for issue in record.get("issues") or []:
            print(f"    - {issue}")
        if record["verdict"] == "REVISE":
            print(f"    caption: {record['caption']}")
        if record.get("note"):
            print(f"    note: {record['note']}")

    print("Done.", ", ".join(f"{v} {counts[v]}" for v in VERDICTS + ["ERROR"] if counts[v]))


if __name__ == "__main__":
    main()
