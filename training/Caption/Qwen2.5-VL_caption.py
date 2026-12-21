"""FLUX 스타일 LoRA 학습용 캡션을 Qwen2.5-VL-7B로 뽑는다.

이미지마다 같은 이름의 .txt를 옆에 만든다(ai-toolkit·kohya가 읽는 형식).
캡션 형식: "mmt_cozy, [occasion], [visible image content]"

화풍은 트리거 단어(mmt_cozy)가 전부 떠안아야 하므로 캡션에 화풍 표현이 섞이면
LoRA가 화풍을 트리거에 묶지 못한다. 그래서 금지 단어가 나오면 한 번 다시 뽑는다.

사용법:
    python Qwen2.5-VL_caption.py                       # img_data/christmas
    CAPTION_INPUT_DIR=../img_data/couple python Qwen2.5-VL_caption.py
    CAPTION_OVERWRITE=1 python Qwen2.5-VL_caption.py   # 기존 .txt 덮어쓰기
"""

import os
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
INPUT_DIR = Path(os.environ.get("CAPTION_INPUT_DIR", BASE_DIR.parent / "img_data" / "christmas")).resolve()
OVERWRITE = os.environ.get("CAPTION_OVERWRITE") == "1"
TRIGGER = "mmt_cozy"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# 캡션에 들어가면 안 되는 화풍 표현. 단어 경계로 검사한다.
# painting·painted·drawn은 장면 속 사물(벽에 걸린 그림, 칠한 벽, 커튼)일 수 있어 뺐다.
STYLE_WORDS = [
    "painterly", "illustration", "illustrated",
    "gouache", "watercolou?r", "brush\\w*", "texture[sd]?", "textured",
    "anime", "manga", "cartoon", "drawing", "sketch\\w*",
    "artwork", "art style", "style", "linework", "line art", "ink",
    "palette", "pastel", "rendered", "hand-painted",
    # 분위기 형용사도 화풍 쪽이라 트리거가 떠안게 둔다. cozy는 트리거 이름과도 겹친다.
    "cozy", "cosy", "nostalgic", "whimsical", "dreamy",
    # 감은 눈·발그레한 볼은 이 화풍의 얼굴 표현이라 캡션에 적으면 트리거가 못 배운다.
    "rosy", "blush\\w*", "closed eyes", "eyes closed",
]
STYLE_PATTERN = re.compile(r"\b(" + "|".join(STYLE_WORDS) + r")\b", re.IGNORECASE)

# 이미지로는 알 수 없는 관계 추측. 나오면 화풍 단어와 같이 다시 쓰게 한다.
RELATION_WORDS = [
    "couples?", "friends?", "siblings?", "sisters?", "brothers?",
    "boyfriend", "girlfriend", "lovers?", "family", "partners?", "roommates?",
]
RELATION_PATTERN = re.compile(r"\b(" + "|".join(RELATION_WORDS) + r")\b", re.IGNORECASE)

# 구도는 캡션 문장 안에서 고르게 하면 한 값(medium shot, close-up)으로 쏠려서
# "몸이 어디까지 보이나"를 객관식으로 따로 묻고 규칙으로 구도 단어에 옮긴다.
FRAMING_QUESTION = """Look at the main person or people in this image. How much of their body is inside the frame?
A) only the head and shoulders or chest
B) down to the waist or hips
C) down to the knees or thighs
D) the entire body from head to feet
E) the people are small within a large scene
Answer with a single letter."""

FRAMING_BY_ANSWER = {
    "A": "close-up",
    "B": "medium shot",
    "C": "medium shot",
    "D": "full body shot",
    "E": "wide shot",
}
FRAMING_PATTERN = re.compile(
    r",?\s*\b(extreme\s+)?(close-up|closeup|medium(\s+close-up)?\s+shot|medium shot|"
    r"full[- ]body( shot)?|wide shot|long shot)\b\.?",
    re.IGNORECASE,
)

INSTRUCTION = f"""Write a training caption for this image, for a style LoRA dataset.

Format (one line):
{TRIGGER}, [occasion], [visible image content]

Rules:
- Start with exactly "{TRIGGER}, ".
- Describe only what is actually visible: the people, their actions and expressions, the place and the main objects.
- For each person, say "young man" or "young woman" when the gender is apparent; use "young adult" only when it is truly unclear. Mention hair and clothing with their colors.
- Do not mention the framing or shot type (close-up, medium shot and so on); it is added separately.
- Mention lighting, time of day, weather or season only when it is clearly visible.
- Occasion: write "Christmas" if a Christmas tree, Christmas ornaments or baubles, garlands, wreaths or Santa are visible; write "Birthday" if a birthday cake with candles, party hats or birthday balloons are visible; write "Graduation" if a graduation gown or cap is visible. If none of these cues is visible, omit the occasion and its comma.
- Keep it to 1-2 concise sentences.
- Never describe the art style, medium or mood. Do not use words such as painterly, painting style, illustration, gouache, watercolor, brushwork, texture, anime, drawing, sketch, linework, palette, style, cozy, nostalgic or dreamy.
- Do not mention closed eyes, rosy cheeks or blushing; describe expressions only as smiling, laughing, looking down and so on.
- Do not guess relationships or situations that are not visible. Never write "friends", "couple", "siblings", "family" or "partners"; describe each person instead (e.g. "a young man and a young woman").

Examples of the format:
{TRIGGER}, Birthday, a young man with curly brown hair in a grey hoodie blows out candles on a cake at a kitchen table while a young woman in a blue dress claps beside him.
{TRIGGER}, a young woman with a black bob in a green raincoat holds an umbrella on a rainy street lined with shops.

Output only the caption line."""

RETRY_NOTE = (
    "Your previous caption used words that are not allowed ({words}): art style, medium "
    "or mood words, or guessed relationships. Rewrite it without them, describing only "
    "the visible content and each person individually."
)


def load_model():
    # Pascal(TITAN Xp)에서 torch는 bf16을 에뮬레이션으로 지원한다고 보고한다.
    # Qwen2.5-VL은 fp16에서 활성값이 넘쳐 깨진 출력이 나올 수 있어 기본은 bf16으로 둔다.
    dtype_name = os.environ.get("CAPTION_DTYPE", "bf16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
    print(f"Loading {MODEL_NAME} ({dtype_name})...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, device_map="auto"
    ).eval()
    # 1024x1024 이미지를 그대로 보되(약 1,300 패치) 그 이상은 줄인다.
    processor = AutoProcessor.from_pretrained(MODEL_NAME, max_pixels=1024 * 1024)
    return model, processor


@torch.inference_mode()
def generate(model, processor, image, messages, max_new_tokens=120):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(
        output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )[0].strip()


def normalize(caption):
    """한 줄로 합치고, 트리거로 시작하게 맞추고, 모델이 적은 구도 표현은 걷어낸다."""
    caption = " ".join(caption.split()).strip().strip('"').strip()
    caption = re.sub(rf"^{TRIGGER}\s*,?\s*", "", caption, flags=re.IGNORECASE)
    caption = FRAMING_PATTERN.sub("", caption).strip().rstrip(",.").strip()
    return f"{TRIGGER}, {caption}"


def banned_words(caption):
    found = STYLE_PATTERN.findall(caption) + RELATION_PATTERN.findall(caption)
    return sorted({m.lower() for m in found})


def ask_framing(model, processor, image):
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": FRAMING_QUESTION}],
    }]
    answer = generate(model, processor, image, messages, max_new_tokens=5)
    letter = re.search(r"[A-E]", answer.upper())
    return FRAMING_BY_ANSWER[letter.group()] if letter else None


def caption_image(model, processor, path):
    image = Image.open(path).convert("RGB")
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}],
    }]
    caption = normalize(generate(model, processor, image, messages))

    found = banned_words(caption)
    if found:
        messages += [
            {"role": "assistant", "content": [{"type": "text", "text": caption}]},
            {"role": "user", "content": [{"type": "text", "text": RETRY_NOTE.format(words=", ".join(found))}]},
        ]
        caption = normalize(generate(model, processor, image, messages))
        found = banned_words(caption)

    framing = ask_framing(model, processor, image)
    caption = f"{caption}, {framing}." if framing else f"{caption}."
    return caption, found


def main():
    images = sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    todo = [p for p in images if OVERWRITE or not p.with_suffix(".txt").exists()]
    print(f"{len(images)} images in {INPUT_DIR}, {len(todo)} to caption.")
    if not todo:
        return

    model, processor = load_model()
    flagged = []
    for i, path in enumerate(todo, start=1):
        caption, found = caption_image(model, processor, path)
        path.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
        mark = f"  [BANNED WORDS LEFT: {', '.join(found)}]" if found else ""
        print(f"[{i}/{len(todo)}] {path.name}: {caption}{mark}")
        if found:
            flagged.append(path.name)

    print("Done.")
    if flagged:
        print("금지 단어가 남은 캡션 (직접 확인 필요):", ", ".join(flagged))


if __name__ == "__main__":
    main()
