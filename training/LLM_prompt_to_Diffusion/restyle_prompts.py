"""기존 Qwen 결과(visual_prompt)를 그대로 쓰고 화풍 문구만 교체한다.

Qwen3-8B를 다시 돌리지 않고 화풍만 바꿔 FLUX 입력 JSON을 새로 만들기 위한
스크립트다. visual_prompt 안에 남아 있는 이전 화풍(색연필/종이 질감) 표현은
새 화풍과 충돌하므로 함께 치환한다.

사용법:
    python restyle_prompts.py            # 프리셋 목록 출력
    python restyle_prompts.py inksketch  # 해당 프리셋으로 output_flux_inksketch 생성
"""

import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SOURCE_DIR = os.path.join(BASE_DIR, "output_flux")

# 이번에 뽑아볼 편지 (2장)
TARGET_FILES = ["letter_01_prompt.json", "letter_03_prompt.json"]

EVENT_PROMPT = "a birthday celebration"


# 기존 Qwen 출력에 남아 있는 예전 화풍(색연필/종이) 표현 -> 중립 표현
BASE_REPLACEMENTS = [
    (r", with soft pastel hues", ""),
    (r"gentle pencil strokes", "loose brushwork"),
    (r"soft pencil textures", "loose brushwork"),
    (r"gentle gouache strokes", "loose brushwork"),
    (r"soft colou?red pencils?", "loose brushwork"),
    (r"colou?red pencil", "digital gouache"),
    (r"textured paper", "soft diffused light"),
    (r"paper texture", "loose brushwork"),
    (r"hand-drawn", "painterly"),
]

# 흑백 화풍용: 색·조명 표현을 전부 걷어낸다.
MONOCHROME_REPLACEMENTS = [
    (r",? ?with soft pastel hues", ""),
    (r",? ?and warm golden light casting a cozy glow over their joyful faces",
     ", their faces lit by bright daylight"),
    (r",? ?with warm golden lighting", ""),
    (r",? ?through gentle, warm tones", ""),
    (r"\bwarm golden light(ing)?\b", "bright daylight"),
    (r"\bcolorful\b", ""),
    (r"\bwarm tones\b", "dense hatching"),
    (r"\bcozy glow\b", "bright daylight"),
    (r"\bloose brushwork\b", "loose ink linework"),
]

# 실사 사진 화풍용: 남아 있는 회화 표현을 걷어낸다.
# (BASE_REPLACEMENTS가 연필 표현을 "loose brushwork"로 바꾼 뒤에 적용된다)
PHOTO_REPLACEMENTS = [
    (r",? ?loose brushwork,? ?and", " and"),
    (r",? ?and loose brushwork", ""),
    (r",? ?loose brushwork", ""),
    (r"\bpainterly\b", ""),
]

# 플랫 일러스트용: 그라데이션·광원 묘사와 렌더링 불가능한 감각 표현을 걷어낸다.
FLAT_REPLACEMENTS = [
    (r",? ?and the faint scent of [a-z]+ in the air", ""),
    (r",? ?and the scent of [a-z]+", ""),
    (r",? ?surrounded by the subtle glow of", ", among"),
    (r"\bsoft golden light\b", "flat warm mustard tones"),
    (r"\bwarm golden light(ing)?\b", "flat warm mustard tones"),
    (r"\bsoft glow\b", "flat color"),
    (r"\bdimly lit\b", ""),
    (r"\bglowing\b", "brightly colored"),
    (r"\bloose brushwork\b", "flat color shapes"),
]

DEFAULT_TAIL = (
    "clean facial details. Strictly clean image without any text, letters, "
    "words, typography, watermark, or logos."
)

DEFAULT_NEGATIVE = (
    "black and white, grayscale, monochrome, sepia, colorless image, "
    "photograph, photography, photorealistic, hyperrealistic, 3D render, "
    "extreme bleakness, oppressive gloom, horror atmosphere, "
    "readable text, letters, words, typography, captions, signs, "
    "logo, watermark, signature, "
    "blurry, low quality, distorted anatomy, malformed hands, "
    "extra fingers, missing fingers, extra limbs, missing limbs, "
    "fused bodies, duplicated person, duplicate face"
)


# ============================================================
# 화풍 프리셋
# ============================================================
# lead     : 최종 프롬프트 맨 앞 "A {lead} of {event}" 문구
# style    : 그 뒤에 붙는 화풍 서술
# tail     : 마무리 제약 (생략 시 DEFAULT_TAIL)
# negative : negative_prompt (생략 시 원본 JSON 값 유지)
# extra    : visual_prompt에 추가로 적용할 치환 규칙
STYLES = {
    "anime": {
        "lead": "soft painterly anime illustration",
        "style": (
            "soft painterly anime illustration, digital gouache, muted pastel colors, "
            "soft diffused light, loose visible brushwork, soft edges, nostalgic atmosphere"
        ),
    },
    "bg": {
        "lead": "painterly animation background",
        "style": (
            "painterly animation background, digital gouache, muted natural colors, "
            "soft diffused light, loose brushwork"
        ),
    },
    "komorebi": {
        "lead": "painterly anime background art illustration",
        "style": (
            "digital gouache with visible angular brush strokes, "
            "desaturated sage green palette, single warm accent color, "
            "dappled sunlight filtering through dense foliage, komorebi light patches, "
            "high-key hazy light, low contrast, soft atmospheric haze, "
            "simplified flat foliage shapes, delicate linework, "
            "wide establishing shot, small figures set within a large environment, "
            "lush greenery filling most of the frame, "
            "serene nostalgic slice-of-life mood"
        ),
    },
    # 레퍼런스: 베네치아 곤돌라 펜 스케치.
    # 순수 흑백 선화이므로 기본 negative_prompt의 흑백 금지 조항을 반드시 덮어쓴다.
    "inksketch": {
        "lead": "black and white pen and ink sketch",
        "style": (
            "black ink on white paper, urban sketching style, "
            "loose confident ink linework with varying line weight, "
            "cross-hatching and parallel hatching for all shading, "
            "tone created purely by line density, no color, no gray wash, "
            "bare white paper for highlights, "
            "slightly uneven hand-drawn lines, architectural sketch, "
            "sketchbook drawing, edges fading into blank paper"
        ),
        "tail": (
            "simple confident linework for faces. Strictly clean image without any "
            "text, letters, words, typography, watermark, or logos."
        ),
        "negative": (
            "color, colored, vivid colors, painted, watercolor, gouache, "
            "gray wash, soft gradient shading, airbrush, blurry, "
            "photograph, photography, photorealistic, 3D render, "
            "readable text, letters, words, typography, captions, signs, "
            "logo, watermark, signature, "
            "low quality, distorted anatomy, malformed hands, "
            "extra fingers, missing fingers, extra limbs, missing limbs, "
            "fused bodies, duplicated person, duplicate face"
        ),
        "extra": MONOCHROME_REPLACEMENTS,
    },
    # inksketch를 사용자가 직접 다듬은 축약 버전.
    # negative/tail은 흑백 선화에 필수라 그대로 재사용한다.
    "ink2": {
        "lead": "black ink pen sketch",
        "style": (
            "black ink pen sketch, loose hand-drawn linework, "
            "architectural urban sketching, cross-hatching, monochrome, "
            "white paper background"
        ),
        "tail": (
            "simple confident linework for faces. Strictly clean image without any "
            "text, letters, words, typography, watermark, or logos."
        ),
        "negative": (
            "color, colored, vivid colors, painted, watercolor, gouache, "
            "gray wash, soft gradient shading, airbrush, blurry, "
            "photograph, photography, photorealistic, 3D render, "
            "readable text, letters, words, typography, captions, signs, "
            "logo, watermark, signature, "
            "low quality, distorted anatomy, malformed hands, "
            "extra fingers, missing fingers, extra limbs, missing limbs, "
            "fused bodies, duplicated person, duplicate face"
        ),
        "extra": MONOCHROME_REPLACEMENTS,
    },
    # 빈티지 필름 "질감"을 입힌 일러스트.
    # 그림은 유지하고 색바램·그레인·역광 같은 필름 특유의 질감만 가져온다.
    # 기본 negative가 sepia를 금지하므로 그 조항은 반드시 빼야 하고,
    # 대신 photograph 계열을 막아 실사화를 방지한다.
    "film": {
        "lead": "painted illustration with a vintage film look",
        "style": (
            "painted illustration, muted sepia and faded analog color, "
            "heavy film grain texture over the artwork, "
            "warm backlighting, deep shadows, soft haze, "
            "slightly washed-out highlights, low saturation, "
            "soft painterly rendering, nostalgic vintage atmosphere"
        ),
        "negative": (
            "photograph, photography, photorealistic, hyperrealistic, "
            "DSLR, film still of real people, realistic skin pores, 3D render, "
            "oversaturated, neon colors, HDR, clean digital look, "
            "flat vector art, harsh outlines, "
            "readable text, letters, words, typography, captions, signs, "
            "logo, watermark, signature, "
            "blurry, low quality, distorted anatomy, malformed hands, "
            "extra fingers, missing fingers, extra limbs, missing limbs, "
            "fused bodies, duplicated person, duplicate face"
        ),
    },
    # 플랫 레트로 리소그래프 일러스트.
    # "very little shading"이 핵심이라 그라데이션·광원 묘사를 negative로 막고,
    # visual_prompt에 남은 glow/golden light 표현도 FLAT_REPLACEMENTS로 걷어낸다.
    "retro": {
        "lead": "flat retro-style illustration",
        "style": (
            "hand-painted gouache look with subtle risograph grain, "
            "clean thin dark outlines defining simplified shapes, "
            "flat areas of color with very little shading, "
            "limited warm palette of mustard yellow, vermilion red, "
            "deep forest green and soft cream, small touches of navy, "
            "printed paper texture, "
            "cozy nostalgic vintage storybook atmosphere"
        ),
        "tail": (
            "simple flat facial features. Strictly clean image without any text, "
            "letters, words, typography, watermark, or logos."
        ),
        "negative": (
            "photograph, photography, photorealistic, hyperrealistic, 3D render, "
            "smooth gradients, soft airbrush shading, volumetric lighting, "
            "glossy highlights, realistic texture, depth of field blur, "
            "oversaturated, neon colors, "
            "readable text, letters, words, typography, captions, signs, "
            "logo, watermark, signature, "
            "low quality, distorted anatomy, malformed hands, "
            "extra fingers, missing fingers, extra limbs, missing limbs, "
            "fused bodies, duplicated person, duplicate face"
        ),
        "extra": FLAT_REPLACEMENTS,
    },
    # 레퍼런스: 창가에서 머그를 든 소녀, 눈 내리는 창밖, 크리스마스 트리.
    # retro의 따뜻한 한정 팔레트는 유지하되 평면성 대신 회화 질감과 먹선을 쓴다.
    # 장식 밀도(오너먼트·눈송이·갈란드)가 이 화풍의 인상을 크게 좌우한다.
    "cozy": {
        "lead": "warm painterly anime illustration",
        "style": (
            "hand-painted gouache texture with fine paper grain, "
            "thin dark ink linework over painted shapes, "
            "soft gentle shading without harsh gradients, "
            "limited warm palette of cream, butter yellow, vermilion red, "
            "deep forest green and navy blue, "
            "dense decorative details such as ornaments, snowflakes and garlands, "
            "soft anime face with rosy cheeks and gently closed eyes, "
            "cozy nostalgic winter interior, medium close-up of the figure"
        ),
        "tail": (
            "delicate linework on hair and clothing folds. Strictly clean image "
            "without any text, letters, words, typography, watermark, or logos."
        ),
        "negative": (
            "photograph, photography, photorealistic, hyperrealistic, 3D render, "
            "flat vector art, outlineless flat shapes, minimal illustration, "
            "smooth airbrush gradients, glossy highlights, "
            "oversaturated, neon colors, muted grey palette, desaturated, "
            "empty sparse background, "
            "readable text, letters, words, typography, captions, signs, "
            "logo, watermark, signature, "
            "blurry, low quality, distorted anatomy, malformed hands, "
            "extra fingers, missing fingers, extra limbs, missing limbs, "
            "fused bodies, duplicated person, duplicate face"
        ),
        "extra": FLAT_REPLACEMENTS,
    },
}


# cozy를 크리스마스 외 데이터셋에 쓸 때의 변형.
# 질감·먹선·팔레트·얼굴 표현·negative는 그대로 두고, 크리스마스 소재 문구
# (장식 목록, 겨울 실내 배경)만 이벤트에 맞게 바꾼다.
def cozy_variant(decorations, setting):
    base = STYLES["cozy"]
    style = base["style"].replace(
        "ornaments, snowflakes and garlands", decorations
    ).replace(
        "cozy nostalgic winter interior, medium close-up of the figure", setting
    )
    return dict(base, style=style)


STYLES["cozy_birthday"] = cozy_variant(
    "bunting, candles and confetti",
    "cozy nostalgic atmosphere, medium close-up of the figure",
)

# 연인 편지는 두 사람이 함께 나오는 장면이 많아 figure를 figures로 둔다.
STYLES["cozy_couple"] = cozy_variant(
    "string lights, potted plants and small keepsakes",
    "cozy nostalgic everyday atmosphere, medium close-up of the figures",
)

# 두 사람 장면에서 인물 구분 정보가 없으면 FLUX가 같은 얼굴·머리·옷을 복제해
# 쌍둥이처럼 그린다. negative의 "duplicate face"로는 막히지 않아서
# 머리 모양과 옷 색을 장면 문장 뒤에 명시해 두 사람을 떼어놓는다.
# "two pairs of gloves" 같은 사물 수량에 걸리지 않게 two 뒤에 사람 명사가 올 때만 잡는다.
PAIR_PATTERN = re.compile(
    r"\btwo\s+(?:\w+\s+){0,2}(?:friends|people|students|women|men|girls|boys)\b"
    r"|\bcouple\b",
    re.IGNORECASE,
)

# 모든 편지가 같은 두 사람으로 보이지 않게 외형 조합을 여러 개 두고
# 편지 번호로 돌려 쓴다(같은 편지는 다시 돌려도 같은 조합). 옷 색은 화풍 팔레트 안에서 고른다.
PAIR_LOOKS = [
    ("short black hair in navy and forest green clothes",
     "long wavy brown hair in cream and vermilion red clothes"),
    ("medium-length wavy brown hair and round glasses in cream and mustard clothes",
     "a black bob cut in navy and vermilion red clothes"),
    ("neatly side-parted black hair in forest green and butter yellow clothes",
     "a high dark brown ponytail in cream and navy clothes"),
    ("tousled light brown hair in vermilion red and cream clothes",
     "long straight black hair with bangs in forest green and butter yellow clothes"),
    ("buzzed short black hair in butter yellow and navy clothes",
     "short wavy chestnut hair with a hairpin in vermilion red and forest green clothes"),
]

PAIR_CLAUSES = [
    f"the two people look clearly different from each other, "
    f"one with {a}, the other with {b}"
    for a, b in PAIR_LOOKS
]

COUPLE_PAIR_CLAUSES = [
    f"the man and the woman look clearly different from each other, "
    f"the man with {a}, the woman with {b}"
    for a, b in PAIR_LOOKS
]

PAIR_REPLACEMENTS = [
    (r"\bmatching\s+", ""),
]

# 신문·간판·포장지처럼 원래 글자가 있는 소재는 "no text" tail과 negative가 있어도
# FLUX가 가짜 활자를 그려 넣는다. 장면 문장에서 글자 없는 소재로 바꿔 쓴다.
TEXT_PRONE_REPLACEMENTS = [
    (r"\bon a newspaper spread\b", "on a plain brown paper sheet"),
    (r"\bnewspapers?\b", "plain brown paper"),
    (r"\bconvenience store\b", "warmly lit corner shop with a blank awning"),
    (r"\b(?:quiet\s+)?bus terminal\b", "quiet roadside bus stop"),
    (r"\b(rice roll|gimbap) wrapper\b", r"\1 wrapped in plain foil"),
    (r"\bexamine a painting\b", "examine a large landscape painting on a bare wall"),
]

# Qwen이 연인 편지도 "Two Korean friends"로 쓰는 경우가 많아 연인으로 되돌린다.
COUPLE_REPLACEMENTS = PAIR_REPLACEMENTS + [
    (r"\bTwo Korean friends\b", "A young Korean couple, a man and a woman,"),
]

# 구도 자유 버전. 화풍 문구는 위와 같고, 배경·샷 크기를 고정하던 마지막 구절만 뺐다.
# "winter interior, medium close-up" 때문에 장면이 달라도 실내 가슴샷으로 수렴해서
# 배경과 샷 크기는 장면 문장(편지 내용)이 정하게 둔다.
STYLES["cozy_free"] = dict(
    cozy_variant(
        "ornaments, snowflakes and garlands",
        "cozy nostalgic winter atmosphere",
    ),
    extra=FLAT_REPLACEMENTS + TEXT_PRONE_REPLACEMENTS + PAIR_REPLACEMENTS,
    pair=PAIR_CLAUSES,
)
STYLES["cozy_birthday_free"] = dict(
    cozy_variant(
        "bunting, candles and confetti",
        "cozy nostalgic atmosphere",
    ),
    extra=FLAT_REPLACEMENTS + TEXT_PRONE_REPLACEMENTS + PAIR_REPLACEMENTS,
    pair=PAIR_CLAUSES,
)
STYLES["cozy_couple_free"] = dict(
    cozy_variant(
        "string lights, potted plants and small keepsakes",
        "cozy nostalgic everyday atmosphere",
    ),
    extra=FLAT_REPLACEMENTS + TEXT_PRONE_REPLACEMENTS + COUPLE_REPLACEMENTS,
    pair=COUPLE_PAIR_CLAUSES,
)

# LoRA 학습 데이터용. 질감·먹선·명암·팔레트·디테일 밀도만 남기고
# 소품 이름·계절·배경·샷 크기·표정은 뺐다. 캡션에 없는데 이미지마다 들어가는 요소는
# 트리거 워드가 화풍으로 흡수한다 (cozy_couple_free로 만든 해변 장면에도
# 전구 줄과 화분이 들어갔고 인물은 모두 눈을 감았다).
# 인물 묘사는 figure로 떼어 두고, batch_generate.py가 인물 장면에만 붙인다.
STYLES["cozy_lora"] = dict(
    STYLES["cozy"],
    style=(
        "hand-painted gouache texture with fine paper grain, "
        "thin dark ink linework over painted shapes, "
        "soft gentle shading without harsh gradients, "
        "limited warm palette of cream, butter yellow, vermilion red, "
        "deep forest green and navy blue, "
        "dense small details throughout the scene, "
        "cozy nostalgic atmosphere"
    ),
    figure=(
        "soft anime face with rosy cheeks, "
        "delicate linework on hair and clothing folds"
    ),
    tail=(
        "Strictly clean image without any text, letters, words, typography, "
        "watermark, or logos."
    ),
)


def tidy(text):
    """치환 후 남은 중복 공백·쉼표를 정리한다."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r",\s*\.", ".", text)
    return text.strip().strip(",").strip()


def restyle(visual_prompt, extra_rules):
    text = visual_prompt
    for pattern, replacement in BASE_REPLACEMENTS + extra_rules:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return tidy(text)


def main():
    if len(sys.argv) < 2:
        print("사용 가능한 프리셋:")
        for name, preset in STYLES.items():
            print(f"  {name:12s} -> output_flux_{name}")
            print(f"                {preset['style'][:66]}...")
        print()
        print("사용법: python restyle_prompts.py <preset> [소스폴더] [출력폴더] [이벤트]")
        return

    preset_name = sys.argv[1]
    if preset_name not in STYLES:
        print(f"알 수 없는 프리셋: {preset_name}")
        print("사용 가능:", ", ".join(STYLES))
        sys.exit(1)

    # 생일 외의 데이터셋(크리스마스 등)에도 같은 프리셋을 적용할 수 있게
    # 소스/출력 폴더와 이벤트 문구를 인자로 받는다.
    source_dir = (
        os.path.join(BASE_DIR, sys.argv[2]) if len(sys.argv) > 2 else SOURCE_DIR
    )
    output_dir = (
        os.path.join(BASE_DIR, sys.argv[3])
        if len(sys.argv) > 3
        else os.path.join(BASE_DIR, f"output_flux_{preset_name}")
    )
    event_prompt = sys.argv[4] if len(sys.argv) > 4 else EVENT_PROMPT

    targets = (
        TARGET_FILES
        if source_dir == SOURCE_DIR
        else sorted(f for f in os.listdir(source_dir) if f.endswith("_prompt.json"))
    )

    preset = STYLES[preset_name]
    os.makedirs(output_dir, exist_ok=True)

    for filename in targets:
        with open(os.path.join(source_dir, filename), "r", encoding="utf-8") as f:
            data = json.load(f)

        visual_prompt = restyle(
            data["visual_prompt"].strip().rstrip("."),
            preset.get("extra", []),
        )
        if preset.get("pair") and PAIR_PATTERN.search(visual_prompt):
            letter_no = int(re.search(r"\d+", filename).group())
            pair = preset["pair"][(letter_no - 1) % len(preset["pair"])]
            visual_prompt = f"{visual_prompt}, {pair}"

        flux_prompt = (
            f"A {preset['lead']} of {event_prompt}, {preset['style']}. "
            f"{visual_prompt}. "
            f"{preset.get('tail', DEFAULT_TAIL)}"
        )

        result = dict(data)
        result["event"] = event_prompt
        result["style"] = preset["style"]
        result["visual_prompt"] = visual_prompt
        result["flux_prompt"] = flux_prompt
        result["negative_prompt"] = preset.get(
            "negative", data.get("negative_prompt", DEFAULT_NEGATIVE)
        )

        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print("=" * 60)
        print(filename)
        print("=" * 60)
        print("[PROMPT]  ", flux_prompt)
        print()
        print("[NEGATIVE]", result["negative_prompt"][:120], "...")
        print()

    print("Saved to:", output_dir)


if __name__ == "__main__":
    main()
