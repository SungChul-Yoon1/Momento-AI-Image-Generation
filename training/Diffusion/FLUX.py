import os
import json
import gc
import hashlib
import time
import torch
from pathlib import Path
from PIL import Image

# CUDA 메모리 단편화 완화
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# Pascal(TITAN Xp, sm_61)에서 1024x1024를 돌리기 위한 attention.
# - fp16 메모리 효율 커널은 이 GPU에서 math 경로보다 11배 느리다 (916ms vs 81ms/호출).
# - math 경로는 attention 행렬 전체를 만들어 1024x1024에서 4.6GB를 쓰고, 12GB에서 OOM이 난다.
# 그래서 math 경로를 쓰되 head를 나눠 계산해 피크 메모리만 줄인다.
# 텍스트 인코더(Qwen3, GQA)처럼 짧거나 head 수가 다른 호출은 그대로 통과시킨다.
def head_chunked_sdpa(original, chunk=6, min_tokens=4096):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if (
            query.dim() != 4
            or query.shape[-2] < min_tokens
            or key.shape[1] != query.shape[1]
        ):
            return original(query, key, value, attn_mask, *args, **kwargs)

        outputs = []
        for start in range(0, query.shape[1], chunk):
            end = start + chunk
            mask = attn_mask
            if mask is not None and mask.dim() == 4 and mask.shape[1] > 1:
                mask = mask[:, start:end]
            with sdpa_kernel(SDPBackend.MATH):
                outputs.append(original(
                    query[:, start:end], key[:, start:end], value[:, start:end],
                    mask, *args, **kwargs,
                ))
        return torch.cat(outputs, dim=1)

    return sdpa


# ============================================================
# 1. runner.py에서 사용하는 FluxGenerator 이식
# ============================================================
class FluxGenerator:
    def __init__(self, model_id: str, device: str, cpu_offload: bool = True):
        self.model_id = model_id
        self.device = device
        self.cpu_offload = cpu_offload
        self.pipe = None

    def load(self) -> None:
        # FLUX.2-klein은 Flux2Pipeline(Mistral3 텍스트 인코더용)이 아니라
        # Flux2KleinPipeline(Qwen3 텍스트 인코더용)을 써야 한다.
        # Flux2Pipeline.from_pretrained는 타입이 안 맞아도 예외 없이 "로드"되고
        # generate() 호출 시점에야 텍스트 인코더 chat template 오류로 죽기 때문에
        # try/except로는 걸러지지 않는다. model_index.json의 _class_name을 보고
        # 올바른 파이프라인 클래스를 명시적으로 선택한다.
        from diffusers import Flux2KleinPipeline, Flux2Pipeline

        # torch.cuda.is_bf16_supported()는 에뮬레이션까지 쳐서 Pascal에서도 True를 돌려준다.
        # 그러면 느린 에뮬레이션 bf16으로 돌고 메모리 효율 attention도 못 쓰므로,
        # 하드웨어 bf16이 있는 Ampere(sm_80) 이상에서만 bf16을 쓴다.
        native_bf16 = (
            self.device.startswith("cuda")
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        )
        dtype = torch.bfloat16 if native_bf16 else torch.float16

        if self.device.startswith("cuda") and not native_bf16:
            torch.nn.functional.scaled_dot_product_attention = head_chunked_sdpa(
                torch.nn.functional.scaled_dot_product_attention
            )

        pipeline_cls = Flux2KleinPipeline if "klein" in self.model_id.lower() else Flux2Pipeline
        self.pipe = pipeline_cls.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        )

        if self.cpu_offload and hasattr(self.pipe, "enable_model_cpu_offload"):
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)

        if hasattr(self.pipe, "vae") and hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()

    def generate(self, prompt: str, seed: int, width: int, height: int, steps: int, guidance: float, negative_prompt: str | None = None) -> tuple[Image.Image, float]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        started = time.time()

        pipe_kwargs = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "generator": generator,
        }

        # FLUX.2-klein-base는 (schnell과 달리) guidance-distilled 모델이 아니라서
        # guidance_scale > 1이면 실제로 classifier-free guidance를 수행한다.
        # 이 파이프라인의 __call__은 negative_prompt 문자열 인자를 받지 않고
        # negative_prompt_embeds만 받으므로(비워두면 내부적으로 ""를 사용),
        # 우리가 원하는 negative_prompt 텍스트를 직접 인코딩해서 넘겨줘야 실제로 적용된다.
        if negative_prompt and guidance > 1.0:
            # pipe.__call__ 전체가 @torch.no_grad()로 감싸여 있는 것과 달리
            # encode_prompt를 여기서 단독 호출하면 grad tracking이 켜진 채로
            # 4B 텍스트 인코더 전체의 활성값을 저장해 VRAM이 순식간에 터진다.
            with torch.no_grad():
                pipe_kwargs["negative_prompt_embeds"] = self.pipe.encode_prompt(
                    prompt=negative_prompt,
                    device=self.pipe._execution_device,
                )[0]

        # runner.py 방식의 표준 파이프라인 호출
        image = self.pipe(**pipe_kwargs).images[0]

        # 서비스에서 계속 켜놓고 여러 장을 연달아 생성할 때 CUDA 캐시가
        # 계속 쌓여 VRAM이 터지는 것을 막기 위해, 매 생성 직후 캐시를 비운다.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return image, time.time() - started

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# 2. 경로 및 환경 설정
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# [모델 선택] runner.py 기본값인 FLUX.2-klein-base-4B 적용
MODEL_NAME = "black-forest-labs/FLUX.2-klein-base-4B"
DEVICE = "cuda:0"

IMAGE_WIDTH = int(os.environ.get("FLUX_WIDTH", "768"))
IMAGE_HEIGHT = int(os.environ.get("FLUX_HEIGHT", "768"))
STEPS = int(os.environ.get("FLUX_STEPS", "28"))
GUIDANCE_SCALE = float(os.environ.get("FLUX_GUIDANCE_SCALE", "3.5"))

# 시드 재시도용. 0이면 기존과 동일한 결과가 나온다.
SEED_OFFSET = int(os.environ.get("FLUX_SEED_OFFSET", "0"))

if os.environ.get("FLUX_INPUT_DIR"):
    INPUT_DIR = Path(os.environ["FLUX_INPUT_DIR"])
else:
    flux_prompt_dir = PROJECT_ROOT / "LLM_prompt_to_Diffusion" / "output_flux"
    if flux_prompt_dir.exists() and any(f.endswith("_prompt.json") for f in os.listdir(flux_prompt_dir)):
        INPUT_DIR = flux_prompt_dir
    else:
        INPUT_DIR = PROJECT_ROOT / "LLM_prompt_to_Diffusion" / "output"

OUTPUT_DIR = Path(os.environ["FLUX_OUTPUT_DIR"]) if os.environ.get("FLUX_OUTPUT_DIR") else BASE_DIR / "output_flux"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. 모델 로드 및 실행
# ============================================================
print("=" * 60)
print(f"Loading FLUX.2 Klein Model (Stand-alone Mode)...")
print("=" * 60)

generator = FluxGenerator(MODEL_NAME, DEVICE, cpu_offload=True)
generator.load()

print("FLUX Pipeline Loaded Successfully!")

# JSON 파일 검색
json_files = sorted(
    f for f in os.listdir(INPUT_DIR) if f.endswith("_prompt.json")
)

# GPU 여러 장에서 같은 폴더를 나눠 돌릴 때 사용 (예: FLUX_SHARD=0/2, 1/2).
# CUDA_VISIBLE_DEVICES로 GPU를 하나씩 지정해 프로세스를 따로 띄운다.
if os.environ.get("FLUX_SHARD"):
    shard_index, shard_count = map(int, os.environ["FLUX_SHARD"].split("/"))
    json_files = json_files[shard_index::shard_count]

print("=" * 60)
print(f"Found {len(json_files)} prompt JSON files in {INPUT_DIR}.")
print("=" * 60)

try:
    for index, filename in enumerate(json_files, start=1):
        input_path = INPUT_DIR / filename
        output_path = OUTPUT_DIR / filename.replace("_prompt.json", ".png")

        print("=" * 60)
        print(f"[{index}/{len(json_files)}] {filename}")
        print("=" * 60)

        if output_path.exists():
            print("Already exists. Skip.")
            continue

        with open(input_path, "r", encoding="utf-8") as f:
            prompt_data = json.load(f)

        positive_prompt = (
            prompt_data.get("flux_prompt")
            or prompt_data.get("sdxl_prompt")
            or prompt_data.get("visual_prompt", "")
        )

        if not positive_prompt:
            print("Empty prompt. Skip.")
            continue

        negative_prompt = prompt_data.get("negative_prompt", "")

        print("\nPrompt:")
        print(positive_prompt)
        print(f"\nGenerating image with FLUX.2...")

        # 파일별로 고정된 서로 다른 시드: 결과는 재현하면서도 구도 수렴을 줄임 (SDXL.py와 동일한 방식)
        # FLUX_SEED_OFFSET으로 같은 프롬프트를 다른 시드로 다시 뽑을 수 있다.
        # 손가락이 뭉개진 컷을 프롬프트는 그대로 두고 재시도할 때 쓴다.
        # JSON의 seed_offset은 이미지별 재시도용이다 (finalize_dataset.py regen이 올린다).
        seed = int(hashlib.sha256(filename.encode("utf-8")).hexdigest()[:8], 16)
        seed = (seed + SEED_OFFSET + int(prompt_data.get("seed_offset", 0))) % (2 ** 31)

        image, seconds = generator.generate(
            prompt=positive_prompt,
            seed=seed,
            width=IMAGE_WIDTH,
            height=IMAGE_HEIGHT,
            steps=STEPS,
            guidance=GUIDANCE_SCALE,
            negative_prompt=negative_prompt,
        )

        image.save(output_path)
        print(f"Saved: {output_path} ({seconds:.1f}s, seed={seed})")

finally:
    generator.unload()

print("=" * 60)
print("FLUX Generation completed!")
print("=" * 60)