# Building a style-LoRA dataset

This folder contains the pipeline that built the training dataset for the `mmt_cozy` style LoRA. It turns a hand-designed scene list into a set of verified image–caption pairs:

```
scenes_cozy50.txt ──▶ prompts ──▶ FLUX images ──▶ VLM verification ──▶ regenerate failures ──▶ final dataset
  50 scenes          batch_generate   Diffusion/FLUX.py   Caption/verify_captions.py   finalize_dataset.py regen   finalize_dataset.py build
```

From 50 designed scenes, 43 images were kept after VLM screening and a final manual review.

The images, captions, and LoRA weights are **not included**. The LoRA training run itself (rank 32) is also not part of this folder.

## The core idea: the trigger word must carry the style

A style LoRA should learn the *style* under its trigger word (`mmt_cozy`) and nothing else. If a caption describes the style ("gouache", "ink linework", "cozy", "rosy cheeks"), the model attaches the style to those words instead of to the trigger. So the pipeline keeps the two apart:

- **Images** are generated with a detailed style preset (`cozy_lora` in `LLM_prompt_to_Diffusion/restyle_prompts.py`).
- **Captions** are only `mmt_cozy, <scene content>`, with no style, medium, or mood words. Both the captioner and the verifier reject a fixed list of style words.

## Designing the scenes

`scenes_cozy50.txt` holds 50 scenes, written independently of the letters used for evaluation, so that the trigger learns the style rather than particular content:

- **People vs. no people:** 33 scenes with people (15 interactions, 10 people alone, 5 face or upper-body close-ups, 3 hand close-ups) and 17 without (9 backgrounds and landscapes, 8 objects and food).
- **Cross axes:** 30 daytime and 20 evening or night scenes, seasons spread evenly, about half indoors and half outdoors, and a mix of close-up, medium, and wide shots.
- **Exclusions:** subjects that invite fake text (newspapers, signs, book covers, phone screens), and birthday, Christmas, and couple scenes, which would overlap with the evaluation letters.
- **Distinct people:** when two people of the same gender appear, the scene states different hair and clothing for each, to avoid twin-like faces.

The preset's face description is added only to scenes with people. When it was attached everywhere, FLUX drew people into background and object scenes.

## Verifying images with a VLM

`Caption/verify_captions.py` checks each image against the scene it was generated from, using Qwen2.5-VL-7B, and returns one of three verdicts:

| verdict | meaning | action |
|---|---|---|
| PASS | the image matches the scene | keep image and caption |
| REVISE | usable image, but setting, objects, or details differ | keep image, minimally rewrite the caption to match it |
| REGENERATE | wrong head count, missing main subject or action, serious anatomy defects, or fake text | discard and regenerate with a new seed |

When given the whole checklist at once, the 7B model copied the example JSON and passed almost everything. The check was therefore split into independent questions:

- **Head count:** the expected number of people is read from the scene text alone, and the visible number from the image alone. Code compares the two numbers.
- **Text and defects:** asked as separate yes/no questions from the image alone, without the prompt.
- **Semantics:** subjects, action, setting, objects, and stated details are compared with the prompt. Each item is answered "ok" or with what differs, in a blank template with no pre-filled values.

Each result is saved as `<id>_verify.json`. A verdict is ignored if the image or the scene changed after verification, detected by hashes, so only regenerated images are checked again.

## Running it

```bash
bash build_dataset.sh            # all stages; safe to re-run, it resumes
bash build_dataset.sh verify     # a single stage: prompts | images | verify | regen | final
PY=/path/to/python NGPU=2 MAX_ATTEMPTS=4 bash build_dataset.sh
```

- `prompts`: `batch_generate.py` writes `<id>_prompt.json` and an initial caption `<id>.txt` for each scene.
- `images`: `Diffusion/FLUX.py` generates only missing images, at 1024 × 1024, split across GPUs.
- `verify`: VLM verification as described above.
- `regen`: REGENERATE images move to `rejected/` and get a new seed, then are generated and verified again, up to `MAX_ATTEMPTS` times.
- `final`: PASS and REVISE images are copied with their verified captions into `dataset_mmt_cozy/`, a folder with only `<id>.png` and `<id>.txt`.

To override a verdict by hand, edit `verdict` or `caption` in `<id>_verify.json` and run `final` again.

## Running FLUX.2 on older GPUs

The dataset was generated on TITAN Xp GPUs (Pascal, 12 GB). There, the fp16 memory-efficient attention kernel was about 11× slower than the math path, but the math path materializes the full attention matrix and ran out of memory at 1024 × 1024. `Diffusion/FLUX.py` therefore keeps the math path and computes attention in chunks of heads to cut peak memory. Short or differently shaped calls, such as the text encoder, pass through unchanged.

## Files

```
training/
├── build_dataset.sh                      # runs the stages above
├── scenes_cozy50.txt                     # 50 designed scenes
├── batch_generate.py                     # scenes -> FLUX prompts + initial captions
├── finalize_dataset.py                   # status / regen / build
├── Caption/
│   ├── Qwen2.5-VL_caption.py             # captioning with a style-word filter (also used by the verifier)
│   └── verify_captions.py                # PASS / REVISE / REGENERATE verification
├── LLM_prompt_to_Diffusion/
│   └── restyle_prompts.py                # style presets, incl. cozy_lora
└── Diffusion/
    └── FLUX.py                           # batch image generation (sharded, Pascal-friendly attention)
```

Code comments are in Korean.
