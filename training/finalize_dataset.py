"""VLM 검수 결과(Caption/verify_captions.py)로 LoRA 학습 데이터셋을 확정한다.

작업 폴더(batch_generate.py --out)에는 프롬프트·검수 기록·버린 이미지가 섞여 있어서
학습에는 이미지와 캡션만 담은 별도 폴더를 만들어 쓴다.

    status  판정별 개수와 아직 검수 안 된 이미지를 보여준다
    regen   REGENERATE 이미지를 rejected/로 옮기고 _prompt.json의 seed_offset을 올린다.
            그 다음 FLUX.py를 다시 돌리면 빠진 이미지만 새 시드로 생성된다
    build   PASS·REVISE 이미지를 최종 폴더로 복사하고 검수된 캡션을 같은 이름 .txt로 쓴다

검수 결과를 사람이 뒤집고 싶으면 0001_verify.json의 verdict·caption을 직접 고친 뒤 build 한다.

사용법:
    python finalize_dataset.py status dataset_cozy_lora
    python finalize_dataset.py regen dataset_cozy_lora --max-attempts 4
    python finalize_dataset.py build dataset_cozy_lora --out dataset_mmt_cozy
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

USABLE = ("PASS", "REVISE")


def load_items(work_dir):
    items = []
    for prompt_path in sorted(work_dir.glob("*_prompt.json")):
        item_id = prompt_path.name[: -len("_prompt.json")]
        image_path = work_dir / f"{item_id}.png"
        verify_path = work_dir / f"{item_id}_verify.json"
        prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
        record = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.exists() else None

        # 검수 뒤에 이미지나 장면 문장이 바뀌었으면 그 판정은 쓰지 않는다.
        if not image_path.exists():
            state = "NO_IMAGE"
        elif record is None:
            state = "UNVERIFIED"
        elif (
            record.get("scene") != prompt["scene"]
            or record.get("image_sha1") != hashlib.sha1(image_path.read_bytes()).hexdigest()
        ):
            state = "STALE"
        else:
            state = record["verdict"]

        items.append({
            "id": item_id,
            "state": state,
            "prompt": prompt,
            "record": record,
            "prompt_path": prompt_path,
            "image_path": image_path,
            "verify_path": verify_path,
        })
    return items


def attempts(item):
    return int(item["prompt"].get("seed_offset", 0)) + 1


def cmd_status(work_dir, args):
    items = load_items(work_dir)
    counts = Counter(item["state"] for item in items)
    print(f"{work_dir}: {len(items)}개")
    print("  " + ", ".join(f"{state} {n}" for state, n in sorted(counts.items())))
    for item in items:
        if item["state"] == "PASS":
            continue
        record = item["record"] or {}
        print(f"\n{item['id']} [{item['state']}] (시도 {attempts(item)}회)")
        print(f"  scene  : {item['prompt']['scene']}")
        if item["state"] == "REVISE":
            print(f"  revised: {record.get('revised_scene')}")
        for issue in record.get("issues") or []:
            print(f"  - {issue}")
        if record.get("note"):
            print(f"  note   : {record['note']}")


def cmd_regen(work_dir, args):
    rejected_dir = work_dir / "rejected"
    queued, gave_up = [], []
    for item in load_items(work_dir):
        if item["state"] != "REGENERATE":
            continue
        if attempts(item) >= args.max_attempts:
            gave_up.append(item["id"])
            continue

        # 버린 이미지와 판정은 지우지 않고 시드별로 남겨 둔다.
        offset = attempts(item) - 1
        rejected_dir.mkdir(exist_ok=True)
        shutil.move(item["image_path"], rejected_dir / f"{item['id']}_s{offset}.png")
        shutil.move(item["verify_path"], rejected_dir / f"{item['id']}_s{offset}_verify.json")

        item["prompt"]["seed_offset"] = offset + 1
        item["prompt_path"].write_text(
            json.dumps(item["prompt"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        queued.append(item["id"])

    print(f"재생성 대기: {len(queued)}개 {' '.join(queued)}")
    if gave_up:
        print(
            f"{args.max_attempts}회 시도 후에도 REGENERATE (최종 데이터셋에서 빠짐): {' '.join(gave_up)}\n"
            "  장면 문장을 고치거나 verify.json을 직접 확인해 판정을 정한다."
        )


def cmd_build(work_dir, args):
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    trigger = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))["trigger_word"]

    items = load_items(work_dir)

    # 다시 build 할 때 이번에 빠지는 이미지가 남아 있지 않게 이 작업 폴더 id의 파일만 지운다.
    for item in items:
        for suffix in (".png", ".txt"):
            (out_dir / f"{item['id']}{suffix}").unlink(missing_ok=True)

    selected, excluded = [], []
    for item in items:
        caption = (item["record"] or {}).get("caption") or ""
        if item["state"] not in USABLE:
            excluded.append((item["id"], item["state"]))
            continue
        if not caption.startswith(f"{trigger}, ") or "\n" in caption.strip():
            excluded.append((item["id"], f"캡션 형식 오류: {caption!r}"))
            continue

        shutil.copy2(item["image_path"], out_dir / f"{item['id']}.png")
        (out_dir / f"{item['id']}.txt").write_text(caption.strip() + "\n", encoding="utf-8")
        selected.append({
            "id": item["id"],
            "verdict": item["state"],
            "seed_offset": int(item["prompt"].get("seed_offset", 0)),
            "scene": item["prompt"]["scene"],
            "caption": caption.strip(),
        })

    report = {
        "work_dir": str(work_dir),
        "out_dir": str(out_dir),
        "trigger_word": trigger,
        "count": len(selected),
        "verdicts": dict(Counter(row["verdict"] for row in selected)),
        "excluded": [{"id": i, "reason": r} for i, r in excluded],
        "items": selected,
    }
    (work_dir / "final_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"최종 데이터셋: {out_dir}")
    print(f"  {len(selected)}/{len(items)}장  " + ", ".join(f"{v} {n}" for v, n in report["verdicts"].items()))
    for item_id, reason in excluded:
        print(f"  제외 {item_id}: {reason}")
    print(f"  기록: {work_dir / 'final_report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("status")
    p.add_argument("work_dir")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("regen")
    p.add_argument("work_dir")
    p.add_argument("--max-attempts", type=int, default=4, help="이미지당 생성 횟수 상한 (첫 생성 포함)")
    p.set_defaults(func=cmd_regen)

    p = sub.add_parser("build")
    p.add_argument("work_dir")
    p.add_argument("--out", required=True, help="학습용 폴더 (이미지 + 같은 이름 .txt만 들어간다)")
    p.set_defaults(func=cmd_build)

    args = parser.parse_args()
    args.func(Path(args.work_dir).resolve(), args)


if __name__ == "__main__":
    main()
