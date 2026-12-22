# 화풍 LoRA 가중치

학습된 LoRA 가중치는 이 저장소에 **포함하지 않습니다.**

서비스는 화풍별 폴더를 사용하며 각 폴더에는 `pytorch_lora_weights.safetensors`가 있어야 합니다.

```text
loras/
├── pstl/      # 파스텔 (트리거: mmt_pstl)
├── water/     # 수채화 (트리거: mmt_wtrc)
├── cozy/      # Cozy 화풍 (트리거: mmt_cozy)
├── vintage/   # 빈티지 (트리거: mmt_vntg)
├── anime/     # 애니메이션 (트리거: mmt_anime)
└── josen/     # 민화 (트리거: mmt_josn)
```

직접 학습한 LoRA를 사용하려면 이 경로에 폴더를 추가하고 `config.STYLES`에 트리거 단어와 guidance 값을 등록합니다.
