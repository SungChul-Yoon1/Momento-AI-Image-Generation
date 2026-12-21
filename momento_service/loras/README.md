# Style LoRA weights

The trained LoRA weights are **not included** in this repository.

The service expects one folder per style, each containing `pytorch_lora_weights.safetensors`:

```
loras/
├── pstl/      # pastel       (trigger: mmt_pstl)
├── water/     # watercolor   (trigger: mmt_wtrc)
├── cozy/      # cozy         (trigger: mmt_cozy)
├── vintage/   # vintage      (trigger: mmt_vntg)
├── anime/     # animation    (trigger: mmt_anime)
└── josen/     # minhwa       (trigger: mmt_josn)
```

To use your own LoRA, add a folder here and register its trigger word and guidance in `config.STYLES`.
