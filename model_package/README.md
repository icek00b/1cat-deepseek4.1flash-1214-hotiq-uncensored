# model_package

Small non-weight files of the model package the measured build served from.
The weights themselves (GGUF shards, expert packs, DSpark drafter) are not
distributed here; see "Model package" in the top-level README.md for the
download sources and how to rebuild the derived files.

| Path | What it is |
|---|---|
| `serve/hot_iq-*.yaml.template` | profile templates for `NVFP4_OPTION=slots1,slots2,slots3,native-slots1`; `${PKG}` is replaced by the launcher |
| `tier_maps/*.json` | hot/compressed expert ids per layer for each option; digests are checked by the engine at load |
| `experts-mxfp4/manifest.json` | layout of `experts-mxfp4/L{layer:02d}-r{rank}.bin` (384 experts x 4,874,240 bytes per rank file) |
| `base/config.json`, `tokenizer_config.json`, `chat_template.jinja` | model config and chat template (`tokenizer.json` comes with the DeepSeek-V4.1-Flash-1214 checkpoint/tokenizer) |
| `dspark/config.json` | 3-layer FP8 drafter config served with `quantization: fp8`, 5 speculative tokens |

To assemble a package directory `PKG` from downloads, copy these files into
the matching subdirectories and add the weight files. `serve_hot_iq_1214.sh`
expects `PKG/gguf`, `PKG/base`, `PKG/dspark`, `PKG/engram`, `PKG/experts-mxfp4`,
`PKG/serve` and `PKG/tier_maps`.
