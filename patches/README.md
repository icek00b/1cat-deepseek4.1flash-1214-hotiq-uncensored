# patches/

Engine patches for DeepSeek-V4.1-Flash-1214. Apply in the engine source root with `patch -p1`
(each file's header gives base/result sha256).

The engine is the Volta sPLIt fork's `1.5.2.dev1277+ds41v100.pp2tp4` wheel Python source (the
49-patch 1Cat-vLLM #1277 series plus production patches 0050-0059). This lane adds:

| Patch | Base | What it changes |
|---|---|---|
| `deepseek_v41_engram_io.patch` | wheel (Volta sPLIt engine file) | MXFP4 Engram 144-byte row reader |
| `gguf_loader.patch` | wheel | `nvfp4_8r_*` extra keys; drops routed-expert tensors and attaches the native expert layers |
| `gguf_moe.patch` | wheel | hands routed experts to the native path |
| `1214_deepseek_v41_engram_io.patch` | 1017-patched engine (wheel + `deepseek_v41_engram_io.patch`) | 1214: splits the merged `per_layer_token_embd.weight` IQ4_NL table into layers 1 and 14; adds `[engram-dbg]` prints |
| `1214_gguf_loader.patch` | 1017-patched engine (wheel + `gguf_loader.patch`) | 1214: sets `adapter.gguf_shard_paths = gguf_shard_paths(local)` |
| `1214_gguf_adapters_deepseek_v41.patch` | wheel | 1214 GGUF adapter: merged Engram table, VL router bias, shapes, Engram tensor names |
| `1214_models_deepseek_v41_model.patch` | wheel | 1214 model: `k_weight` initialised to ones, not empty |
| `car_custom_all_reduce.patch` | `vllm/distributed/device_communicators/custom_all_reduce.py.orig` (the 1Cat-vLLM upstream file, which this lane uses in place of the wheel's newer variant) | squibloads PCIe all-reduce gates (`VLLM_CAR_P2P_MESH`/`MAX_BYTES`/`GRAPH_ONLY`) + `verify_p2p` port-back |
| `pr_50843.diff`, `pr_64897.diff`, `pr_55954.diff`, `pr_52645.diff` | wheel | upstream vLLM PRs, **applied** in this lane (see `../REVERT.md` for the `.orig` backups) |

`v41_prefix_log.patch` and `v41_snapshot_hit.patch` are 1017-only records: they patch
`vllm/v1/core/sched/v41_multi_seq.py` and `models/deepseek_v41/slots.py`, which do not exist
in the 1214 engine, and none of their env switches are read by the 1214 code. The 1214
`run/run_serve.sh` still exports `VLLM_V41_PREFIX_LOG=1`/`VLLM_V41_SNAPSHOT_HIT=1` as inert
extras.

Verified application order on a fresh wheel build (result matches this repository's `vllm/`
tree byte-for-byte for every changed file):
1. `deepseek_v41_engram_io.patch`, `gguf_moe.patch`, `gguf_loader.patch` (wheel base)
2. `1214_gguf_adapters_deepseek_v41.patch`, `1214_models_deepseek_v41_model.patch` (wheel base)
3. `1214_deepseek_v41_engram_io.patch`, `1214_gguf_loader.patch` (after step 1)
4. `car_custom_all_reduce.patch` on the pre-CAR file: copy
   `vllm/distributed/device_communicators/custom_all_reduce.py.orig` (kept in this repo)
   over `custom_all_reduce.py`, then apply the patch

Simplest exact path: `rsync -a --exclude='*.orig' vllm/ "$SP/vllm/"` after installing the
wheel — the `vllm/` tree is the exact Python source of the measured engine. Six files carry
the lane's own changes (`distributed/device_communicators/custom_all_reduce.py`,
`model_executor/layers/deepseek_v41_engram_io.py`,
`model_executor/layers/quantization/gguf_moe.py`,
`model_executor/model_loader/gguf_loader.py`,
`model_executor/model_loader/gguf_adapters/deepseek_v41.py`,
`models/deepseek_v41/model.py`) plus nine new
`model_executor/layers/fused_moe/experts/nvfp4_8r_{native,tiers,group_plan,swiglu,iq_tail,qpn_rb,warm_prefill,tally_mix,stats}.py`;
the four upstream PR diffs touch `parser/abstract_parser.py`,
`tool_parsers/deepseekv32_tool_parser.py` (plus the v41/v4 tool parsers and `sampler.py`
through #55954/#64897), `v1/worker/gpu/sample/gumbel.py` and
`v1/worker/gpu/spec_decode/rejection_sampler_utils.py`.
