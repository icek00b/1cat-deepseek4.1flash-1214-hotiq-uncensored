# AGENTS.md — patched lane (DeepSeek-V4.1-Flash-1214, 8x V100-PCIE, PP2xTP4)

Read this before touching anything. The live production lane is the sibling directory
`/path/to/lane` (no `-patched`);
do not modify it. Everything below refers to the inner lane:

```
LANE=/path/to/lane
```

Note the nesting: `-patched` is a git repo that CONTAINS a full lane directory of the same
name. The inner tree is the real engine. Outer `engine/` is a partial duplicate — ignore it.

## Model package (read-only, outside this folder)
`/path/to/package` — GGUF IQ2_XXS + experts-mxfp4 packs + dspark
drafter + tier_maps. The launcher copies a template from `<PKG>/serve/*.yaml.template` and
generates `$LANE/run/serve-hot_iq-1214.yaml`. Never edit the package.

## How to launch (after production is stopped; precheck refuses otherwise)
```bash
LANE=$LANE CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NVFP4_OPTION=slots1 \
  bash $LANE/run/serve_hot_iq_1214.sh /path/to/package 1337
```
- `NVFP4_OPTION`: `slots1` (fast IQ prompt reading) or `native-slots1` (exact-NVFP4 prompt
  reading, ~2x slower prefill, needs ~180 GB pinned host RAM). `slots2/3` also exist.
- Precheck refuses if any GPU has a compute app or ports 18042/18043 have listeners.
- Log: `$LANE/run/state/hot_iq_1214.log`. Stop: `kill -TERM -- -$(cat $LANE/run/state/hot_iq_1214.pid)`.

## Changes made here (vs production lane) — all verified
1. **RB4 prefill kernel built and installed.**
   `engine/venv/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/experts/v41qpnrb4.so`
   built from `engine/kernels/prefill-rb4/` (source `skinny_moe_qpn_sm70.cu` must be sha
   31d6ea4f...; staged copy in `engine/kernels/prefill-rb4/csrc/`). `nvfp4_8r_qpn_rb.py`
   LIBRARY_SHA256 repinned to 1be0670ea96e3a4ce174d54a74cc74499384ac4f061d6d2decf4ed6d55a34248.
   RB4 = 4x8-row blocks per weight load in prompt reading; output bits identical to RB2,
   ~4.4 s faster per 215k-token prompt read. Decode unaffected.
2. **squibloads PCIe all-reduce patch applied** to
   `engine/venv/.../vllm/distributed/device_communicators/custom_all_reduce.py`
   (original kept as `custom_all_reduce.py.orig`). Adds VLLM_CAR_* env gates. Clone at
   `third_party/vllm-pcie-allreduce/`. Activation needs IOMMU off/pt AND ACS redirect
   cleared (`/usr/local/sbin/pex-acs-p2p.sh status` — host-level, NOT this folder).
   First boot (2026-12-21) logged `VLLM_CAR_P2P_MESH ... True` for both TP groups —
   all pairs have working P2P r/w, so CAR is live, not the NCCL fallback.
3. **Async PP on by default**: `run_serve.sh` sets `V41_PP2_ASYNC=${V41_PP2_ASYNC:-1}` →
   `VLLM_V41_ASYNC=1` (overlaps PP0/PP1 stages). Override with `V41_PP2_ASYNC=0`.
4. **CAR + NCCL env** exported in `run_serve.sh`: `VLLM_CAR_P2P_MESH=1
   VLLM_CAR_MAX_BYTES=81921 VLLM_CAR_GRAPH_ONLY=1 NCCL_P2P_LEVEL=SYS`.
5. **Profile seds in `serve_hot_iq_1214.sh`** (templates live in the read-only package):
   `no-async-scheduling: true` → `async-scheduling: true`; `max-num-batched-tokens:
   8192` → `8192` (no change: 12288 crashed boot with "routing slots exceed CUDA
   grid-y" — kernel ceiling 65535/TOP_K = 10922 at TOP_K 6; 10880 then OOM'd on a
   long-prompt prefill chunk at gpu-memory-utilization 0.96 — 532 MiB all-gather
   allocation failed on GPU 3. 8192 is the proven-stable value). Also `rb4→rb2`
   fallback now conditional on v41qpnrb4.so existing.
6. **Export-order bug fix** in `run_serve.sh`: PREFILL_FUSED_ATTN/MODE no longer re-exported
   after the absent-`.so` unset (kills the "Unknown vLLM environment variable" warnings).
7. **Triton kernels fixed**: a shadowing PyPI `triton-kernels` was installed then removed;
   vLLM's vendored `vllm/third_party/triton_kernels` (has matmul_ogs) now resolves and
   `mxfp4_utils` imports cleanly. Do NOT `pip install triton-kernels` here.

Originals of both edited launchers are kept as `.orig` beside them.

## Known host facts (measured 2026-12-19)
- 8x Tesla V100-PCIE-32GB (NOT SXM2/NVLink despite dir names), all behind one Broadcom
  PEX88096 switch, every GPU link Gen3 x4 (LnkCap x16). All pairs P2P w/r OK.
- IOMMU `Translated` (user plans BIOS change); ACS redirect still set on 66:00.0/66:08.0.
- 439 GiB RAM, swap 7.8G 100% full, 20 cores (2,5,16,21,39 offline). AMD GPU `g9-server`
  on 19:00.0 — ignore it (non-NVIDIA).
- engine version `v1.5.2.dev1277+ds41v100.pp2tp4`, torch 2.10.0+cu128, NCCL 2.27.5,
  CUDA 12.8 toolkit at /usr/local/cuda-12.8.

## Verification done (do not repeat blindly)
- `bash -n` both launchers; dry-run profile generation → YAML parses with
  `async-scheduling: true`, `max-num-batched-tokens: 8192`, `prefill_rb: rb4`.
- `nvfp4_8r_qpn_rb.load_library()` registers the op; car-patched module imports.
- First real boot 2026-12-21: succeeded after two fixes — (a) squibloads rewrite of
  `custom_all_reduce.py` had dropped the `verify_p2p` kwarg that `cuda_communicator.py`
  passes (ported back from production: import, `_group_p2p_verified`, signature, branch);
  (b) batch cap 12288→10880 above. Server then served requests: decode peaked 145 tok/s
  with DSpark spec-decode (acceptance 84%), prefill ~260 tok/s on a 2k prompt.
  A later long-prompt request OOM'd at cap 10880 (532 MiB all-gather, GPU 3, 0.96 mem
  util); cap reverted to 8192 and a 6.8k-token prompt re-verified OK.
