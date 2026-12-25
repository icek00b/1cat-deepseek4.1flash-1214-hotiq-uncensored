# DeepSeek-V4.1-Flash-1214 on 8× V100-PCIE (hot_iq, PP2×TP4)

This repository builds and runs **DeepSeek-V4.1-Flash-1214 (uncensored)** on eight
**Tesla V100-PCIE-32GB** cards. All 15,360 routed experts live in GPU memory: the busy
("hot") experts run at exact MXFP4 precision folded from an NVFP4 checkpoint, the rest are
read from compressed IQ2-class GGUF records. Decoding is accelerated by a DSpark FP8 draft
head (5 speculative tokens), the engine runs PP2×TP4 over PCIe peer-to-peer all-reduce.

The tree contains everything except compiled binaries and model weights:

- `vllm/` — the patched engine's full Python source (ready to overlay on your wheel);
- `patches/` — every lane patch as a reviewable diff;
- `engine/` — kernel sources (`v41k`, RB4 prefill, …), configs, extension sources;
- `model_package/` — the small non-weight model-package files (tier maps, templates, configs);
- `run/`, `tools/` — launchers, conversion tools, measurement scripts;
- `docs/`, `quality/`, `CHANGELOG.md`, `tools/README-1017-uplift.md` — the 1017 build's
  published measurement record.

Compiled artifacts (wheel, `.so` kernels, venv) are **not** included — you build your own, as
below. No host names or IP addresses appear in this file.

---

## 1. Hardware

Serving host (all eight cards drive the engine):

| Item | Specification |
|---|---|
| Motherboard | Supermicro X11SPL-F, BIOS 3.1 |
| CPU | 1 × Intel Xeon Gold 6230 @ 2.10 GHz (20 cores / 40 threads) |
| Memory | 4 × Samsung M393A4K40CB2-CTD 32 GB DDR4-2666 ECC + 2 × Intel NMA1XXD256GQS 256 GB Optane DIMMs (439 GiB visible) — the Optane pair is the cheap way to hold the Engram tables and the native-reading expert staging (~166 GB pinned) without filling the box with DDR4 |
| GPUs | 8 × Tesla V100-PCIE-32GB, 250 W limit, 1380 MHz max SM clock |
| PCIe | all 8 cards behind one Broadcom/LSI PEX880xx Gen4 switch; each link Gen3 ×4; every pair passes P2P read/write |
| Driver / CUDA | NVIDIA driver 580.173.02, CUDA 12.8 toolkit, PyTorch 2.10.0+cu128 |
| Storage | 1 TB NVMe (SK Hynix PC611) holds the ~520 GB model package; two 1 TB SATA SSDs (Samsung 870 EVO, 860 EVO) for OS/scratch |

Settings of the measured build: stock clocks, no overclocking, IOMMU passthrough/off on the
GPU path, ACS redirect cleared on the switch ports between GPUs (see step 6 of the build).

---

## 2. Model package — what to download

Assemble a package directory `PKG`:

```
PKG/
  gguf/          7 × …-GSQ-RCO-IQ2_XXS-Engram-Q3_K-0000N-of-00007.gguf   (232 GB)
  base/          config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja
  dspark/        DSpark FP8 drafter (7.4 GB): config.json + 3 safetensors + index
  engram/        Engram-IQ4_NL.gguf -> symlink to gguf shard 3
  experts-mxfp4/ 160 × L{00..39}-r{0..3}.bin + manifest.json   (279 GB)
  serve/         hot_iq-*.yaml.template files
  tier_maps/     slots1.json, slots2.json, slots3.json, native-slots1.json
```

Everything small (tier maps, templates, `manifest.json`, `base` configs, `dspark/config.json`)
ships in [`model_package/`](model_package/README.md) — copy those files into `PKG`. Only the
large weights are downloaded:

**GGUF shards (232 GB).** Hugging Face
[`AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF)
(rev `53ad6e0c5b74…` at the time of writing), the 7-shard
`DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K` set. Shard 3 carries the merged Engram
table; `PKG/engram/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` is a symlink to it.

**Base config / tokenizer / drafter.** From
[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
rev `8108c1f477ea…`: `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja` → `PKG/base/`; the three drafter shards
`model-00044/45/46-of-00048.safetensors` + `model.safetensors.index.json` → `PKG/dspark/`
(`dspark/config.json` ships in `model_package/`).

**NVFP4 checkpoint → MXFP4 expert packs (279 GB).** `PKG/experts-mxfp4/` holds one file per
(layer, TP rank) — 384 experts in expert-id order × 4,874,240 bytes — folded exactly from an
NVFP4 Flash-1214 checkpoint. Candidates published around the build date:
[`Xylolabs/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4`](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4)
(48 shards, ≈429 GB, MIT),
[`heabsy/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4`](https://huggingface.co/heabsy/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4),
[`canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4`](https://huggingface.co/canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4),
[`kyaky/DeepSeek-V4.1-Flash-1214-NVFP4`](https://huggingface.co/kyaky/DeepSeek-V4.1-Flash-1214-NVFP4).
The exact revision used for the measured packs was not recorded; any of these folds, and
`tools/conversion/build_packs.py` validates the copy before folding.

Build the packs (CPU-only; ≈750 GB free for source + output):

```bash
export LANE=/path/to/build        # must contain a models/ child; output lives inside LANE
python tools/conversion/build_packs.py \
  --weights   "$LANE/models/DeepSeek-V4.1-Flash-1214-NVFP4" \
  --verification-log "$LANE/logs/copy_weights.log" \
  --tally     "$LANE/tally.npz" \
  --output    "$LANE/packs/experts-mxfp4" \
  --workers   12
```

- the verification log must contain the line `ALL-VERIFIED 84` (see
  `harness/run/copy_weights.sh` for the hashing pattern);
- `--tally` is a `.npz` with `phases` (including `"teacher"`) and `counts` of shape
  `(len(phases), 40, 384)`;
- the builder emits v1 hot/cold split files (`L{layer}-r{rank}-{hot,cold}.bin`, manifest
  `nvfp4-8r-mxfp4-v1`); the engine reads both v1 and the v2 id-order layout shipped in
  `PKG/experts-mxfp4`.

**Tier maps.** `model_package/tier_maps/*.json` (format `nvfp4-8r-tier-map-v1`) name the hot
expert ids per layer and carry a sha256 digest per stage; the loader verifies count, ids and
digest and refuses a foreign map. Measured sets: `slots1` 6,203 hot experts,
`slots2` 5,936, `slots3` 5,650, `native-slots1` 6,292. The engine plans tiers itself from a
tally (`nvfp4_8r_tiers.py`); the shipped maps reproduce the measured configuration exactly.

---

## 3. Build and install

Prerequisites: `git`, `uv`, Python 3.12, CUDA 12.8 toolkit (`CUDA_HOME=/usr/local/cuda-12.8`),
gcc-14/g++-14, NVIDIA driver 580 branch, ≈40 GB disk and 24+ GiB RAM; the wheel build takes
1–3 h at `MAX_JOBS≈4–12`.

**1. Engine source.** Clone [`1CatAI/1Cat-vLLM`](https://github.com/1CatAI/1Cat-vLLM), check
out `899e9ed33` (#1277), apply Volta
[sPLIt](https://github.com/ProprietaryLegal/Volta-sPLIt-DeepSeek-V4.1-Flash-1017-8xV100-SXM2-PP2xTP4)'s
49-patch fork series (end tree `b0d692425297`), then production patches 0050–0059 in order.
The fork's `install.sh` automates clone → series → venv → wheel → `v41k` → check.

**2. Your venv.**

```bash
uv venv --python 3.12 /path/to/build/engine/venv
uv pip install --python /path/to/build/engine/venv/bin/python -r requirements/requirements-venv.txt
uv pip install --python /path/to/build/engine/venv/bin/python \
  'setuptools>=77.0.3,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9' 'patchelf>=0.19.1' \
  'cmake>=3.26.1' ninja packaging wheel build jinja2 regex
```

`requirements/requirements-venv.txt` pins 189 packages (torch 2.10.0+cu128, triton 3.6.0,
NCCL 2.27.5, flashinfer 0.6.11.post2, …). Do **not** install PyPI `triton-kernels`; the
engine uses its vendored `third_party/triton_kernels`.

**3. Build and install the wheel.**

```bash
export CUDA_HOME=/usr/local/cuda-12.8 CC=gcc-14 CXX=g++-14
export TORCH_CUDA_ARCH_LIST=7.0 CMAKE_CUDA_ARCHITECTURES=70 VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=12 NVCC_THREADS=1 VLLM_VERSION_OVERRIDE=1.5.2.dev1277+ds41v100.pp2tp4
cd /path/to/src-pp2
python -m build --wheel --no-isolation --outdir /path/to/wheel .
uv pip install --python "$PY" --no-deps --reinstall /path/to/wheel/*.whl
uv pip install --python "$PY" /path/to/wheel/*.whl
```

**4. Overlay this lane's engine edits.** The `vllm/` tree in this repository is the Python
source of the final patched engine (wheel + all lane edits + the four applied upstream PRs
#50843, #64897, #55954, #52645). Copy it over the installed package — it contains exactly the
files the measured lane runs:

```bash
rsync -a --exclude='*.orig' /path/to/repo/vllm/ "$SP/vllm/"
```

Six files carry the lane's own changes (`distributed/device_communicators/custom_all_reduce.py`,
`model_executor/layers/deepseek_v41_engram_io.py`,
`model_executor/layers/quantization/gguf_moe.py`, `model_executor/model_loader/gguf_loader.py`,
`model_executor/model_loader/gguf_adapters/deepseek_v41.py`,
`models/deepseek_v41/model.py`) plus nine new
`model_executor/layers/fused_moe/experts/nvfp4_8r_*.py` modules; the rest is upstream.
[`patches/`](patches/README.md) holds the same edits as reviewable diffs if you prefer to
apply them by hand.

**5. Build the extension kernels** (each into its own `build/` dir):

```bash
cd engine/src/benchmarks/deepseek_v41/v41k        && TORCH_CUDA_ARCH_LIST=7.0 python build.py   # -> build/v41k.so
cd ../v41idx                                      && TORCH_CUDA_ARCH_LIST=7.0 python build.py   # -> build/v41idx.so
cd ../v41pidx                                     && TORCH_CUDA_ARCH_LIST=7.0 python build.py   # -> build/v41pidx.so
cd ../v41prefmoe                                  && TORCH_CUDA_ARCH_LIST=7.0 python build.py   # -> v41prefmoe.so
```

`v41k` needs the engine's `csrc/` headers (`csrc/sm70_turbomind/...`) — run it inside the
full source checkout from step 1 and copy the built `.so` files to the paths
`run/env.sh` expects (`$LANE/engine/src/benchmarks/deepseek_v41/*/build/`).
`v41prefmoe.so` belongs next to `gguf_prefill_iq.py` in site-packages.

**RB4 prefill kernel** (`v41qpnrb4.so`, optional but measurably faster long prompts):

```bash
cd engine/kernels/prefill-rb4        # sources already in csrc/
CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES= TORCH_CUDA_ARCH_LIST=7.0 \
  python -I build_qpn_rb4.py
cp build/nvfp4_8r_qpn_rb.so "$SP/vllm/model_executor/layers/fused_moe/experts/v41qpnrb4.so"
```

`nvfp4_8r_qpn_rb.py` refuses a library whose sha256 does not match its `LIBRARY_SHA256` pin
(`1be0670e…`, the measured build); update the pin to your file's sha256, or set
`nvfp4_8r_prefill_rb: rb2` in the profile to skip RB4.

**6. PCIe all-reduce.** `custom_all_reduce.py` carries three gates:
`VLLM_CAR_P2P_MESH=1` (treats a TP group as fully connected when every pair has CUDA P2P —
needed on V100 PCIe, where NVML reports no NVLink), `VLLM_CAR_MAX_BYTES=81921` and
`VLLM_CAR_GRAPH_ONLY=1` (keep eager and >80 KiB all-reduces on NCCL). Requirements: every
pair passes `nvidia-smi topo -p2p r/w`, IOMMU passthrough or off (`dmesg | grep -i
'default domain'` must not say `Translated`), and ACS redirect cleared on the switch ports
between GPUs via `tools/pcie-allreduce/pex-acs-p2p.sh` (systemd unit included). Measured on a
related 4-GPU V100 group: decode 75.9 → 91.5 tok/s (+21%), prefill unchanged, bit-identical
to NCCL. Details: `tools/pcie-allreduce/RESULTS.md`.

---

## 4. Run

Lay out the run directory:

```
$LANE/
  engine/venv/     your venv (step 2)
  engine/src/      this repo's engine/src (benchmark + extension sources)
  run/             this repo's run/ (env.sh, run_serve.sh, serve_hot_iq_1214.sh)
```

Launch:

```bash
export LANE=/path/to/build
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NVFP4_OPTION=slots1 \
  bash "$LANE/run/serve_hot_iq_1214.sh" /path/to/PKG 1337
```

- `NVFP4_OPTION`: `slots1` (default of the measured lane), `slots2`, `slots3` (fast IQ
  prompt reading with 1/2/3 concurrent requests) or `native-slots1` (native prompt reading;
  slower prefill, reads compressed experts from pinned host RAM). The script defaults to
  `slots2` on port 8000 when the variables are unset.
- The launcher checks `PKG/experts-mxfp4/manifest.json`, the `PKG/serve/hot_iq-*.yaml.template`
  and `PKG/tier_maps/$OPT.json`, writes `$LANE/run/serve-hot_iq-1214.yaml` with your port and
  `host: 0.0.0.0`, then execs `run/run_serve.sh hot_iq_1214`.
- `run_serve.sh` refuses to start if ports 18042/18043 are busy or any GPU runs a compute
  app; it exports the full `VLLM_V41_*` lever set, `VLLM_WEIGHT_LOAD_MAX_SPLIT_SCOPE=0`,
  `V41_PP2_ASYNC=1`, the CAR/NCCL environment above, and `VLLM_V41_MULTI_SEQ=1` for ≥2 slots.
- Stop with `kill -TERM -- -$(cat "$LANE/run/state/hot_iq_1214.pid")`.
- Profile highlights (slots1): PP2×TP4, `max-model-len: 524288`, `max-num-seqs: 1`,
  `max-num-batched-tokens: 8192`, `kv-cache-memory-bytes: 268435456`,
  `gpu-memory-utilization: 0.96`, cudagraph sizes 1–6, prefix caching, chunked prefill,
  DSpark FP8 drafter with 5 speculative tokens, `thinking: true` by default.
  `nvfp4_8r_reserve_bytes` is per stage (`{'0': 4475584512, '20': 7383023616}` for slots1); a
  card with less free memory after the dense weights refuses to load and names the shortfall.
- On this host all eight cards hang off one PCIe switch in a single NUMA node, so
  `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` is correct here; adjust for your topology.
- `max-num-batched-tokens: 12288` fails boot (routing slots exceed the CUDA grid-y ceiling)
  and `10880` OOMs on a long prefill chunk; `8192` is the stable value.

---

## 5. What is measured

**1214 lane, live traffic** (log of the measured process, started 2026-12-21 03:20, sampled
2026-12-25): 3,403 speculative-decode windows, mean acceptance length 3.49, accepted decode
throughput p50 31.7 / p90 49.3 / max 116.6 tok/s under mixed traffic; prompt peak
52,158 tok/s; prefix-cache hit rate ≈80% over the run; the newest windows show acceptance
lengths up to 4.46 and 65 tok/s accepted.

**1017 build of the same method** (close-out, 2026-11-13; full tables in
`docs/measurements.md`): 117.7 tok/s general / 94.7 tok/s legal-style decode with one request
at a time, 176.2 tok/s with three concurrent requests (1.48×), code 143–175 tok/s over 1K–256K
prompts, first token 43.8 s after a 128K prompt and 86.7 s after 256K, 95.1 % next-token
agreement with the NVFP4 pack, snapshot-hit follow-up at 100K tokens 0.69 s instead of 31.0 s.
Quality of the fast IQ prompt-reading tiers is not established beyond that closeness test.

---

## 6. Harness note (OMP and others)

The engine-side JSON/tool-call robustness fixes are **implemented and applied** in this lane:
NaN-safe greedy argmax (#50843, #64897) and DSML tool-call recovery with schema-argument
handling (#55954, #52645). On the harness side, the OMP JSON fix is implemented as well —
see [`github.com/dakai/omp-harness-fix`](https://github.com/dakai/omp-harness-fix), a
validate-then-repair tool-input layer that pairs with these engine changes.

---

## 7. Notes and attribution

- The lane's patches, converters and documentation were largely written and tested with the
  assistance of the served model itself (DeepSeek-V4.1-Flash), under operator review; every
  measurement is from the operator's hardware.
- Weights keep their upstream licences (MIT for the 1214 checkpoint and NVFP4 packs; see
  `LICENSES/`, `NOTICE`, `LICENSE`, `CREDITS.md`).
- The 1017 build's README is preserved at `tools/README-1017-uplift.md`; `CHANGELOG.md`,
  `docs/`, `quality/`, `harness/` and most of `run/` are that build's published record, and
  some `run/`/`engine/configs/` files still carry 1017 model names.

| | |
|---|---|
| Volta Max uPLIft / Volta sPLIt, hot_iq method | Nick Mermiges, Esq. — PLI Labs (proprietarylegal.ai) |
| 1Cat-vLLM (#1277 merge, SM70 kernels) | 1CatAI |
| PCIe custom all-reduce, ACS fix | squibloads |
| QPN MoE kernel lineage | dnv2003/v100-skinny (MIT) |
| Engine | vLLM |
| Model | DeepSeek-V4.1-Flash-1214 (deepseek-ai) |
| Quantization tooling | NVIDIA ModelOpt; GSQ-RCO GGUF: ISTA-DASLab / AtomicChat; NVFP4 packs: Xylolabs and others; MXFP4-uncensored conversion: Infatoshi (Heretic, p-e-w) |

---

## 8. Repository layout

| Path | Contents |
|---|---|
| `README.md` | this file |
| `vllm/` | Python source of the patched engine (compiled ops removed; `.orig` backups kept) |
| `patches/` | unified diffs for every lane edit + the four applied upstream PRs; `patches/README.md` |
| `engine/` | `engine/src/` (benchmark + extension sources), `engine/kernels/prefill-rb4/` (RB4 kernel + build), `engine/patches/`, `engine/configs/`, `engine/README.md` |
| `model_package/` | small non-weight package files: `serve/`, `tier_maps/`, `experts-mxfp4/manifest.json`, `base/`, `dspark/config.json` |
| `requirements/` | `requirements-venv.txt` (venv pins) |
| `run/`, `engine/configs/` | launchers (`run_serve.sh`, `serve_hot_iq_1214.sh`, `env.sh`), profile templates |
| `tools/` | `conversion/` (`build_packs.py`, `pack_engram_mxfp4.py`, `accept_p1.py`), `pcie-allreduce/`, launcher copies |
| `third_party/` | `vllm-pcie-allreduce`, `triton_kernels` source copies |
| `AGENTS.md`, `REVERT.md` | operator notes; patch-revert instructions |
| `CHANGELOG.md`, `docs/`, `quality/`, `harness/`, `tools/README-1017-uplift.md` | the 1017 build's published record |

Not included: compiled wheel / venv / `.so` kernels, model weights, logs and caches.
