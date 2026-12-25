# REVERT.md — upstream vLLM patch backups

The four upstream vLLM patches (#50843, #64897, #55954, #52645) were applied to this lane's
engine; `.orig` backups beside each live file hold the pre-patch state. To revert in an
installed package:

```bash
SP=/path/to/lane/engine/venv/lib/python3.12/site-packages/vllm
for f in \
  v1/worker/gpu/sample/gumbel.py \
  v1/worker/gpu/spec_decode/rejection_sampler_utils.py \
  v1/worker/gpu/sample/sampler.py \
  tool_parsers/deepseekv41_tool_parser.py \
  tool_parsers/deepseekv4_tool_parser.py \
  parser/abstract_parser.py; do
  cp "$SP/$f.orig" "$SP/$f"
done
```

Then delete stale `__pycache__` under the touched dirs and restart the engine (`serve_hot_iq_1214.sh`).

Patches applied (diffs in `patches/`):
- #50843 — clamp argmax to vocab (`gumbel.py:233`, `rejection_sampler_utils.py:108,427`)
- #64897 — NaN→-inf torch fallback (`sampler.py` path; fork lacks `greedy_argmax.py`)
- #55954 — DSML START-tag recovery (`deepseekv41_tool_parser.py`, `deepseekv4_tool_parser.py`)
- #52645 — orphan-invoke + required-arg schema (`parser/abstract_parser.py`, tool parsers)
