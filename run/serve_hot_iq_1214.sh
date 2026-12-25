#!/usr/bin/env bash
# serve_hot_iq_1214.sh PKG [PORT]: drop-in replacement of serve_hot_iq.sh for the DeepSeek-V4.1-Flash-1214 package.
# Identical logic; differences: profile serve-hot_iq-1214.yaml (no collision with production's serve-hot_iq.yaml),
# server name hot_iq_1214 (pid/log run/state/hot_iq_1214.*).
: "${LANE:?set LANE to the root directory of this build}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to the first board's four indices, then the second board's}"
set -euo pipefail
die() { echo "serve_hot_iq_1214: $*" >&2; exit 1; }
[ $# -ge 1 ] && [ $# -le 2 ] || die "usage: serve_hot_iq_1214.sh PKG [PORT]"
PKG=${1%/}
PORT=${2:-8000}
OPT=${NVFP4_OPTION:-slots2}
case "$PKG" in /*) ;; *) die "PKG must be an absolute path: $PKG" ;; esac
case "$PKG" in *'#'*|*$'\n'*) die "PKG must not contain '#' or a newline: $PKG" ;; esac
case "$PORT" in ''|*[!0-9]*) die "PORT must be a number: $PORT" ;; esac
case "$OPT" in
  slots1|slots2|slots3) READ=iq; SLOTS=${OPT#slots} ;;
  native-slots1) READ=native_staged; SLOTS=1 ;;
  *) die "NVFP4_OPTION must be slots1, slots2, slots3 or native-slots1: $OPT" ;;
esac
T="$PKG/serve/hot_iq-$OPT.yaml.template"
[ -f "$PKG/experts-mxfp4/manifest.json" ] || die "not a hot_iq package: $PKG/experts-mxfp4/manifest.json is missing"
[ -f "$T" ] && [ -f "$PKG/tier_maps/$OPT.json" ] || die "$T or $PKG/tier_maps/$OPT.json is missing"
grep -qx "  nvfp4_8r_prefill_warm: $READ" "$T" || die "$T has no line 'nvfp4_8r_prefill_warm: $READ'"
grep -qx "  nvfp4_8r_tier_map: \${PKG}/tier_maps/$OPT.json" "$T" || die "$T does not name tier_maps/$OPT.json"
grep -qx "max-num-seqs: $SLOTS" "$T" || die "$T is not the $SLOTS-slot profile"
for k in nvfp4_8r_group_plan nvfp4_8r_swiglu nvfp4_8r_prefill_swiglu nvfp4_8r_prefill_rb nvfp4_8r_iq_tail; do
  [ "$(grep -c "^  $k: " "$T")" = 1 ] || die "$T has no single $k line"
done
[ -f "$LANE/run/run_serve.sh" ] || die "$LANE/run/run_serve.sh is missing"
mkdir -p "$LANE/run/state"
PROFILE_PATH="$LANE/run/serve-hot_iq-1214.yaml"
sed -e "s#\${PKG}#$PKG#g" -e "s#^port: 8000\$#port: $PORT#" -e "s#^host: 127.0.0.1\$#host: 0.0.0.0#" "$T" > "$PROFILE_PATH"
# rb4 runs only with its v41qpnrb4.so beside nvfp4_8r_qpn_rb.py; fall back to rb2 (same
# output bits, slower second reads) when the library is absent
RBLIB="$LANE/engine/venv/lib/python3.12/site-packages/vllm/model_executor/layers/fused_moe/experts/v41qpnrb4.so"
if [ ! -f "$RBLIB" ]; then
  sed -i "s/^  nvfp4_8r_prefill_rb: rb4\$/  nvfp4_8r_prefill_rb: rb2/" "$PROFILE_PATH"
fi
# lane profile changes (templates come from the read-only package)
sed -i -e "s/^no-async-scheduling: true$/async-scheduling: true/" -e "s/^max-num-batched-tokens: 8192$/max-num-batched-tokens: 8192/" "$PROFILE_PATH"
if grep -q '\${PKG}' "$PROFILE_PATH"; then die "$PROFILE_PATH still holds \${PKG}"; fi
grep -qx "port: $PORT" "$PROFILE_PATH" || die "$PROFILE_PATH has no line 'port: $PORT'"
echo "serve_hot_iq_1214: option $OPT, $SLOTS slot(s), reading $READ"
PROFILE=serve-hot_iq-1214.yaml NVFP4_SLOTS=$SLOTS exec bash "$LANE/run/run_serve.sh" hot_iq_1214
