#!/usr/bin/env python3
"""Build experts-mxfp4/L{LL}-r{R}.bin (nvfp4-8r-mxfp4-v2-id-order) directly from an
MXFP4 safetensors checkpoint (E2M1 codes, one E8M0 scale per 32), skipping the NVFP4
intermediate. Codes and E8M0 scales pass through byte-exact; only the TP-rank split and
w2 padding of build_experts.py apply. Engram tables are NOT included (served separately).
CPU-only, streaming, parallel over layers.
   make_bins_mxfp4.py <src dir> <out dir> [layer list, default all 0..39]"""
import json, struct, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

EXPERT_BYTES = 4_874_240
RANK_ROWS = 576          # 2304 / 4
W2_SLICE = 288           # code bytes per rank row (2304 fp4 / 8)
W2_SCALE_SLICE = 18      # scale bytes per rank row (2304 / 32 / 4)
N_EXPERTS = 384
N_RANKS = 4

class Source:
    def __init__(self, root: Path):
        self.root = root
        self.index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
        self.headers = {}
    def tensor(self, name):
        shard = self.index[name]
        if shard not in self.headers:
            with open(self.root / shard, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]
                self.headers[shard] = (n + 8, json.loads(f.read(n)))
        base, header = self.headers[shard]
        info = header[name]
        begin, end = info['data_offsets']
        return (np.memmap(self.root / shard, np.uint8, 'r', offset=base + begin,
                          shape=(end - begin,)), str(info['dtype']), tuple(info['shape']))

# proj -> (out_rows, out_cols fp4, packed cols, packed cols/row, scales/row)
GEOM = {'w1': (2304, 5120, 2560), 'w3': (2304, 5120, 2560), 'w2': (5120, 2304, 1152)}

def projection(src, layer, expert, proj):
    prefix = f'layers.{layer}.ffn.experts.{expert}.{proj}'
    rows, cols, pc = GEOM[proj]
    code, ct, shape = src.tensor(prefix + '.weight')
    block, bt, bshape = src.tensor(prefix + '.scale')
    if ct not in ('U8', 'I8') or shape != (rows, pc):
        raise ValueError(f'bad codes {prefix}: {ct} {shape}')
    if bt != 'F8_E8M0' or bshape != (rows, cols // 32):
        raise ValueError(f'bad scale {prefix}: {bt} {bshape}')
    return code.reshape(shape), block.reshape(bshape)

def build_layer(args):
    src_dir, out_dir, layer = args
    src = Source(Path(src_dir))
    out = Path(out_dir)
    started = time.monotonic()
    handles = [open(out / f'L{layer:02d}-r{r}.bin', 'xb') for r in range(N_RANKS)]
    try:
        for expert in range(N_EXPERTS):
            t = {p: projection(src, layer, expert, p) for p in ('w1', 'w3', 'w2')}
            for rank, f in enumerate(handles):
                for p in ('w1', 'w3'):
                    c, s = t[p]
                    f.write(c[rank*RANK_ROWS:(rank+1)*RANK_ROWS].tobytes())
                    f.write(s[rank*RANK_ROWS:(rank+1)*RANK_ROWS].tobytes())
                c, s = t['w2']
                pk = np.zeros((5120, 320), np.uint8)
                ps = np.full((5120, 20), 127, np.uint8)
                pk[:, :W2_SLICE] = c[:, rank*W2_SLICE:(rank+1)*W2_SLICE]
                ps[:, :W2_SCALE_SLICE] = s[:, rank*W2_SCALE_SLICE:(rank+1)*W2_SCALE_SLICE]
                f.write(pk.tobytes()); f.write(ps.tobytes())
    finally:
        for f in handles:
            f.close()
    for r in range(N_RANKS):
        size = (out / f'L{layer:02d}-r{r}.bin').stat().st_size
        if size != N_EXPERTS * EXPERT_BYTES:
            raise ValueError(f'L{layer:02d}-r{r}.bin size {size}')
    print(f'layer {layer:02d} done ({time.monotonic()-started:.0f}s)', flush=True)

def main():
    src_dir, out_dir = sys.argv[1], sys.argv[2]
    layers = ([int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3
              else list(range(40)))
    jobs = [(src_dir, out_dir, l) for l in layers]
    with Pool(4) as pool:
        pool.map(build_layer, jobs)
    print('CONVERT_DONE')

if __name__ == '__main__':
    main()
