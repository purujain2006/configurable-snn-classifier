"""Per-clip match between the trained model and HiAER-Spike's simpleSim.

Leif requires zero per-clip disagreements. Two models can both score 0.8333
on 288 clips and still disagree on forty of them.

Run the two steps in this order.

1. Prove the fast integer simulator IS simpleSim.

       python tools/match_simplesim.py --selftest

   Builds a small random network with rank1's layer types (conv, LIF, 2x2 avg
   pool, conv, LIF, 2x2 avg pool, linear, LIF), unrolls it into hs_api's
   axon and neuron dictionaries, runs the real hs_api simple_sim, and requires
   every membrane potential and every spike of every neuron at every timestep
   to equal IntegerSim's. Needs hs_api importable (poetry run, or --hs-path).

   Why not run rank1 itself through hs_api: it unrolls to ~260 million
   synapses, which hs_api holds as Python tuples and then copies twice.

2. Compare the checkpoint against IntegerSim, clip by clip.

       python tools/match_simplesim.py --ckpt rank1.pth --data-root DVS128 --tau 4

   --tau is required when the checkpoint trained a tau that is not a power of
   two. simpleSim's leak is `v // 2**leak`, a shift, so tau = 3 does not
   exist on the chip.

The PyTorch side is the same model with the chip's tau and the chip's leak
grid applied (hs_export.make_chip_faithful). Without --tau the trained model is
scored as-is too, so the cost of the tau change is visible.
"""
import argparse
import json
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Python puts this script's directory first on sys.path, and tools/ holds
# source clones of fxpmath, hs_api and connectome_utils. The fxpmath clone has
# an __init__.py at its top level, so it would shadow the installed fxpmath
# and fail on a circular import.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
sys.path.insert(0, ROOT)


# 1. selftest

VARIANTS = {
    "rank1": "conv, LIF, 2x2 avg pool, conv, LIF, 2x2 avg pool, linear, LIF",
    "bias": "the same, with a real bias on every layer (bias neurons). Behind a pool "
            "the bias exceeds one INT16 synapse and is split across bias neurons",
    "gap": "conv, LIF, global average pool, linear with bias, LIF",
    "maxpool": "conv, LIF, OR pool, conv, LIF, OR pool, linear, LIF",
    "bits": "rank1's shape reading 3-bit input: 3 axons per value, weights w, 2w, 4w",
    "signed": "rank1's shape with signed spikes and biases: two neurons per unit, "
              "with separate positive and negative thresholds",
    "signed_maxpool": "signed spikes through OR pools: one OR neuron per sign per window",
    "per_channel_tau": "rank1's shape with a different leak in every channel",
}


def _random_layers(rng, leak, small=False, variant="rank1"):
    """Small network of one of the layer types the tool deploys (VARIANTS).

    small=False uses INT16-sized weights, like a real export. small=True uses
    weights of a few units, so membranes land EXACTLY on thresholds and on
    multiples of 2**leak. Those are the cases where `>` versus `>=`, or floor
    versus truncation of a negative membrane, would show up. With large random
    weights they almost never occur and an off-by-one passes unnoticed.
    """
    import numpy as np

    def w(*shape, limit=None):
        if small:
            return rng.integers(-4, 7, size=shape).astype(np.int64)
        hi = 32767 if limit is None else limit
        return rng.integers(-int(hi * 0.8), hi + 1, size=shape).astype(np.int64)

    def th(n, scale):
        t = rng.integers(3, 9, size=n) if small else rng.integers(30000, 90000, size=n)
        return scale * t.astype(np.int64) + scale - 1

    def bias(n, scale):
        # in membrane units, so up to scale * INT16_MAX behind a pool
        lim = 6 if small else scale * 30000
        return rng.integers(-lim, lim + 1, size=n).astype(np.int64)

    def leaks(n):
        if variant == "per_channel_tau":
            return [int(x) for x in rng.integers(1, 4, size=n)]
        return leak

    orpool = {"kind": "orpool", "pool": 2, "scale": 1, "threshold": np.zeros(1, dtype=np.int64),
              "bias": None, "tau": None, "leak": 0, "memoryless": True}

    if variant in ("maxpool", "signed_maxpool"):
        sg = variant == "signed_maxpool"
        layers = [
            {"kind": "conv", "w": w(4, 2, 3, 3), "pool": 1, "scale": 1, "stride": (1, 1),
             "padding": (1, 1), "threshold": th(4, 1), "leak": leak, "signed": sg},
            dict(orpool, signed=sg),
            {"kind": "conv", "w": w(3, 4, 5, 5), "pool": 1, "scale": 1, "stride": (1, 1),
             "padding": (2, 2), "threshold": th(3, 1), "leak": leak, "signed": sg},
            dict(orpool, signed=sg),
            {"kind": "linear", "w": w(5, 3 * 2 * 2), "pool": 1, "scale": 1,
             "threshold": th(5, 1), "leak": leak, "signed": sg},
        ]
        if sg:
            for L in layers:
                if L["kind"] != "orpool":
                    L["threshold_neg"] = th(L["w"].shape[0], 1)
        return layers
    if variant == "gap":
        return [
            {"kind": "conv", "w": w(4, 2, 3, 3), "pool": 1, "scale": 1, "stride": (1, 1),
             "padding": (1, 1), "threshold": th(4, 1), "bias": bias(4, 1), "leak": leak},
            # GAP over the 8x8 map: a pool of 8, membrane 64x finer
            {"kind": "linear", "w": w(5, 4), "pool": 8, "scale": 64,
             "threshold": th(5, 64), "bias": bias(5, 64), "leak": leak},
        ]
    bits = 3 if variant == "bits" else 1
    first_limit = 32767 >> (bits - 1)
    layers = [
        {"kind": "conv", "w": w(4, 2, 3, 3, limit=first_limit), "pool": 1, "scale": 1,
         "stride": (1, 1), "padding": (1, 1), "threshold": th(4, 1), "leak": leaks(4),
         "input_bits": bits},
        {"kind": "conv", "w": w(3, 4, 5, 5), "pool": 2, "scale": 4, "stride": (1, 1),
         "padding": (2, 2), "threshold": th(3, 4), "leak": leaks(3)},
        {"kind": "linear", "w": w(5, 3 * 2 * 2), "pool": 2, "scale": 4,
         "threshold": th(5, 4), "leak": leaks(5)},
    ]
    if variant in ("bias", "signed"):
        for L in layers:
            L["bias"] = bias(L["w"].shape[0], L["scale"])
    if variant == "signed":
        for L in layers:
            L["signed"] = True
            L["threshold_neg"] = th(L["w"].shape[0], L["scale"])
    return layers


def selftest(args):
    import numpy as np
    import torch
    from snnsearch.hs_export import IntegerSim, unroll_to_hs_api, input_axons
    from hs_api.api import CRI_network

    in_shape, T, flush = (2, 8, 8), 10, 5
    all_ok = True
    names = list(VARIANTS)
    for variant, small, leak in [(v, sm, lk) for v in names
                                 for sm in (False, True) for lk in (1, 2, 3)]:
        rng = np.random.default_rng(10 * leak + small + 100 * names.index(variant))
        layers = _random_layers(rng, leak, small, variant)
        bits = layers[0].get("input_bits", 1)
        # hs_lif_neuron sets the noise shift to -17, which is zero noise on
        # every commit. See its docstring
        axons, conns, groups = unroll_to_hs_api(layers, in_shape)
        group_keys = [keys for layer_groups in groups for keys, _sign in layer_groups]
        all_keys = [k for keys in group_keys for k in keys]
        net = CRI_network(axons=axons, connections=conns, outputs=all_keys,
                          target="simpleSim")

        top = 2 ** bits - 1
        active = rng.random((T,) + in_shape) < 0.35
        levels = rng.integers(1, top + 1, size=(T,) + in_shape)
        frames = torch.from_numpy((active * levels).astype(np.float64))
        sim = IntegerSim(layers, in_shape, device="cpu")

        # IntegerSim's membranes and spikes at every step, in unroll's key order
        ref_V, ref_S = [], []
        for grps, _outputs in sim.steps(frames, flush):
            ref_V.append(torch.cat([v.reshape(-1) for v, _s in grps]).cpu().numpy().copy())
            ref_S.append(set(k for (v, s), keys in zip(grps, group_keys)
                             for j, k in enumerate(keys) if s.reshape(-1)[j] > 0))

        bad_steps = 0
        for t in range(T + flush):
            inputs = input_axons(frames[t], bits) if t < T else []
            pots, spk = net.step(inputs, membranePotential=True)
            by_key = {k: float(p) for k, p in pots}
            hs_V = np.array([by_key[k] for k in all_keys])
            hs_S = set(spk)
            if hs_S != ref_S[t] or not np.array_equal(hs_V, ref_V[t]):
                bad_steps += 1
                if bad_steps <= 3:
                    dv = np.flatnonzero(hs_V != ref_V[t])
                    print(f"  {variant} leak={leak} t={t}: spikes only in hs_api "
                          f"{sorted(hs_S - ref_S[t])[:5]}, only in IntegerSim "
                          f"{sorted(ref_S[t] - hs_S)[:5]}, {dv.size} membranes differ")
        ok = bad_steps == 0
        all_ok &= ok
        n_spikes = sum(len(s) for s in ref_S)
        n_bias = sum(1 for k in conns if k.startswith("BiasN"))
        neg = int(sum((v < 0).sum() for v in ref_V))
        print(f"{variant:15s} {'small' if small else 'INT16'} leak {leak}: "
              f"{len(all_keys):4d} neurons, {n_bias:3d} bias neurons, {n_spikes:5d} spikes, "
              f"{neg:5d} negative membranes, "
              f"{'IDENTICAL' if ok else f'{bad_steps} of {T + flush} steps differ'}")
    print("\nSELFTEST PASSED: IntegerSim reproduces hs_api simpleSim exactly"
          if all_ok else "\nSELFTEST FAILED")
    return 0 if all_ok else 1


# 2. per-clip comparison

def _clips(spec, args):
    """{split: [(frames uint8 (T, C, H, W), label), ...]} from a clips file or the dataset."""
    import torch
    splits = ["val", "test"] if args.split == "both" else [args.split]
    inp = spec["input"]
    if args.clips:
        saved = torch.load(args.clips, weights_only=False)
        meta = saved["meta"]
        if (meta["T"], meta["resize_to"]) != (inp.T, inp.resize_to):
            raise SystemExit(f"{args.clips} holds T={meta['T']} resize={meta['resize_to']}, "
                             f"the checkpoint wants T={inp.T} resize={inp.resize_to}")
        print(f"clips from {args.clips} ({meta})")
        out = {}
        for sp in splits:
            if sp not in saved["splits"]:
                raise SystemExit(f"{args.clips} has no {sp!r} split")
            fr, lab = saved["splits"][sp]
            out[sp] = list(zip(fr, lab.tolist()))
    else:
        from snnsearch.data.builtin import dvs128_gesture
        from snnsearch.data.loaders import build_dataloaders
        from snnsearch.encoders import build_encoder
        bundle = dvs128_gesture(args.data_root, T=inp.T)
        enc = build_encoder("passthrough", T=inp.T, resize_to=inp.resize_to or None)
        _tr, va, te = build_dataloaders(bundle, batch_size=16, encoder=enc, seed=args.seed,
                                        val_split=args.val_split)
        loaders = {"val": va, "test": te}
        out = {}
        for sp in splits:
            items = []
            for x, y, _ in loaders[sp]:
                items += list(zip(x.to(torch.uint8), y.tolist()))
            out[sp] = items
    if args.n:
        out = {sp: items[:args.n] for sp, items in out.items()}
    return out


def save_clips(clips, spec, args):
    import torch
    payload = {"meta": {"T": spec["input"].T, "resize_to": spec["input"].resize_to,
                        "val_split": args.val_split, "seed": args.seed},
               "splits": {sp: (torch.stack([f for f, _ in items]),
                               torch.tensor([y for _, y in items]))
                          for sp, items in clips.items()}}
    torch.save(payload, args.save_clips)
    mb = os.path.getsize(args.save_clips) / 1e6
    print(f"saved {', '.join(f'{len(v)} {k}' for k, v in clips.items())} clips "
          f"to {args.save_clips} ({mb:.0f} MB)")


def _torch_preds(net, items, device, flush, batch=16):
    import torch
    from snnsearch.train import forward_over_time
    preds = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            x = torch.stack([f for f, _ in items[i:i + batch]]).float().to(device)
            out = forward_over_time(net, x, flush_steps=flush)
            preds += out.argmax(1).cpu().tolist()
    return preds


COUNTER_WRAP = 2 ** 32           # the step counters are 32-bit words


def network_edges(axons, conns):
    """(names, source, target): every synapse as a pair of indices into names,
    axons first, then neurons."""
    import numpy as np
    names = list(axons) + list(conns)
    idx = {k: i for i, k in enumerate(names)}
    lists = ([(idx[k], syns) for k, syns in axons.items()]
             + [(idx[k], v[0]) for k, v in conns.items()])
    n_edges = sum(len(syns) for _, syns in lists)
    src = np.empty(n_edges, np.int64)
    dst = np.empty(n_edges, np.int64)
    pos = 0
    for i, syns in lists:
        m = len(syns)
        if m:
            src[pos:pos + m] = i
            dst[pos:pos + m] = [idx[syn[0]] for syn in syns]
            pos += m
    return names, src, dst


def undirected_csr(n, src, dst):
    """The graph METIS takes: (xadj, adjncy), every edge both ways, once, no
    self loops. Built with numpy: hs_bridge's convert_to_undirected checks and
    appends one edge at a time (`i not in adj[j]`, np.append), which would take
    days on rank 2's 28.85 million synapses."""
    import numpy as np
    a = np.concatenate([src, dst])
    b = np.concatenate([dst, src])
    keep = a != b
    key = np.unique(a[keep] * n + b[keep])
    a, b = key // n, key % n
    xadj = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(a, minlength=n), out=xadj[1:])
    return xadj, b


def metis_parts(n_cores, xadj, adjncy):
    """pymetis on the CSR graph, as hs_bridge's hierarchical_partition calls
    it (default objective: fewest edges cut)."""
    import numpy as np
    import pymetis
    _cuts, parts = pymetis.part_graph(n_cores, xadj=np.asarray(xadj, np.int32),
                                      adjncy=np.asarray(adjncy, np.int32))
    return parts


def placement_stats(names, src, dst, parts, n_axons, n_cores):
    """What a placement asks of each core: its neurons, the host axons it has
    to receive (an input feeds every core its targets are on), and the relays
    it receives (one per neuron on another core that has a target here). The
    last two share a core's 17-bit relay address range in v14's NoC compiler,
    which refuses a network that needs more; these counts are a lower bound on
    what it allocates, since it can split relays further (by weight)."""
    import numpy as np
    core = np.asarray(parts, np.int64)
    neurons = np.bincount(core[n_axons:], minlength=n_cores)
    from_axon = src < n_axons
    host = np.unique(src[from_axon] * n_cores + core[dst[from_axon]])
    host_in = np.bincount(host % n_cores, minlength=n_cores)
    s, d = src[~from_axon], dst[~from_axon]
    cross = core[s] != core[d]
    relay = np.unique(s[cross] * n_cores + core[d[cross]])
    relay_in = np.bincount(relay % n_cores, minlength=n_cores)
    return {"neurons": neurons.tolist(), "host_axons_in": host_in.tolist(),
            "relays_in": relay_in.tolist(), "synapses_cut": int(cross.sum()),
            "synapses_between_neurons": int(len(s))}


def place_on_cores(axons, conns, n_cores, parts_fn=None):
    """{axon or neuron name: core} for CRI_network's membership, from METIS,
    and the placement's statistics."""
    names, src, dst = network_edges(axons, conns)
    xadj, adjncy = undirected_csr(len(names), src, dst)
    parts = (parts_fn or metis_parts)(n_cores, xadj, adjncy)
    stats = placement_stats(names, src, dst, parts, len(axons), n_cores)
    return {k: int(p) for k, p in zip(names, parts)}, stats


def counter_costs(cycles, hbm):
    """Per-step clock cycles and HBM accesses from the counters step() returns
    after every step, and how they were read. On L6m they ran on across steps
    and clips, so a step costs its increase (mod 2**32); the clock counter
    decides, since it grows every step if it is cumulative, while HBM accesses
    can stand still on a step with no spikes. A clock counter that ever
    stands still or falls is read as each step's own count."""
    c = [int(x) for x in cycles]
    h = [int(x) for x in hbm]
    dc = [(b - a) % COUNTER_WRAP for a, b in zip(c, c[1:])]
    if dc and all(0 < x < COUNTER_WRAP // 2 for x in dc):
        dh = [(b - a) % COUNTER_WRAP for a, b in zip(h, h[1:])]
        return dc, dh, "cumulative"
    return c, h, "per step"


def input_packet(inputs, n_axons, core_id):
    """The bytes hs_bridge's input_user sends for one step (v14, reserve
    format), built with numpy. One start packet (byte 62 the core byte, byte
    63 = 1), then one 64-byte packet per 256 axons: bytes 0-31 the axons as
    one-hot bits, lowest axon in the lowest bit, byte 62 the core byte. The
    core byte is the core number shifted left by 3. Axons outside the packets
    are dropped, as input_user drops them.

    input_user builds the same bytes one at a time with list + [byte], which
    costs time quadratic in the packet length. With 16 cores a core's input
    range runs up to its highest relay address (up to 2**17), so that is about
    32k bytes a core a step and seconds a step; this takes milliseconds."""
    import numpy as np
    n_seg = max(-(-int(n_axons) // 256), 0)
    bits = np.zeros(n_seg * 256, dtype=np.uint8)
    idx = np.asarray(list(inputs), dtype=np.int64)
    bits[idx[(idx >= 0) & (idx < n_seg * 256)]] = 1
    pkt = np.zeros((n_seg + 1, 64), dtype=np.uint64)
    core_byte = int(core_id) << 3
    pkt[0, 62], pkt[0, 63] = core_byte, 1
    if n_seg:
        pkt[1:, :32] = np.packbits(bits.reshape(n_seg, 256), axis=1, bitorder="little")
        pkt[1:, 62] = core_byte
    return pkt.reshape(-1)


def _as_dump(pkt):
    """input_packet in the hex form input_user returns with simDump=True."""
    return ["".join(f"{int(b):02x}" for b in p[::-1]) for p in pkt.reshape(-1, 64)]


def rebind(name, old, new, *places):
    """Point every binding of function `old` under `name` at `new`: in
    `places` and in every loaded module. A module that did `from x import f`
    holds its own binding, which replacing x.f does not change. Returns the
    names of the modules (or objects) changed."""
    done = []
    for place in list(places) + list(sys.modules.values()):
        try:
            if place is not None and getattr(place, name, None) is old:
                setattr(place, name, new)
                done.append(getattr(place, "__name__", type(place).__name__))
        except Exception:               # a module that refuses getattr or setattr
            pass
    return done


def input_user_in_run_step(ctrl):
    """Whether the input_user hs_bridge's network.run_step calls is ctrl's.
    run_step looks it up in the hs_bridge.network module (it imported it by
    name). That module is only in sys.modules: `import hs_bridge.network`
    gives hs_bridge's network class, which the package's __init__ re-exports
    under the module's own name. None when that module is not loaded."""
    mod = sys.modules.get("hs_bridge.network")
    if mod is None or not hasattr(mod, "input_user"):
        return None
    return mod.input_user is getattr(ctrl, "input_user", None)


def use_fast_input_packets(ctrl, network=None):
    """Swap hs_bridge's input_user for one that sends input_packet's bytes,
    in fpga_controller and every loaded module that imported it by name:
    hs_bridge.network does, and its network.run_step calls it every step.
    `network` is one more place to swap it (a module or a namespace).
    First checks, against the installed input_user's own simDump output, that
    the bytes are identical for a few input sets; if they differ it keeps
    the original and says so. Returns True when swapped."""
    import numpy as np
    orig = getattr(ctrl, "input_user", None)
    if orig is None:
        return False
    if getattr(orig, "_fast", False):   # swapped already; catch any binding missed
        rebind("input_user", orig._orig, orig, network)
        return True
    rng = np.random.default_rng(0)
    try:
        # (axons, core, how many inputs): one past the last packet is dropped
        for n_axons, core_id, n_in in ((1, 0, 3), (256, 1, 90), (300, 3, 0),
                                       (1000, 15, 300), (2049, 7, 700)):
            ins = sorted(set(rng.integers(0, n_axons + 40, size=n_in).tolist()))
            want = orig(list(ins), n_axons, simDump=True, coreID=core_id)
            if list(want) != _as_dump(input_packet(ins, n_axons, core_id)):
                print("  hs_bridge's input packets differ from the fast copy; keeping "
                      "hs_bridge's input_user (slow with many cores)", flush=True)
                return False
    except Exception as exc:  # an input_user without simDump: keep it
        print(f"  could not check hs_bridge's input_user ({exc}); keeping it", flush=True)
        return False
    dma = ctrl.dmadump

    def input_user(inputs, numAxons, simDump=False, coreID=0, reserve=True, cont_flag=False):
        if simDump or cont_flag:
            return orig(inputs, numAxons, simDump=simDump, coreID=coreID,
                        reserve=reserve, cont_flag=cont_flag)
        inputs.sort()                       # input_user sorts its list in place too
        pkt = input_packet(inputs, numAxons, coreID)
        dma.dma_dump_write(pkt, len(pkt), 1, 0, 0, 0, dma.DmaMethodNormal)

    input_user._fast = True
    input_user._orig = orig
    ctrl.input_user = input_user
    rebind("input_user", orig, input_user, network)
    return True


def synapse_stream(rows, header, syn_base):
    """The bytes hs_bridge's create_synapses sends for 32-bit synapses, built
    with numpy: (one uint64 array, the spike-entry addresses it prints), or
    None when a row is not the plain form below, so the original runs.

    Each row is DATA_PER_ROW = 8 slots: (0, address, weight) a synapse,
    (1, address) a spike entry, (0, 0, 0) empty. A synapse is the 32-bit word
    address << 16 | weight (16-bit two's complement), a spike entry
    4 << 29 | address. A row goes out as the 29-byte write header, the 3-byte
    HBM row (1 << 23 | syn_base + row), then its 8 words big-endian, and the
    whole 64 bytes reversed. The original builds every word through
    np.binary_repr and string parsing, and a hex string it never uses, which
    cost about 100 us a synapse: three quarters of a 16-core load."""
    import numpy as np
    n = len(rows)
    if not n or len(header) != 29 or n - 1 + syn_base >= 1 << 23:
        return None
    flat = []
    for d in rows:
        if len(d) != 8:
            return None
        flat.extend(d)
    try:
        ops = np.fromiter((w[0] for w in flat), np.int64, len(flat))
        addr = np.fromiter((w[1] for w in flat), np.int64, len(flat))
        wt = np.fromiter((w[2] if w[0] == 0 else 0 for w in flat), np.int64, len(flat))
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    syn, spk = ops == 0, ops == 1
    if not (syn | spk).all():
        return None
    # past these the original's bit strings come out longer than their fields
    if ((addr[syn] < 0) | (addr[syn] >= 1 << 13) | (wt[syn] < -(1 << 15))
            | (wt[syn] >= 1 << 16)).any() or ((addr[spk] < 0) | (addr[spk] >= 1 << 17)).any():
        return None
    words = np.where(syn, (addr << 16) | (wt & 0xFFFF), (4 << 29) | addr).astype(np.uint64)
    out = np.empty((n, 64), np.uint64)
    out[:, :29] = np.asarray(header, np.uint64)
    row = (1 << 23) | (np.arange(n, dtype=np.int64) + syn_base)
    out[:, 29], out[:, 30], out[:, 31] = (row >> 16) & 255, (row >> 8) & 255, row & 255
    words = words.reshape(n, 8)
    for b, shift in enumerate((24, 16, 8, 0)):
        out[:, 32 + b::4] = (words >> np.uint64(shift)) & np.uint64(255)
    return out[:, ::-1].ravel(), [flat[i][1] for i in np.flatnonzero(spk).tolist()]


def use_fast_synapse_writes(compiler_module):
    """Swap hs_bridge's fpga_compiler.create_synapses (32-bit path, not
    simDump) for one that sends synapse_stream's bytes in the same 640-byte
    DMA writes. First runs both on a synthetic table (edge weights and
    addresses, spike entries, empty slots, rows spanning several writes) with
    a recorder in place of the module's dmadump, so the card is not touched,
    and swaps only if every write, length, argument and printed line matches.
    Returns True when swapped."""
    import contextlib
    import io
    import numpy as np
    cls = getattr(compiler_module, "fpga_compiler", None)
    orig = getattr(cls, "create_synapses", None)
    base = getattr(compiler_module, "SYN_BASE_ADDR", None)
    if orig is None or base is None:
        return False
    if getattr(orig, "_fast", False):
        return True

    def fast(self, simDump=False, syn_64bit=False):
        if simDump or syn_64bit:
            return orig(self, simDump, syn_64bit)
        got = synapse_stream(self.synapses, self.HBM_OP_RW_LIST, base)
        if got is None:
            return orig(self, simDump, syn_64bit)
        stream, spikes = got
        for a in spikes:
            print(a)                            # as the original does
        dd = compiler_module.dmadump
        for i in range(0, stream.size, 640):
            element = stream[i:i + 640]
            dd.dma_dump_write(element, len(element), 1, 0, 0, 0, dd.DmaMethodNormal)

    rng = np.random.default_rng(0)
    rows = []
    for r in range(23):                         # 23 rows: three writes, the last short
        row = []
        for s in range(8):
            pick = (r + s) % 5
            if pick == 0:
                row.append((0, 0, 0))
            elif pick == 1:
                row.append((1, int(rng.integers(0, 1 << 17))))
            else:
                row.append((0, int(rng.integers(0, 1 << 13)),
                            int(rng.integers(-(1 << 15), 1 << 16))))
        rows.append(row)
    rows[0] = [(0, 0, -(1 << 15)), (0, (1 << 13) - 1, (1 << 16) - 1), (1, (1 << 17) - 1),
               (0, np.int64(5), np.int64(-1)), (0, 0, 0), (1, 0), (0, 1, 1), (0, 0, 0)]
    inst = object.__new__(cls)
    inst.synapses = rows
    inst.HBM_OP_RW_LIST = [2, 5 << 3] + [0] * 27
    inst.HBM_OP_RW = "02" + "28" + 27 * "00"
    seen = []

    class Recorder:
        DmaMethodNormal = 0

        @staticmethod
        def dma_dump_write(data, n, *rest):
            arr = np.asarray(data)
            seen.append((arr.dtype.str, arr.tolist(), n, rest))
            return 0

    saved = compiler_module.dmadump
    compiler_module.dmadump = Recorder
    try:
        with contextlib.redirect_stdout(io.StringIO()) as said:
            orig(inst)
        want, want_said = list(seen), said.getvalue()
        seen.clear()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            fast(inst)
        same = seen == want and said.getvalue() == want_said and len(want) == 3
    except Exception as exc:
        print(f"  could not check hs_bridge's create_synapses ({exc}); keeping it", flush=True)
        return False
    finally:
        compiler_module.dmadump = saved
    if not same:
        print("  hs_bridge's synapse writes differ from the fast copy; keeping "
              "hs_bridge's create_synapses (slow)", flush=True)
        return False
    fast._fast = True
    cls.create_synapses = fast
    return True


def _whole_numbers(a):
    """a's values as int64 when every one is a Python or numpy integer (not
    a bool or a float, which the original's np.binary_repr treats otherwise),
    else None."""
    import numpy as np
    vals = a.ravel().tolist()
    if not all(type(v) is int or isinstance(v, np.integer) for v in vals):
        return None
    try:
        return np.array(vals, dtype=np.int64).reshape(a.shape)
    except OverflowError:
        return None


def pointer_stream(ptrs, header, row_base, syn_base, syn_64bit=False, len_bits=9,
                   addr_bits=23):
    """The array hs_bridge's create_axon_ptrs or create_neuron_ptrs passes to
    its one DMA write, built with numpy; or None when the table is not the
    plain form below, so the original runs.

    The table holds DATA_PER_ROW = 8 (start, end) pairs a row. Each pair is
    the 32-bit word length << 23 | (start + syn_base) with length = end -
    start (64-bit synapses: start * 2 and 2 * (end - start) + 1). A row goes
    out as the 29-byte write header, the 3-byte HBM row 1 << 23 | (row_base +
    row), then its 8 words big-endian in reverse slot order (np.fliplr), and
    the whole 64 bytes reversed. The original grows one list for the whole
    table with list + row, copying everything before it for every row:
    about 20 s a core at 2**14 rows (131,072 axons)."""
    import numpy as np
    a = np.asarray(ptrs)
    names = a.dtype.names
    if (a.ndim != 2 or a.shape[1] != 8 or a.shape[0] == 0 or len(header) != 29
            or not names or len(names) < 2 or len_bits + addr_bits != 32):
        return None
    n = a.shape[0]
    if n - 1 + row_base >= 1 << 23:
        return None
    s, e = _whole_numbers(a[names[0]]), _whole_numbers(a[names[1]])
    if s is None or e is None:
        return None
    start, length = (s * 2, 2 * (e - s) + 1) if syn_64bit else (s, e - s)
    addr = start + syn_base
    # past these the original's bit strings come out longer than their fields
    if ((length < 0) | (length >= 1 << len_bits) | (addr < 0) | (addr >= 1 << addr_bits)).any():
        return None
    words = ((length << addr_bits) | addr)[:, ::-1]
    out = np.empty((n, 64), np.int64)
    out[:, :29] = np.asarray(header, np.int64)
    row = (1 << 23) | (np.arange(n, dtype=np.int64) + row_base)
    out[:, 29], out[:, 30], out[:, 31] = (row >> 16) & 255, (row >> 8) & 255, row & 255
    for b, shift in enumerate((24, 16, 8, 0)):
        out[:, 32 + b::4] = (words >> shift) & 255
    # np.array of the original's list of Python ints: the platform's default int
    return out[:, ::-1].ravel().astype(np.array([0]).dtype)


def use_fast_pointer_writes(compiler_module):
    """Swap hs_bridge's fpga_compiler.create_axon_ptrs and create_neuron_ptrs
    (not simDump) for ones that send pointer_stream's bytes in the same single
    DMA write. First runs old and new on synthetic tables (edge lengths and
    addresses, numpy integers, 32- and 64-bit synapses) with a recorder in
    place of the module's dmadump, so the card is not touched, and swaps only
    if every write, length and argument matches. Returns True when swapped."""
    import numpy as np
    cls = getattr(compiler_module, "fpga_compiler", None)
    const = {k: getattr(compiler_module, k, None) for k in
             ("SYN_BASE_ADDR", "AXN_BASE_ADDR", "NRN_BASE_ADDR", "PTR_LEN_BITS", "PTR_ADDR_BITS")}
    if cls is None or any(v is None for v in const.values()):
        return False
    kinds = (("create_axon_ptrs", "axon_ptrs", const["AXN_BASE_ADDR"]),
             ("create_neuron_ptrs", "neuron_ptrs", const["NRN_BASE_ADDR"]))
    origs = {name: getattr(cls, name, None) for name, _a, _b in kinds}
    if any(o is None for o in origs.values()):
        return False
    if all(getattr(o, "_fast", False) for o in origs.values()):
        return True

    def make(name, attr, row_base):
        orig = origs[name]

        def fast(self, simDump=False, syn_64bit=False):
            if simDump:
                return orig(self, simDump, syn_64bit)
            stream = pointer_stream(getattr(self, attr), self.HBM_OP_RW_LIST, row_base,
                                    const["SYN_BASE_ADDR"], syn_64bit, const["PTR_LEN_BITS"],
                                    const["PTR_ADDR_BITS"])
            if stream is None:
                return orig(self, simDump, syn_64bit)
            dd = compiler_module.dmadump
            dd.dma_dump_write(stream, len(stream), 1, 0, 0, 0, dd.DmaMethodNormal)
        fast._fast, fast._orig = True, orig
        return fast
    fasts = {name: make(name, attr, base) for name, attr, base in kinds}

    def table(pairs):
        t = np.empty(len(pairs), dtype=np.dtype("object,object"))   # as hs_bridge builds it
        for i, p in enumerate(pairs):
            t[i] = p
        return t.reshape(-1, 8)

    rng = np.random.default_rng(0)
    top = (1 << const["PTR_ADDR_BITS"]) - 1 - const["SYN_BASE_ADDR"]
    longest = (1 << const["PTR_LEN_BITS"]) - 1
    both = [(int(s), int(s) + int(k)) for s, k in zip(rng.integers(0, 1 << 20, 13 * 8),
                                                     rng.integers(0, 256, 13 * 8))]
    both[:4] = [(0, 0), (np.int64(3), np.int64(9)), (5, 5 + 255), (7, 7)]
    only32 = list(both)
    only32[:3] = [(top, top), (top - longest, top), (0, longest)]
    inst = object.__new__(cls)
    inst.HBM_OP_RW_LIST = [2, 5 << 3] + [0] * 27
    inst.HBM_OP_RW = "02" + "28" + 27 * "00"
    seen = []

    class Recorder:
        DmaMethodNormal = 0

        @staticmethod
        def dma_dump_write(data, n, *rest):
            arr = np.asarray(data)
            seen.append((arr.dtype.str, arr.tolist(), n, rest))
            return 0

    saved = compiler_module.dmadump
    compiler_module.dmadump = Recorder
    same = True
    try:
        for pairs, wide in ((only32, False), (both, False), (both, True)):
            inst.axon_ptrs, inst.neuron_ptrs = table(pairs), table(pairs[::-1])
            for name, _attr, _base in kinds:
                seen.clear()
                origs[name](inst, False, wide)
                want = list(seen)
                seen.clear()
                fasts[name](inst, False, wide)
                same = same and seen == want and len(want) == 1
    except Exception as exc:
        print(f"  could not check hs_bridge's pointer tables ({exc}); keeping them", flush=True)
        return False
    finally:
        compiler_module.dmadump = saved
    if not same:
        print("  hs_bridge's pointer writes differ from the fast copy; keeping "
              "hs_bridge's create_axon_ptrs and create_neuron_ptrs (slow)", flush=True)
        return False
    for name, fast in fasts.items():
        setattr(cls, name, fast)
    return True


class _FastNetworkCopy:
    """Stands in for the `copy` module inside hs_api.api. CRI_network deep-
    copies the axons and connections dictionaries four times, walking every
    synapse tuple each time. For those two shapes ({key: [(target, weight,
    ...)]} and {key: ([...], model)}) this copies the dictionaries and lists
    and keeps the tuples, which hold only immutable keys and numbers, so
    deepcopy would return the same tuple objects anyway. Neuron models are
    still deep-copied, sharing one memo, as deepcopy does, so neurons that
    shared a model still share its copy. Anything else goes to deepcopy."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def deepcopy(self, x, memo=None):
        out = self._network_dict(x) if memo is None else None
        return self._real.deepcopy(x, memo) if out is None else out

    def _network_dict(self, x):
        if type(x) is not dict:
            return None
        memo, out = {}, {}
        for k, v in x.items():
            if type(v) is list:
                syn, model, is_conn = v, None, False
            elif type(v) is tuple and len(v) == 2 and type(v[0]) is list:
                (syn, model), is_conn = v, True
            else:
                return None
            if syn and type(syn[0]) is not tuple:
                return None
            out[k] = (list(syn), self._real.deepcopy(model, memo)) if is_conn else list(syn)
        return out


def use_fast_network_copies(api_module):
    """Give hs_api.api the copier above in place of the copy module. True
    when it is in place."""
    import copy
    real = getattr(api_module, "copy", None)
    if isinstance(real, _FastNetworkCopy):
        return True
    if real is not copy:
        return False
    api_module.copy = _FastNetworkCopy(copy)
    return True


def hbm_rows(weights, n_ng):
    """The HBM rows of one axon or neuron, as hs_bridge's map_to_hbm_fpga
    packs them, in one pass. Its loop scans every synapse once per row and
    gives each neuron-group column the next unplaced synapse in list order,
    so row r holds the r-th synapse of every column. Sorting the synapses by
    column first gives the same rows. Calls set_index(row, column) on every
    synapse, as the original does."""
    import numpy as np
    columns = {}
    for w in weights:
        columns.setdefault(w.get_postsynapticNeuron().get_coreTypeIdx() % n_ng, []).append(w)
    for r in range(max((len(c) for c in columns.values()), default=0)):
        row = [(0, 0, 0)] * n_ng
        for col, ws in columns.items():
            if r < len(ws):
                w = ws[r]
                entry = (0, np.floor(w.get_postsynapticNeuron().get_coreTypeIdx() / n_ng),
                         w.get_weight())
                w.set_index(r, col)
                if getattr(w, "rule", 0):
                    entry = tuple(entry) + (None, None, int(w.rule))
                row[col] = entry
        yield row


# the per-row rescan in map_to_hbm_fpga, from `while` to the line that fills
# empty columns, once for axons and once for neurons
_ROW_SCAN = (r"^(?P<ind>[ \t]*)while sum\(used_weights\) != 0:[^\n]*\n"
             r"(?:.*?\n)*?"
             r"[ \t]*row = \[r if r != 0 else \(0, 0, 0\) for r in row\][^\n]*\n")


class _FakeSyn:
    def __init__(self, post, weight, rule=0):
        self.post, self.weight, self.index = post, weight, None
        if rule:
            self.rule = rule

    def get_postsynapticNeuron(self):
        return self.post

    def get_weight(self):
        return self.weight

    def set_index(self, row, col):
        self.index = (row, col)


class _FakeNode:
    def __init__(self, idx):
        self.idx, self.syn = idx, []

    def get_coreTypeIdx(self):
        return self.idx

    def get_synapses(self):
        return self.syn


class _FakeConnectome:
    """What map_to_hbm_fpga reads from a connectome, for random networks."""

    def __init__(self, seed, n_ng):
        import random
        rng = random.Random(seed)
        self.cores = {}
        for core in range(rng.choice((1, 2, 3))):
            neurons = [_FakeNode(i) for i in range(rng.randrange(0, 5 * n_ng))]
            axons = {}
            for a in range(rng.randrange(0, 2 * n_ng)):
                axons[f"a{core}_{a}"] = _FakeNode(None)
            nodes = list(axons.values()) + neurons
            for node in nodes:
                if not neurons or rng.random() < 0.1:
                    continue                 # no synapses, padded rows
                # many synapses on few columns makes many rows, and weight 0
                # to group 0 looks like an empty slot to the spike check
                hot = rng.sample(neurons, min(len(neurons), rng.choice((1, 3, n_ng))))
                for _ in range(rng.randrange(1, 4 * n_ng)):
                    post = rng.choice(hot if rng.random() < 0.7 else neurons)
                    node.syn.append(_FakeSyn(post, rng.choice((0, 1, -1, 32767, -32768,
                                                               rng.randrange(-99, 99))),
                                             rule=rng.choice((0, 0, 0, 2))))
            self.cores[core] = (axons, [(f"n{core}_{n.idx}", n) for n in neurons])

    def get_cores_used(self):
        return list(self.cores)

    def get_core_axons(self, core):
        return self.cores[core][0]

    def get_class_ordered_list(self, core=None):
        return self.cores[core][1]

    def indexes(self):
        return [s.index for axons, neurons in self.cores.values()
                for node in list(axons.values()) + [n for _k, n in neurons] for s in node.syn]


def _same_hbm(a, b):
    import numpy as np
    if set(a) != set(b):
        return False
    for core in a:
        for x, y in zip(a[core], b[core]):
            x = x.tolist() if isinstance(x, np.ndarray) else x
            y = y.tolist() if isinstance(y, np.ndarray) else y
            if repr(x) != repr(y):
                return False
    return True


def use_fast_row_packing(compile_module):
    """Swap hs_bridge's compile_network.map_to_hbm_fpga for a copy whose two
    row-packing loops use hbm_rows. The copy is made from the installed
    function's own source, so every other line stays as installed, and only if
    each loop appears exactly as expected. Before swapping, old and new run on
    random connectomes (empty axons and neurons, crowded columns, plasticity
    rules, weight 0 to group 0) and must give the same tables and the same
    set_index on every synapse. Returns True when swapped."""
    import copy
    import inspect
    import re
    orig = getattr(compile_module, "map_to_hbm_fpga", None)
    n_ng = getattr(compile_module, "N_NG", None)
    if orig is None or n_ng is None:
        return False
    if getattr(orig, "_fast", False):
        return True
    try:
        src = inspect.getsource(orig)
    except (OSError, TypeError):
        return False
    pattern = re.compile(_ROW_SCAN, re.M)
    if len(pattern.findall(src)) != 2:
        return False
    src = pattern.sub(lambda m: f"{m['ind']}for row in _hbm_rows(weights, N_NG):\n", src)
    g = compile_module.__dict__
    g["_hbm_rows"] = hbm_rows
    local = {}
    exec(compile(src, inspect.getsourcefile(orig) or "<map_to_hbm_fpga>", "exec"), g, local)
    fast = local["map_to_hbm_fpga"]

    quiet_tqdm, g_tqdm = (lambda it, *a, **k: it), g.get("tqdm")
    g["tqdm"] = quiet_tqdm
    logger = logging.getLogger()
    level = logger.level
    logger.setLevel(logging.ERROR)           # the empty-axon warning, once per axon
    try:
        for seed in range(40):
            net = _FakeConnectome(seed, n_ng)
            twin = copy.deepcopy(net)
            if not _same_hbm(orig(net, 16), fast(twin, 16)) or net.indexes() != twin.indexes():
                return False
    finally:
        logger.setLevel(level)
        if g_tqdm is None:
            g.pop("tqdm", None)
        else:
            g["tqdm"] = g_tqdm
    fast._fast, fast._orig = True, orig
    rebind("map_to_hbm_fpga", orig, fast, compile_module)
    return True


def use_fast_load(quiet=False):
    """The load speedups, for a CRI_network build on the FPGA. Returns which
    are in place."""
    done = {}
    try:
        import hs_bridge.compile_network as compile_network
        done["row_packing"] = use_fast_row_packing(compile_network)
    except ImportError:
        done["row_packing"] = False
    try:
        import hs_bridge.FPGA_Execution.fpga_compiler as compiler
        done["synapse_writes"] = use_fast_synapse_writes(compiler)
        done["pointer_writes"] = use_fast_pointer_writes(compiler)
    except ImportError:
        done["synapse_writes"] = done["pointer_writes"] = False
    try:
        import hs_api.api as api
        done["network_copies"] = use_fast_network_copies(api)
    except ImportError:
        done["network_copies"] = False
    if not quiet and any(done.values()):
        print("  loading faster: "
              + ", ".join(n for n, ok in (("synapse writes built with numpy (byte-identical to "
                                           "hs_bridge's, checked just now)",
                                           done["synapse_writes"]),
                                          ("axon and neuron pointer tables built with numpy "
                                           "(same check)", done["pointer_writes"]),
                                          ("hs_api's four network copies made without "
                                           "walking every synapse", done["network_copies"]),
                                          ("HBM rows packed in one pass per axon and neuron "
                                           "(same tables, checked just now)",
                                           done["row_packing"]))
                          if ok), flush=True)
    return done


PCI_ADDR = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"


def adxdma_cards(dev="/dev", sys_class="/sys/class/adxdma"):
    """FPGA cards the ADXDMA driver holds on this host, as {card number: PCIe
    address or None}, from the /dev/adxdmaN files. The number is the one
    hs_bridge's DMA calls take; the address comes from sysfs, where the
    card's directory sits under its PCIe device."""
    import re
    try:
        names = os.listdir(dev)
    except OSError:
        return {}
    cards = {}
    for name in names:
        m = re.fullmatch(r"adxdma(\d+)", name)
        if not m:
            continue
        path = os.path.realpath(os.path.join(sys_class, name))
        addrs = [p for p in path.split("/") if re.fullmatch(PCI_ADDR, p)]
        cards[int(m.group(1))] = addrs[-1] if addrs else None
    return dict(sorted(cards.items()))


def card_files(card, dev="/dev"):
    """The device files of one card: adxdmaN and its channels (adxdmaNch0,
    adxdmaNhc0, adxdmaNui, adxdmaNw0), not adxdmaN0 and up."""
    import re
    try:
        names = os.listdir(dev)
    except OSError:
        return []
    return sorted(os.path.join(dev, n) for n in names
                  if re.fullmatch(rf"adxdma{int(card)}([a-z]\w*)?", n))


def card_check(card, dev="/dev", sys_class="/sys/class/adxdma"):
    """Whether an FPGA run may start on `card` (None = not given), before
    anything loads: (error, warning), each None or a message. An error: a host
    with several cards and no card named, a card with no /dev/adxdmaN, or no
    read/write permission on the card's own device file (ADXDMA_ACCESS_DENIED
    when it is opened). A warning: only a channel file is locked, which a run
    may never open."""
    cards = adxdma_cards(dev, sys_class)
    listing = ", ".join(f"{n} = {a or 'unknown PCIe address'}" for n, a in cards.items())
    if card is None and len(cards) > 1:
        return (f"this host has {len(cards)} FPGA cards ({listing}). hs_bridge would "
                f"use card 0, which may be someone else's; pass --card N for the "
                f"card you flashed"), None
    card = 0 if card is None else int(card)
    if cards and card not in cards:
        return f"--card {card}: there is no /dev/adxdma{card} (cards here: {listing})", None
    locked = [p for p in card_files(card, dev) if not os.access(p, os.R_OK | os.W_OK)]
    if not locked:
        return None, None
    try:
        import grp
        group = grp.getgrgid(os.getgid()).gr_name
    except (ImportError, KeyError):
        group = "<your group>"
    files = " ".join(locked)
    fix = (f"grant your group access to this card only:\n"
           f"  sudo chgrp {group} {files}\n  sudo chmod g+rw {files}")
    if os.path.join(dev, f"adxdma{card}") in locked:
        return f"no read/write permission on card {card}'s device files; {fix}", None
    return None, f"no read/write permission on {files}; if the run fails to open the card, {fix}"


def use_card(dd, card):
    """Point every DMA read and write at ADXDMA card `card`. hs_bridge passes
    card 0 in every call (dma_dump_write's 4th argument, dma_dump_read's 2nd,
    dma_dump's 5th), which on a host with several cards is whichever one the
    driver numbered first, not necessarily the one that was flashed. Wraps
    the dmadump module's functions, so every module that imported it follows
    (hs_bridge's own write check wraps on top of this and still applies)."""
    card = int(card)
    if getattr(dd, "_card", None) is not None:
        if dd._card != card:
            raise RuntimeError(f"DMA already pointed at card {dd._card}, not {card}")
        return
    for name, pos in (("dma_dump_write", 3), ("dma_dump_read", 1), ("dma_dump", 4)):
        fn = getattr(dd, name, None)
        if fn is None:
            continue

        def on_card(*a, _fn=fn, _pos=pos, **k):
            if "index" in k:
                k["index"] = card
            elif len(a) > _pos:
                a = a[:_pos] + (card,) + a[_pos + 1:]
            return _fn(*a, **k)
        setattr(dd, name, on_card)
    dd._card = card


# What hs_bridge reads back from the card, by the packet's header (bytes 62-63)
PACKET_KINDS = {(255, 255): "empty", (204, 204): "empty", (238, 238): "spikes",
                (205, 171): "done", (0xBA, 0xBA): "count", (0xBA, 0xCA): "count"}


class HostMeter:
    """Where the host's time goes during FPGA steps. Wraps the dmadump
    module's read and write (as use_card does, so every module that imported
    it follows) and fpga_controller.read_spikes, and counts: DMA reads and
    writes with their time, the packets the reads returned by kind (spike
    packets, empty polls while the card works, step-done and count packets),
    and the time spent decoding spike packets. Every hs_bridge DMA call opens
    the card and a DMA engine and closes them again, so the number of calls
    can matter more than the bytes."""

    def __init__(self, dd, ctrl=None):
        self.reset()
        for name, kind in (("dma_dump_read", "read"), ("dma_dump_write", "write")):
            fn = getattr(dd, name, None)
            if fn is not None:
                setattr(dd, name, self._timed(fn, kind))
        decode = getattr(ctrl, "read_spikes", None) if ctrl is not None else None
        if decode is not None:
            def read_spikes(*a, **k):
                t = time.perf_counter()
                try:
                    return decode(*a, **k)
                finally:
                    self.decode_s += time.perf_counter() - t
            ctrl.read_spikes = read_spikes

    def reset(self):
        from collections import Counter
        self.calls = {"read": 0, "write": 0}
        self.secs = {"read": 0.0, "write": 0.0}
        self.kinds = Counter()
        self.decode_s = 0.0
        self.input_s = 0.0

    def time_inputs(self, ctrl):
        """Also time input_user, wherever run_step finds it: building a
        step's input packets, without their DMA write (counted with the
        writes). Call it after use_fast_input_packets. True when timed."""
        fn = getattr(ctrl, "input_user", None)
        if fn is None or getattr(fn, "_metered", False):
            return False

        def input_user(*a, **k):
            t, w = time.perf_counter(), self.secs["write"]
            try:
                return fn(*a, **k)
            finally:
                self.input_s += time.perf_counter() - t - (self.secs["write"] - w)
        input_user._metered = True
        for attr in ("_fast", "_orig"):
            if hasattr(fn, attr):
                setattr(input_user, attr, getattr(fn, attr))
        ctrl.input_user = input_user
        rebind("input_user", fn, input_user)
        return True

    def _timed(self, fn, kind):
        def call(*a, **k):
            t = time.perf_counter()
            out = fn(*a, **k)
            self.secs[kind] += time.perf_counter() - t
            self.calls[kind] += 1
            if kind == "read":
                try:
                    data = out[1]
                    for i in range(len(data) // 64):
                        p = data[64 * i:64 * i + 64]
                        self.kinds[PACKET_KINDS.get((int(p[62]), int(p[63])), "other")] += 1
                except (TypeError, IndexError, ValueError):
                    pass
            return out
        return call

    def per_step(self, steps, step_s):
        """This clip's figures per step, and the time nothing here accounts for."""
        n = max(int(steps), 1)
        out = {"dma_reads": self.calls["read"] / n, "dma_read_s": self.secs["read"] / n,
               "dma_writes": self.calls["write"] / n, "dma_write_s": self.secs["write"] / n,
               "decode_s": self.decode_s / n, "input_s": self.input_s / n,
               "packets": {k: v / n for k, v in sorted(self.kinds.items())}}
        out["other_s"] = (step_s - out["dma_read_s"] - out["dma_write_s"] - out["decode_s"]
                          - out["input_s"])
        return out


def load_split(meter, load_s):
    """How CRI_network's load divided: DMA writes and reads to the card, and
    the rest, which is hs_api and hs_bridge building the network in Python."""
    w, r = meter.calls["write"], meter.calls["read"]
    ws, rs = meter.secs["write"], meter.secs["read"]
    return {"dma_writes": w, "dma_write_s": ws, "dma_reads": r, "dma_read_s": rs,
            "python_s": load_s - ws - rs}


def load_line(h):
    each = 1000 * h["dma_write_s"] / h["dma_writes"] if h["dma_writes"] else 0.0
    return (f"    load: {h['dma_writes']:,} DMA writes {h['dma_write_s'] / 60:.1f} min "
            f"({each:.2f} ms each), {h['dma_reads']:,} reads {h['dma_read_s'] / 60:.1f} min; "
            f"hs_api and hs_bridge building it in Python {h['python_s'] / 60:.1f} min")


def host_line(h):
    """One line: where a step's host time went."""
    reads = h["dma_reads"]
    each = 1000 * h["dma_read_s"] / reads if reads else 0.0
    kinds = ", ".join(f"{v:,.0f} {k}" for k, v in h["packets"].items())
    return (f"    host per step: {reads:,.0f} DMA reads {h['dma_read_s']:.2f}s "
            f"({each:.2f} ms each; {kinds}), {h['dma_writes']:,.0f} writes "
            f"{h['dma_write_s']:.2f}s, input packets {h.get('input_s', 0.0):.2f}s, "
            f"spike decoding {h['decode_s']:.2f}s, rest {h['other_s']:.2f}s")


def _real_simplesim(layers, in_shape, items, flush, target="simpleSim", core=0, cores=1,
                    membership=None, parts_fn=None, save_membership=None, card=None):
    """Run clips through hs_api on the full network: its own simple_sim, or
    with target "CRI" the FPGA itself (on a host with hs_bridge and a flashed
    bitstream), on one core or, with cores > 1, across that many cores of the
    v14 bitstream, placed by METIS unless a membership is given.

    Slow and memory-hungry by construction: hs_api stores every synapse as a
    Python object. Measured on a smaller net it costs ~600 bytes and ~50 us
    per synapse to build, so rank1 (239M synapses) needs on the order of
    150 GB of RAM and a few hours before the first clip runs.

    Returns (results, info). results is [(pred, per-step output rows, clock
    cycles per step or None, HBM accesses per step or None)]. On the FPGA,
    step() returns (spikes, clock cycles, HBM accesses); with several cores
    the cycles are the slowest core's and the accesses the sum over cores.
    Every core in use is cleared between clips with fpga_controller.clear, as
    hs_api's own hardware tests do. info holds wall-clock times (Leif's list:
    before loading, loading, every step, the stepping of every clip), the
    placement and its statistics, and how the counters were read.
    """
    import torch
    from collections import Counter
    from snnsearch.hs_export import unroll_to_hs_api, input_axons
    from hs_api.api import CRI_network

    info = {"cores": cores, "card": card}
    if target == "CRI" and card is not None:
        import hs_bridge.wrapped_dmadump.dmadump as dd
        use_card(dd, card)
        pci = adxdma_cards().get(int(card))
        print(f"  FPGA card {card}" + (f" ({pci})" if pci else "")
              + ": every DMA read and write goes to it", flush=True)
    t0 = time.time()
    print(f"hs_api {target}: unrolling the network into hs_api dictionaries", flush=True)
    axons, conns, groups = unroll_to_hs_api(layers, in_shape)
    n_syn = sum(len(v) for v in axons.values()) + sum(len(v[0]) for v in conns.values())
    info["unroll_s"] = time.time() - t0
    print(f"  {len(axons)} axons, {len(conns)} neurons, {n_syn:,} synapses "
          f"({info['unroll_s'] / 60:.1f} min)", flush=True)
    # output units: positive neurons, and negative ones for signed output
    out_groups = groups[-1]
    out_keys = [k for keys, _sign in out_groups for k in keys]
    n_cls = len(out_groups[0][0])
    n_neurons = len(conns)

    extra = {}
    if target == "CRI" and cores > 1:
        t1 = time.time()
        if membership is None:
            membership, stats = place_on_cores(axons, conns, cores, parts_fn)
            if save_membership:         # now, so a run that dies later still leaves it
                with open(save_membership, "w") as fh:
                    json.dump(membership, fh)
                print(f"  wrote the placement to {save_membership} "
                      f"(reuse it with --membership)", flush=True)
        else:
            names, src, dst = network_edges(axons, conns)
            stats = placement_stats(names, src, dst, [membership[k] for k in names],
                                    len(axons), cores)
        info["partition_s"] = time.time() - t1
        info["membership"] = membership
        info["placement"] = stats
        budget = 2 ** 17
        print(f"  placed on {cores} cores ({info['partition_s']:.0f}s); "
              f"{stats['synapses_cut']:,} of {stats['synapses_between_neurons']:,} "
              f"neuron-to-neuron synapses cross cores", flush=True)
        print("  core  neurons  host axons in  relays in  (relay address budget "
              f"{budget:,} a core)", flush=True)
        for c in range(cores):
            print(f"  {c:4d}  {stats['neurons'][c]:7,}  {stats['host_axons_in'][c]:13,}  "
                  f"{stats['relays_in'][c]:9,}", flush=True)
        extra = {"membership": membership, "n_cores": cores}
    elif target == "CRI":
        extra = {"coreID": core}

    meter = None
    if target == "CRI":
        info["fast_load"] = use_fast_load()
        # from before the load, so the load's DMA traffic is measured too
        from hs_bridge.FPGA_Execution import fpga_controller
        try:
            import hs_bridge.wrapped_dmadump.dmadump as dd
            meter = HostMeter(dd, fpga_controller)
        except ImportError:
            pass
    t1 = time.time()
    try:
        net = CRI_network(axons=axons, connections=conns, outputs=out_keys, target=target,
                          **extra)
    except TypeError as exc:
        # an hs_api without the coreID argument runs on core 0
        if extra != {"coreID": 0} or "coreID" not in str(exc):
            raise
        net = CRI_network(axons=axons, connections=conns, outputs=out_keys, target=target)
    del axons, conns
    info["load_s"] = time.time() - t1
    print(f"  CRI_network built ({info['load_s'] / 60:.1f} min to load, "
          f"{(time.time() - t0) / 60:.1f} min in all)", flush=True)
    if meter is not None:
        info["load_host"] = load_split(meter, info["load_s"])
        print(load_line(info["load_host"]), flush=True)
    clear = None
    if target == "CRI":
        swapped = use_fast_input_packets(fpga_controller)
        reached = input_user_in_run_step(fpga_controller)
        info["fast_input_packets"] = swapped and reached is not False
        if info["fast_input_packets"]:
            print("  input packets built with numpy (byte-identical to hs_bridge's "
                  "input_user, checked just now; network.run_step calls them)", flush=True)
        elif swapped:
            print("  WARNING: numpy input packets are in fpga_controller, but "
                  "hs_bridge.network's run_step still calls hs_bridge's input_user", flush=True)
        if meter is not None:
            meter.time_inputs(fpga_controller)
        # padding to whole groups of 32 per neuron model adds neurons; clear
        # them too, on every core in use, under the core's physical number
        try:
            entries = [n for n in net.connectome.connectomeDict.values()
                       if n.get_neuron_type() == "neuron"]
            if cores > 1:
                per_core = Counter(n.get_core() for n in entries)
            else:
                per_core = {core: len(entries)}
        except AttributeError:
            per_core = {c: n_neurons for c in (range(cores) if cores > 1 else [core])}
        physical = getattr(getattr(net, "CRI", None), "core_target", None) or {}
        to_clear = [(int(n), physical.get(c, c)) for c, n in sorted(per_core.items())]
        info["cleared"] = to_clear

        def clear():
            for n, c in to_clear:
                fpga_controller.clear(n, False, c)

    pos = {k: (i, sign) for keys, sign in out_groups for i, k in enumerate(keys)}
    bits = layers[0].get("input_bits", 1)
    results = []
    info.update(clear_s=[], step_s=[], clip_s=[], counter_mode=None, host_per_step=[])
    for ci, (frames, _label) in enumerate(items):
        t1 = time.time()
        # fresh membranes per clip, as Christopher's DVS example clears the FPGA
        if clear is not None:
            clear()
        else:
            net.simpleSim.initialize_sim_vars(net.simpleSim.numNeurons)
        info["clear_s"].append(time.time() - t1)
        if meter is not None:
            meter.reset()                       # the steps only, not the clear
        counts = [0] * n_cls
        per_step, cycles, hbm = [], [], []
        t2 = time.time()
        for t in range(frames.shape[0] + flush):
            inputs = input_axons(frames[t], bits) if t < frames.shape[0] else []
            row = [0] * n_cls
            ts = time.time()
            out = net.step(inputs)
            info["step_s"].append(time.time() - ts)
            if isinstance(out, tuple):          # the FPGA: (spikes, clock cycles, HBM accesses)
                out, cyc, acc = out[0], out[1], out[2]
                cycles.append(cyc)
                hbm.append(acc)
            for k in out:
                i, sign = pos[k]
                row[i] += sign
                counts[i] += sign
            per_step.append(row)
        info["clip_s"].append(time.time() - t2)
        pred = int(torch.tensor(counts).argmax().item())
        cyc_step = hbm_step = None
        if cycles:
            dc, dh, mode = counter_costs(cycles, hbm)
            info["counter_mode"] = mode
            cyc_step = sum(dc) / len(dc)
            hbm_step = sum(dh) / len(dh)
        results.append((pred, per_step, cyc_step, hbm_step))
        steps = info["step_s"][-len(per_step):]
        print(f"  clip {ci}: predicted {pred} ({time.time() - t1:.1f}s: clear "
              f"{info['clear_s'][-1]:.1f}s, {len(steps)} steps of "
              f"{sum(steps) / max(len(steps), 1):.2f}s"
              + (f"; {cyc_step:.0f} clock cycles and {hbm_step:.0f} HBM accesses a step"
                 if cyc_step is not None else "") + ")", flush=True)
        if meter is not None:
            host = meter.per_step(len(steps), sum(steps) / max(len(steps), 1))
            info["host_per_step"].append(host)
            print(host_line(host), flush=True)
    return results, info


def _per_layer_torch(net, frames, device, flush):
    """Spike count per spiking layer per timestep, for one clip."""
    import torch
    from snnsearch.neuron import HardwareLIFNode
    from spikingjelly.activation_based import functional
    nodes = [m for m in net.conv_fc if isinstance(m, HardwareLIFNode)]
    rec = [[] for _ in nodes]
    hooks = [n.register_forward_hook(lambda m, i, o, k=k: rec[k].append(int(o.sum().item())))
             for k, n in enumerate(nodes)]
    T = frames.shape[0]
    with torch.no_grad():
        for t in range(T + flush):
            x = frames[t] if t < T else torch.zeros_like(frames[0])
            net(x.unsqueeze(0).to(device))
    functional.reset_net(net)
    for h in hooks:
        h.remove()
    return rec


def compare(args):
    import torch
    from snnsearch.hs_export import (load_deployed, integer_layers, IntegerSim,
                                     make_chip_faithful, as_if_neurons)
    from snnsearch.train import hardware_flush_steps

    # TF32 convolutions round the membrane to ~3 significant digits, which is
    # coarser than the INT16 grid. Off, so the model is scored on the grid.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    net, spec, ckpt = load_deployed(args.ckpt, device)
    flush = hardware_flush_steps(net)
    trained = integer_layers(net)
    print(f"checkpoint: {args.ckpt}")
    print(f"trained tau per layer: {[L['tau'] for L in trained]}, flush steps {flush}")
    for i, L in enumerate(trained):
        print(f"  layer {i}: {L['kind']:6s} w{tuple(L['w'].shape)} pool {L['pool']} "
              f"scale {L['scale']} threshold {L['threshold'].min()}..{L['threshold'].max()}")

    bad_tau = [L["tau"] for L in trained if L["leak"] is None]
    if args.if_neurons:
        bad_tau = []                       # IF neurons have no leak, so no tau to fit
    if bad_tau and args.tau is None:
        raise SystemExit(
            f"\nThe checkpoint trained tau {sorted(set(bad_tau))}, and simpleSim's "
            f"leak is a shift (v // 2**leak), so those values do not exist on the "
            f"chip. Rerun with --tau 2 or --tau 4.")

    clips = _clips(spec, args)
    splits = list(clips)
    if args.save_clips:
        save_clips(clips, spec, args)
    report = {"ckpt": args.ckpt, "tau": args.tau, "trained_tau": [L["tau"] for L in trained],
              "if_neurons": bool(args.if_neurons), "flush_steps": flush, "splits": {}}

    if bad_tau or args.tau is not None:
        # the trained model as-is, so the cost of changing tau is on record
        for split in splits:
            p = _torch_preds(net, clips[split], device, flush)
            y = [lab for _, lab in clips[split]]
            acc = sum(a == b for a, b in zip(p, y)) / len(y)
            print(f"\n[{split}] trained model, tau {report['trained_tau']}: {acc:.4f} on {len(y)} clips")
            report["splits"].setdefault(split, {})["trained_model_acc"] = acc

    make_chip_faithful(net, args.tau)
    layers = integer_layers(net)
    if args.if_neurons:
        layers = as_if_neurons(layers)
        print("\ndeploying every leaking layer as IF neurons (no leak); SpikingJelly below "
              "is still the trained LIF model, so its disagreements measure what the leak "
              "was worth")
    sim = IntegerSim(layers, (spec["input"].C, spec["input"].resize_to, spec["input"].resize_to),
                     device=device)

    for split in splits:
        t0 = time.time()
        p_torch = _torch_preds(net, clips[split], device, flush)
        labels = [lab for _, lab in clips[split]]
        frames = [f.float() for f, _ in clips[split]]
        p_sim, sim_steps = [], []
        for f in frames:
            counts, rec = sim.run(f, flush, record_output=True)
            p_sim.append(int(counts.argmax().item()))
            sim_steps.append(rec)
        dis = [i for i, (a, b) in enumerate(zip(p_torch, p_sim)) if a != b]
        acc_t = sum(a == b for a, b in zip(p_torch, labels)) / len(labels)
        acc_s = sum(a == b for a, b in zip(p_sim, labels)) / len(labels)
        print(f"\n[{split}] {len(labels)} clips, tau {[L['tau'] for L in layers]}, "
              f"{time.time() - t0:.0f}s")
        print(f"  SpikingJelly (chip-faithful)  accuracy {acc_t:.4f}")
        print(f"  simpleSim (IntegerSim)        accuracy {acc_s:.4f}")
        print(f"  per-clip disagreements        {len(dis)}"
              + (f"  clips {dis[:20]}" if dis else "  PERFECT MATCH"))
        print(f"  largest |membrane|            {sim.max_abs_membrane:.0f} "
              f"(simpleSim's 32-bit membrane wraps at {2 ** 31})")
        report["splits"].setdefault(split, {}).update({
            "n": len(labels), "spikingjelly_acc": acc_t, "simplesim_acc": acc_s,
            "disagreements": dis, "pred_spikingjelly": p_torch, "pred_simplesim": p_sim,
            "labels": labels})

        if args.per_layer:
            f0 = frames[0]
            a = _per_layer_torch(net, f0, device, flush)
            _, b = sim.run(f0, flush, record=True)
            for i, (ra, rb) in enumerate(zip(a, b)):
                same = ra == rb
                print(f"  clip 0 layer {i}: {'same' if same else 'DIFFERENT'} "
                      f"spike counts per step (total {sum(ra)} vs {sum(rb)})")
                if not same:
                    print(f"    torch {ra}\n    sim   {rb}")

        if args.real_simplesim:
            k = min(args.real_simplesim, len(frames))
            in_shape = (spec["input"].C, spec["input"].resize_to, spec["input"].resize_to)
            membership = None
            if args.membership:
                with open(args.membership) as fh:
                    membership = json.load(fh)
            real, info = _real_simplesim(
                layers, in_shape, clips[split][:k], flush, target=args.hs_target,
                core=args.core, cores=args.cores, membership=membership,
                save_membership=os.path.splitext(args.out)[0] + "_membership.json",
                card=args.card if args.hs_target == "CRI" else None)
            # every output spike at every timestep, not only the argmax
            r_pred = [p for p, _, _, _ in real]
            dis_r = [i for i in range(k) if r_pred[i] != p_sim[i]]
            exact = [i for i, (_, steps, _, _) in enumerate(real) if steps != sim_steps[i]]
            acc_r = sum(a == b for a, b in zip(r_pred, labels[:k])) / k
            acc_sk = sum(a == b for a, b in zip(p_sim[:k], labels[:k])) / k
            lats = [c for _, _, c, _ in real if c is not None]
            accs = [h for _, _, _, h in real if h is not None]
            where = ("the FPGA (CRI)" if args.hs_target == "CRI" else "real hs_api simpleSim")
            if args.hs_target == "CRI":
                where += f", {args.cores} core" + ("s" if args.cores > 1 else "")
            print(f"\n[{split}] {where} on {k} clips")
            print(f"  accuracy                                {acc_r:.4f} "
                  f"(IntegerSim on the same clips {acc_sk:.4f})")
            print(f"  predictions differing from IntegerSim   {len(dis_r)}"
                  + (f"  clips {dis_r}" if dis_r else ""))
            print(f"  clips whose output spike trains differ  {len(exact)}"
                  + (f"  clips {exact}" if exact else "  (identical at every step)"))
            steps = frames[0].shape[0] + flush
            cost = {}
            if lats:
                cyc = sum(lats) / len(lats)
                acc = sum(accs) / len(accs)
                cost = {"clock_cycles_per_step": cyc, "hbm_accesses_per_step": acc,
                        "steps_per_inference": steps,
                        "clock_cycles_per_inference": cyc * steps,
                        "hbm_accesses_per_inference": acc * steps,
                        "counter_mode": info.get("counter_mode")}
                print(f"  clock cycles per inference              {cyc * steps:,.0f} "
                      f"({cyc:,.0f} a step x {steps} steps; counters read "
                      f"{info.get('counter_mode')})")
                print(f"  HBM accesses per inference              {acc * steps:,.0f}")
                if args.clock_mhz:
                    ms = cyc * steps / (args.clock_mhz * 1e3)
                    cost["time_per_inference_ms"] = ms
                    print(f"  time per inference                      {ms:.3f} ms "
                          f"at {args.clock_mhz:g} MHz")
                if args.hbm_nj_per_access:
                    uj = acc * steps * args.hbm_nj_per_access / 1e3
                    cost["hbm_energy_per_inference_uj"] = uj
                    print(f"  HBM energy per inference                {uj:.3f} uJ "
                          f"at {args.hbm_nj_per_access:g} nJ an access")
            st = info["step_s"]
            wall = {"before_loading_s": info["unroll_s"] + info.get("partition_s", 0.0),
                    "partition_s": info.get("partition_s"), "loading_s": info["load_s"],
                    "step_mean_s": sum(st) / len(st), "step_max_s": max(st),
                    "stepping_per_clip_mean_s": sum(info["clip_s"]) / len(info["clip_s"]),
                    "clear_per_clip_mean_s": sum(info["clear_s"]) / len(info["clear_s"])}
            print(f"  wall clock: {wall['before_loading_s']:.0f}s before loading, "
                  f"{wall['loading_s'] / 60:.1f} min loading, "
                  f"{1e3 * wall['step_mean_s']:.0f} ms a step (max "
                  f"{1e3 * wall['step_max_s']:.0f}), "
                  f"{wall['stepping_per_clip_mean_s']:.1f}s stepping and "
                  f"{wall['clear_per_clip_mean_s']:.1f}s clearing a clip")
            report["splits"][split]["real_simplesim"] = {
                "target": args.hs_target, "cores": args.cores, "card": info.get("card"),
                "n": k, "pred": r_pred,
                "accuracy": acc_r, "integersim_accuracy_same_clips": acc_sk,
                "pred_disagreements_vs_integersim": dis_r,
                "output_train_mismatch_clips": exact, "cost": cost, "wall_clock": wall,
                "placement": info.get("placement"), "cleared": info.get("cleared")}

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {args.out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--hs-path", nargs="*", default=[],
                    help="directories to put on sys.path for hs_api, connectome_utils, "
                         "fxpmath when they are not installed (not needed under poetry run)")
    ap.add_argument("--ckpt")
    ap.add_argument("--data-root", help="DVS128 Gesture root (holds frames_number_16_split_by_number)")
    ap.add_argument("--save-clips", help="write the encoded clips to this file, so another "
                                         "machine can run without the dataset")
    ap.add_argument("--clips", help="read clips from a --save-clips file instead of --data-root")
    ap.add_argument("--real-simplesim", type=int, default=0, metavar="K",
                    help="also run the first K clips of each split through hs_api's own "
                         "simple_sim on the FULL network (~150 GB RAM, hours)")
    ap.add_argument("--hs-target", default="simpleSim", choices=["simpleSim", "CRI"],
                    help="where --real-simplesim runs its clips: hs_api's simple_sim, or "
                         "CRI, the FPGA (crisdsc0: book it, flash the bitstream first)")
    ap.add_argument("--core", type=int, default=0, help="FPGA core for --hs-target CRI")
    ap.add_argument("--cores", type=int, default=1,
                    help="with --hs-target CRI, place the network across this many cores of "
                         "the v14 bitstream (METIS, needs pymetis), clear every one between "
                         "clips; writes the placement next to -o")
    ap.add_argument("--membership", help="a placement written by an earlier --cores run, "
                                         "instead of running METIS again")
    ap.add_argument("--card", type=int, default=None,
                    help="with --hs-target CRI, the FPGA card to use: N in /dev/adxdmaN "
                         "(hs_bridge itself always uses card 0). Required on a host with "
                         "several cards, such as crisdsc2")
    ap.add_argument("--clock-mhz", type=float, default=None,
                    help="clock the cycle counter counts, to turn cycles into time "
                         "(ask Christopher; nothing is assumed)")
    ap.add_argument("--hbm-nj-per-access", type=float, default=None,
                    help="energy of one HBM access in nJ, for HBM energy per inference "
                         "(from the npjUC paper's code; nothing is assumed)")
    ap.add_argument("--if-neurons", action="store_true",
                    help="deploy every leaking layer as hs_api IF neurons: same weights and "
                         "thresholds, no leak (avoids the L6m negative-leak bug)")
    ap.add_argument("--tau", type=int, default=None,
                    help="power-of-two tau to deploy with, on every layer")
    ap.add_argument("--split", default="both", choices=["val", "test", "both"])
    ap.add_argument("--n", type=int, default=0, help="first N clips only (0 = all)")
    ap.add_argument("--seed", type=int, default=1, help="train/val split seed (runs used 1)")
    ap.add_argument("--val-split", default="clip", choices=["clip", "subject"],
                    help="clip (default) re-scores a pre-October-2026 checkpoint on the "
                         "clips it was selected on. Its training saw every subject, "
                         "so a subject split would not be held out for it either. "
                         "Use subject for checkpoints trained with the subject split.")
    ap.add_argument("--per-layer", action="store_true",
                    help="also compare per-layer spike counts on clip 0")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("-o", "--out", default="match_report.json")
    args = ap.parse_args()
    if args.cores > 1 and args.hs_target != "CRI":
        ap.error("--cores places the network on the FPGA's cores; add --hs-target CRI")
    # fail before the simulator pass, not after it
    if args.membership and not os.path.exists(args.membership):
        ap.error(f"--membership {args.membership} does not exist; a --cores run writes "
                 f"one next to its -o report when it finishes, or leave the flag out "
                 f"to place the network with METIS")
    if args.cores > 1 and not args.membership:
        try:
            import pymetis  # noqa: F401
        except ImportError:
            ap.error("--cores needs pymetis for the METIS placement: "
                     "poetry run pip install pymetis")
    if args.card is not None and args.hs_target != "CRI":
        ap.error("--card picks an FPGA card; add --hs-target CRI")
    if args.hs_target == "CRI" and args.real_simplesim:
        error, warning = card_check(args.card)
        if error:
            ap.error(error)
        if warning:
            print(f"warning: {warning}", file=sys.stderr)
    for p in args.hs_path:
        sys.path.insert(0, p)
    if args.selftest:
        return selftest(args)
    if not (args.ckpt and (args.data_root or args.clips)):
        ap.error("--ckpt and one of --data-root / --clips are required unless --selftest")
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
