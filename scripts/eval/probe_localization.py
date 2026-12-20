"""Step-2 localization probe — FAIR cross-prompt version (dev 16 §7 / §6.5 / §9.7 Step 2; dev 19).

The successor to the confounded ``probe_threeway.py`` (2026-06-30), which was self-prompt +
full-structure prompt + a globally-trained SPA (16 §6.5's three confounds). Here we **steer a
sub-region S of a design toward a WHOLE FOREIGN fold G** (a different held-out structure), with SPA
**output-gated to S only** (``set_profile`` = 1 on S, 0 on F), on the **multigranularity ckpt**.
Using a foreign fold as the prompt removes two confounds *for free*: the conditioning carries **zero**
information about the free region F (Conception-2), and G is foreign to F so any F motion toward G is
**pure host-coherence drag**, not self-coherence. The multigran ckpt removes the third (globally-
trained). F gets **no direct SPA term** — its only path to move is RFD3's frozen-host S↔F coupling,
which is exactly the §6.5 crux we measure.

**Question (16 §7):** can SPA steer S while F stays free? Success = S adheres to G **and** F-drag ≈ 0;
a persistent F-drag even here is a **clean trained-negative** (host coherence dominates), publishable
unlike the confounded zero-shot.

Three FRAMES (dev 19 §... — the frame ≈ only sets L and the S/F split; F is unconditioned in all):
  - ``balanced``    : L = 2|G|, S = [0,|G|) steered→G, F = [|G|,2|G|) free. |S|=|F|=|G| (length-matched).
  - ``fixed_l``     : fixed L, S = [0,L/2), F = [L/2,L). Arbitrary mid-fold seam; |S|≠|G|.
  - ``host_domain`` : real 2-domain host H, L=|H|, S = domain-1 [0,b), F = domain-2 [b,L) (contact-map
                      split). Natural domain ratio, but the seam is notional (design is unconditional).

Conditions per example (paired noise — same seed ⇒ clean A/B):
  - ``free``            : SPA off (λ=0) — the unsteered reference.
  - ``localized`` (×λ)  : profile = step(1@S,0@F), prompt = G — the TEST (steer S, F gated off).
  - ``feather``  (×λ)   : profile = cosine ramp at the seam (soft-junction variant).      [--feather]
  - ``global``   (×λ)   : profile = uniform, prompt = G — positive control / F-drag CEILING.

Metrics (region TM to G, superposition-invariant; paired to ``free`` per design idx):
  - S-steer   = TM(loc[S]→G) − TM(free[S]→G)        — must be strongly positive, else the probe is void.
  - F-drag    = TM(loc[F]→G) − TM(free[F]→G)        — the headline (16 §7); want ≈ 0.
  - F-disp    = 1 − TM(loc[F], free[F]) (paired)    — how much F moved at all (diagnostic).
  - loc-index = 1 − F-drag(loc)/F-drag(global)      — 1.0 = perfect localization, 0 = fully dragged.

Adherence-only (no ProteinMPNN/OF3) ⇒ fast + A5000-friendly (≤~256 res). N×1536 (variant C) only.

Run (A5000):
    conda run -n spa-dev python scripts/eval/probe_localization.py \
        --ckpt checkpoints/spa-Nx1536-multigran/spa_C_final.pt \
        --foreign A0A1X7NTP0,A0A6A0D1E8,A0A090ME36,A0A7S1B8G4,A0A820JRM2 \
        --hosts   A0A522W419,A0A6J8EPQ1,A0A7C9GW19,H1SDK8,A0A1X0IID6 \
        --frames balanced,fixed_l,host_domain --lambdas 1,2 --feather \
        --num-designs 8 --out-dir outputs/eval/localization
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

# Run-artifact root — absolute + env-overridable, mirroring configs/paths/default.yaml's
# `outputs_root: ${oc.env:SPA_OUTPUTS_ROOT,${paths.project_root}/outputs}`. A *relative* default
# resolved against the invoking cwd and sent output into whichever repo the script was launched
# from; a *shared* default made runs overwrite each other. See dev docs/plan/30 §6.
_OUTPUTS_ROOT = Path(os.environ.get(
    "SPA_OUTPUTS_ROOT",
    Path(os.environ.get("SPA_PROJECT_ROOT", Path.home() / "projects" / "spa")) / "outputs"))


# CDDB PDBs. Resolved from $SPA_PROJECT_ROOT (default ~/projects/spa), matching
# configs/paths/default.yaml's `project_root`, so this is not bound to one machine.
DEFAULT_PDB_DIR = os.path.join(
    os.environ.get("SPA_PROJECT_ROOT", os.path.expanduser("~/projects/spa")),
    "training_data/proteina-atomistica_data_vrelease/atomistica_data_release/pdb")
DEFAULT_PATTERN = "AF-{id}-F1-model_v4_esmfold_v1.pdb"


# --------------------------------------------------------------------------------------------------
# Structure / prompt helpers
# --------------------------------------------------------------------------------------------------


def _pdb(pdb_dir, pid):
    return str(Path(pdb_dir) / DEFAULT_PATTERN.format(id=pid))


def _ca(pid_pdb):
    from spa.eval.score import _as_struct, _ca_array

    return _ca_array(_as_struct(pid_pdb))


def _slice_tm(design_ca, lo, hi, target_ca):
    """max-normalized Cα TM of ``design[lo:hi]`` vs the whole ``target`` (superposition-invariant)."""
    import tmtools

    from spa.eval.score import _coords64, _seq_of

    d = design_ca[lo:hi]
    res = tmtools.tm_align(_coords64(d), _coords64(target_ca), _seq_of(d), _seq_of(target_ca))
    return max(float(res.tm_norm_chain1), float(res.tm_norm_chain2))


def _pair_tm(ca_a, ca_b):
    """TM between two equal-length Cα slices (design[F] localized vs free) — displacement = 1 − this."""
    import tmtools

    from spa.eval.score import _coords64, _seq_of

    res = tmtools.tm_align(_coords64(ca_a), _coords64(ca_b), _seq_of(ca_a), _seq_of(ca_b))
    return max(float(res.tm_norm_chain1), float(res.tm_norm_chain2))


def _build_profile(L, b, kind, feather_w):
    """Per-residue λ weight [L]: ``step`` = 1 on [0,b)/0 on [b,L); ``feather`` = cosine ramp at b."""
    import torch

    w = torch.ones(L)
    if kind == "step":
        w[b:] = 0.0
        return w
    # ⛔ Clamp the HALF-WIDTH symmetrically before deriving the ramp, not the endpoints after.
    # Clipping only one side (`max(0, ...)` / `min(L, ...)`) leaves `hi - lo != 2 * feather_w`, which
    # moves the ramp's 0.5 crossing off `b` while the METRICS still split S/F at `b` (`tm_S` over
    # [0,b), `tm_F` over [b,L)), biasing F-drag up and loc-index down for that arm alone, silently.
    # Reachable only for `b < feather_w` or `b + feather_w > L`, which no documented invocation hits.
    # Audit: dev `111` §15.1 A3.
    feather_w = min(feather_w, b, L - b)
    lo, hi = b - feather_w, b + feather_w
    for i in range(L):
        if i < lo:
            w[i] = 1.0
        elif i >= hi:
            w[i] = 0.0
        else:
            t = (i - lo) / max(1, (hi - lo))
            w[i] = 0.5 * (1.0 + math.cos(math.pi * t))
    return w


# --------------------------------------------------------------------------------------------------
# Frame -> example list  (each example: name, L, boundary b, foreign fold id, S/F slices)
# --------------------------------------------------------------------------------------------------


def _examples(frame, foreign, hosts, fixed_len, pdb_dir, nca, ratios=None):
    """Build the (name, L, b, foreign_id) example list for a frame. b = S/F boundary (S=[0,b), F=[b,L))."""
    ex = []
    if frame == "balanced":
        for g in foreign:
            n = nca[g]
            ex.append({"name": f"bal_{g}", "L": 2 * n, "b": n, "G": g})
    elif frame == "fixed_l":
        for g in foreign:
            ex.append({"name": f"fix_{g}", "L": int(fixed_len), "b": int(fixed_len) // 2, "G": g})
    elif frame == "ratio_sweep":
        # ISOLATION probe (dev discussion 2026-07-02): sweep the S:F ratio at FIXED L on an ARBITRARY
        # (non-domain) mid-fold split. If F-drag/S-steer drops as S shrinks, "small S localizes better"
        # is a RATIO effect independent of any domain boundary (disentangles host_domain's confound).
        L = int(fixed_len)
        for g in foreign:
            for r in (ratios or [0.15, 0.3, 0.5, 0.7]):
                b = min(max(12, round(float(r) * L)), L - 12)   # keep both S and F >= 12 residues
                ex.append({"name": f"r{float(r):g}_{g}", "L": L, "b": int(b), "G": g, "ratio": float(r)})
    elif frame == "host_domain":
        from spa.data.granularity import detect_two_domains

        pairs = [(hosts[i], foreign[i % len(foreign)]) for i in range(len(hosts))]
        for h, g in pairs:
            if h == g:
                print(f"[loc] host_domain: host {h} == foreign {g}; skip (need distinct)."); continue
            info = detect_two_domains(_pdb(pdb_dir, h))
            if info["boundary"] is None:
                print(f"[loc] host_domain: {h} has no clean 2-domain split (score {info['score']}); skip.")
                continue
            ex.append({"name": f"host_{h}_x_{g}", "L": nca[h], "b": int(info["boundary"]), "G": g,
                       "host": h, "dom_score": info["score"]})
    else:
        raise ValueError(f"unknown frame {frame!r}")
    return ex


# --------------------------------------------------------------------------------------------------
# Precompute ESM3 prompts (one residency) for every foreign fold used.
# --------------------------------------------------------------------------------------------------


def _precompute(ids, pdb_dir, strip, device, out_dir, cache_dir=None):
    import torch

    cdir = out_dir / "prompts"; cdir.mkdir(parents=True, exist_ok=True)
    caches = {}
    dev = torch.device(device) if isinstance(device, str) else device
    # ⭐ REUSE an existing whole-chain ESM3 cache where present (e.g. perclass_chosen_v1), so this
    # does NOT re-encode and does NOT load ESM3 at all when every prompt is cached. That (a) keeps gen
    # RFD3-only, so seed-laning is VRAM-safe (ESM3 is not resident per lane, the plan/122 §1 trap), and
    # (b) uses the SAME tensors the balanced-120 runs used. Whole-prompt only: a sliced/sub-region prompt
    # would have no cache entry and WOULD re-encode (correct: it is a different prompt).
    need = []
    for pid in ids:
        src = (Path(cache_dir) / f"{pid}.pt") if cache_dir else None
        if src is not None and src.exists():
            caches[pid] = str(src)
            print(f"[loc]   ESM3 {pid}: cached ({src})")
        else:
            need.append(pid)
    if need:
        from spa.prompt.esm3_prompt import esm3_prompt, load_esm3
        model = load_esm3(dev)
        try:
            for pid in need:
                p = esm3_prompt(_pdb(pdb_dir, pid), model, strip_bos_eos=strip, use_sequence=False)
                p = p.detach().float().cpu()
                torch.save(p, cdir / f"{pid}.pt")
                caches[pid] = str(cdir / f"{pid}.pt")
                print(f"[loc]   ESM3 {pid}: [{p.shape[0]},{p.shape[1]}] (encoded)")
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return caches


# --------------------------------------------------------------------------------------------------
# Run one example (all conditions) on a freshly-built engine
# --------------------------------------------------------------------------------------------------
# determinism-exempt: this probe is ADHERENCE-ONLY (no ProteinMPNN/OF3 refold; see the module
# docstring). The `deterministic=False` below is the RFD3-GENERATION default (opt-in via
# --deterministic, which sets eval.deterministic), NOT an eval.flywheel.refolder.deterministic
# setting. There is no refolder in this script, so the contract-v3 refolder-determinism rule
# (plan/106 §4a) does not apply here.


def _run_example(ex, prompt_cache_pt, ckpt, lambdas, K, seed, sampler, feather, out_dir, device, nca_G,
                 deterministic=False, seeds=None, no_global=False):
    import torch

    from spa.eval.generate import _run_once, _seed_all, build_eval_engine, load_adapter, write_pdb
    from spa.eval.score import _ca_array
    from spa.train.harness import frozen_rfd3_net
    from spa.utils.device import resolve_device
    from omegaconf import OmegaConf

    L, b, G = ex["L"], ex["b"], ex["G"]
    dev = resolve_device(device)
    # minimal composed cfg for the engine (variant C, identity projector).
    cfg = OmegaConf.create({
        "paths": {"rfd3_ckpt": _rfd3_ckpt()},
        "hardware": {"device": device},
        "model": {"c_query": 768, "c_kv": 1536, "c_model": 768, "n_head": 8, "shared_kv": True,
                  "zero_init_output": True, "lambda_init": 1.0, "input_rmsnorm": True},
        "variant": {"name": "C", "projector": "identity", "resampler_tokens": None,
                    "strip_bos_eos": True, "use_clss": False},
        "eval": {"num_designs": K, "length": L, "specification": None, **sampler,
                 "seed": seed, "ckpt": ckpt, "out_dir": str(out_dir),
                 "deterministic": bool(deterministic)},
    })
    engine = build_eval_engine(cfg)
    net = frozen_rfd3_net(engine)
    adapter = load_adapter(net, cfg, dev)
    adapter.eval()
    adtype = next(adapter.parameters()).dtype

    p = torch.load(prompt_cache_pt, weights_only=True).float().to(dev)   # [|G|, 1536]
    prompt = p[None].expand(K, -1, -1).to(device=dev, dtype=adtype).contiguous()
    target_ca = nca_G  # Cα of the foreign fold G (scoring reference)

    step_prof = _build_profile(L, b, "step", 0)
    feath_prof = _build_profile(L, b, "feather", max(6, L // 12))

    # (condition_name, mode, profile, lambda)
    conds = [("free", "off", None, 0.0)]
    for lam in lambdas:
        conds.append((f"localized_l{lam:g}", "spa", step_prof, lam))
        if feather:
            conds.append((f"feather_l{lam:g}", "spa", feath_prof, lam))
        if not no_global:
            conds.append((f"global_l{lam:g}", "spa", None, lam))

    edir = out_dir / ex["name"]; edir.mkdir(parents=True, exist_ok=True)

    # Provenance: the SPA conditioning menu (dev plan/159b, option A). One soft prompt (foreign fold G);
    # its design region VARIES by condition (localized S=[0,b) / feather / global=whole) and λ is swept, so
    # both are per-condition properties: the slot records design=whole, and b + lambdas go to `extra`; each
    # design's `condition` (cname) + b give its actual region. No hard motif (plan/159 §4.2a).
    try:
        from spa.eval import provenance as _prov
        _prov.write(edir, cfg,
                    spa_conditioning=_prov.spa_conditioning(soft=[
                        _prov.soft_slot(str(G), str(prompt_cache_pt), design_side=_prov.design_whole())]),
                    extra={"boundary_b": b, "lambdas": list(lambdas)},
                    purpose=f"localization probe {ex['name']}",
                    scope="RFD3+SPA generation + S/F region scoring; design region and lambda vary by condition")
    except Exception as _exc:
        print(f"[loc] provenance capture skipped: {type(_exc).__name__}: {_exc}")

    per_design = []          # rows: condition, idx, seed, tm_S, tm_F
    free_F_ca = {}           # idx -> Cα of free design's F region (for displacement pairing)
    draw_seeds = list(seeds) if seeds else None   # seeds -> K=1 per seed (ONE engine); else old K-batch at `seed`
    if draw_seeds is not None and K != 1:
        raise ValueError(f"--seeds implies the K=1 convention (one design per seed); got num_designs={K}")
    for (cname, mode, prof, lam) in conds:
        if mode == "off":
            adapter.clear_prompt()
        else:
            adapter.set_prompt(prompt)
            adapter.set_scale(float(lam))
            adapter.set_profile(None if prof is None else prof.to(dev))
        draws = []   # (seed_value, output): one K=1 draw per seed, or one K-batch at `seed`
        if draw_seeds is not None:
            for sd in draw_seeds:
                _seed_all(sd)
                with torch.no_grad():
                    for o in _run_once(engine):
                        draws.append((sd, o))
        else:
            _seed_all(seed)
            with torch.no_grad():
                for o in _run_once(engine):
                    draws.append((seed, o))
        for idx, (sd, o) in enumerate(draws):
            aa = o.atom_array
            write_pdb(aa, edir / f"{cname}_{idx}.pdb")
            dca = _ca_array(aa)
            tmS = _slice_tm(dca, 0, b, target_ca)
            tmF = _slice_tm(dca, b, L, target_ca)
            disp = None
            if cname == "free":
                free_F_ca[idx] = dca[b:L]
            elif idx in free_F_ca:
                disp = 1.0 - _pair_tm(dca[b:L], free_F_ca[idx])
            per_design.append({"condition": cname, "idx": idx, "seed": sd, "tm_S": tmS, "tm_F": tmF, "F_disp": disp})
        n_draws = max(1, len(draws))
        print(f"[loc]   {ex['name']:<22} {cname:<14} "
              f"S->G {sum(r['tm_S'] for r in per_design if r['condition']==cname)/n_draws:.3f}  "
              f"F->G {sum(r['tm_F'] for r in per_design if r['condition']==cname)/n_draws:.3f}", flush=True)

    del engine, adapter, net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return per_design


_RFD3 = None
def _rfd3_ckpt():
    global _RFD3
    if _RFD3 is None:
        _RFD3 = str(Path.home() / "projects/spa/models/rfdiffusion3/rfd3_latest.ckpt")
    return _RFD3


# --------------------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------------------


def _mean(rows, key, cond=None):
    vals = [r[key] for r in rows if r[key] is not None and (cond is None or r["condition"] == cond)]
    return (sum(vals) / len(vals)) if vals else None


# Smallest F_ceiling that counts as a real ceiling for the localization index.
#
# loc_index = 1 - F_drag/F_ceiling normalizes the free region's drift by how far it drifts under
# GLOBAL steering. That only means something when global steering actually moves F. On a fold the
# adapter cannot steer, F_ceiling is noise around zero, and dividing by it returns unbounded values
# that look like excellent localization (>1) while measuring nothing. Guarding only against an
# exactly-zero denominator, as this did before 2026-07-27, does not catch that.
#
# Two rules, the first principled and the second empirical:
#   * A NEGATIVE ceiling is meaningless by construction. It says global steering pushed F further
#     from the target, i.e. there is no steering signal at all to normalize against.
#   * A POSITIVE ceiling below this floor is within measurement noise. For scale, the cross-run
#     reproducibility of a mean TM measured on this pipeline is ~0.004 (docs/results/02 §5 addendum),
#     so 0.05 is roughly an order of magnitude above the noise, while every well-conditioned cell in
#     the 2026-07-02 ratio sweep sat at 0.09 or above. The pathological ones sat at -0.036 to -0.003.
#
# When the ceiling fails these, loc_index is reported as None (undefined) rather than a number.
# Every consumer here already filters None and prints "n/a", and callers must NOT average over
# undefined cells: doing so is exactly what produced the retracted "⅓–½ sweet spot" (docs/results/02
# §7 verdict 2026-07-27).
F_CEILING_MIN = 0.05


def _summarize(ex, rows, lambdas):
    """Per example: free anchors + per-λ S-steer / F-drag / F-disp / loc-index.

    ``loc_index`` is None when ``F_ceiling`` is not a usable denominator; see ``F_CEILING_MIN``.
    ``loc_index_undefined`` carries the reason so a later reader can tell "no data" from "the
    adapter cannot steer this fold" without re-deriving it.
    """
    free_S = _mean(rows, "tm_S", "free"); free_F = _mean(rows, "tm_F", "free")
    out = {"name": ex["name"], "L": ex["L"], "b": ex["b"], "G": ex["G"], "ratio": ex.get("ratio"),
           "free_S->G": free_S, "free_F->G": free_F, "lambdas": {}}
    for lam in lambdas:
        loc, glob = f"localized_l{lam:g}", f"global_l{lam:g}"
        locS, locF = _mean(rows, "tm_S", loc), _mean(rows, "tm_F", loc)
        gloS, gloF = _mean(rows, "tm_S", glob), _mean(rows, "tm_F", glob)
        disp = _mean(rows, "F_disp", loc)
        s_steer = (locS - free_S) if (locS is not None and free_S is not None) else None
        f_drag = (locF - free_F) if (locF is not None and free_F is not None) else None
        f_ceil = (gloF - free_F) if (gloF is not None and free_F is not None) else None
        # See F_CEILING_MIN: an unusable ceiling makes the index undefined, not merely imprecise.
        if f_drag is None or f_ceil is None:
            loc_idx, undefined = None, "missing F_drag or F_ceiling"
        elif f_ceil < 0:
            loc_idx, undefined = None, f"F_ceiling {f_ceil:+.4f} is negative: global steering moved F away"
        elif f_ceil < F_CEILING_MIN:
            loc_idx, undefined = None, f"F_ceiling {f_ceil:+.4f} < {F_CEILING_MIN}: within noise, no usable ceiling"
        else:
            loc_idx, undefined = 1.0 - f_drag / f_ceil, None
        out["lambdas"][f"{lam:g}"] = {
            "loc_S->G": locS, "loc_F->G": locF, "glob_S->G": gloS, "glob_F->G": gloF,
            "S_steer": s_steer, "F_drag": f_drag, "F_ceiling": f_ceil, "F_disp": disp,
            "loc_index": loc_idx, "loc_index_undefined": undefined,
        }
    return out


def _print_frame(frame, summ, lambdas):
    f = lambda x: "n/a" if x is None else f"{x:+.3f}"
    g = lambda x: "n/a" if x is None else f"{x:.3f}"
    print(f"\n{'='*100}\nFRAME: {frame}  — S-steer (want +) | F-drag (want ~0) | loc-index (want ~1) | F-disp\n{'='*100}")
    for lam in lambdas:
        print(f"\n  λ={lam:g}")
        hdr = f"  {'example':<24}{'freeS→G':>9}{'freeF→G':>9}{'S-steer':>9}{'F-drag':>9}{'F-ceil':>9}{'loc-idx':>9}{'F-disp':>9}"
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        agg = {"S_steer": [], "F_drag": [], "F_ceiling": [], "loc_index": [], "F_disp": []}
        for s in summ:
            d = s["lambdas"][f"{lam:g}"]
            print(f"  {s['name']:<24}{g(s['free_S->G']):>9}{g(s['free_F->G']):>9}"
                  f"{f(d['S_steer']):>9}{f(d['F_drag']):>9}{f(d['F_ceiling']):>9}"
                  f"{g(d['loc_index']):>9}{g(d['F_disp']):>9}")
            for k in agg:
                if d[k] is not None:
                    agg[k].append(d[k])
        m = {k: (sum(v) / len(v) if v else None) for k, v in agg.items()}
        print("  " + "-" * (len(hdr) - 2))
        print(f"  {'MEAN':<24}{'':>9}{'':>9}{f(m['S_steer']):>9}{f(m['F_drag']):>9}"
              f"{f(m['F_ceiling']):>9}{g(m['loc_index']):>9}{g(m['F_disp']):>9}")


def _print_ratio_trend(summ, lambdas):
    """For the ratio_sweep frame: aggregate by S:F ratio to ISOLATE 'small S localizes better' from any
    domain-boundary effect (these splits are arbitrary). drag/steer ↓ and loc-idx ↑ as S/L ↓ ⇒ the
    asymmetric-S mechanism is real and boundary-independent."""
    f = lambda x: "n/a" if x is None else f"{x:+.3f}"
    g = lambda x: "n/a" if x is None else f"{x:.3f}"
    ratios = sorted({s["ratio"] for s in summ if s.get("ratio") is not None})
    print(f"\n{'='*80}\nRATIO-ISOLATION TREND — does localization improve as S shrinks? (arbitrary split)\n{'='*80}")
    for lam in lambdas:
        print(f"\n  λ={lam:g}   (want: drag/steer ↓ and loc-idx ↑ as S/L ↓)")
        # loc-n is deliberately its own column: it is the number of cells the loc-idx mean is
        # actually over, which is NOT n whenever a fold has an unusable ceiling. Reporting the mean
        # without it is how the retracted sweet spot survived (docs/results/02 §7 verdict).
        hdr = (f"  {'S/L':>6}{'n':>4}{'S-steer':>9}{'F-drag':>9}{'drag/steer':>11}"
               f"{'loc-idx':>9}{'loc-n':>7}")
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        for r in ratios:
            ds = [s["lambdas"][f"{lam:g}"] for s in summ if s.get("ratio") == r]
            ss = [d["S_steer"] for d in ds if d["S_steer"] is not None]
            fd = [d["F_drag"] for d in ds if d["F_drag"] is not None]
            li = [d["loc_index"] for d in ds if d["loc_index"] is not None]
            ms = (sum(ss) / len(ss)) if ss else None
            mf = (sum(fd) / len(fd)) if fd else None
            ratio_ds = (mf / ms) if (ms and mf is not None and ms != 0) else None
            ml = (sum(li) / len(li)) if li else None
            loc_n = f"{len(li)}/{len(ds)}" + ("" if len(li) == len(ds) else " !")
            print(f"  {r:>6.2f}{len(ds):>4}{f(ms):>9}{f(mf):>9}{g(ratio_ds):>11}{g(ml):>9}{loc_n:>7}")
        # Name the excluded cells rather than leaving a bare count, so the reason is one glance away.
        dropped = [(s["name"], s["lambdas"][f"{lam:g}"]["loc_index_undefined"])
                   for s in summ
                   if s.get("ratio") is not None
                   and s["lambdas"][f"{lam:g}"].get("loc_index_undefined")]
        if dropped:
            print(f"\n  loc-idx undefined for {len(dropped)} cell(s); excluded from the means above:")
            for name, why in dropped:
                print(f"    {name:<24} {why}")


# --------------------------------------------------------------------------------------------------



def _prov_prompts(args):
    """Prompt-ish CLI args, for the provenance record's split lookup. Driver-agnostic:
    each probe names its targets differently (--g1/--g2, --target, --foreign)."""
    vals = []
    for k in ("g1", "g2", "target", "foreign", "prompt", "prompt_pdb", "fold", "folds"):
        v = getattr(args, k, None)
        if v:
            vals.extend(str(v).split(",") if isinstance(v, str) else [str(v)])
    return [v.strip() for v in vals if v and v.strip()]

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="multigranularity SPA checkpoint (variant C)")
    ap.add_argument("--foreign", required=True, help="comma ids used as steering targets G (≤128 for balanced)")
    ap.add_argument("--hosts", default="", help="comma ids for the host_domain frame (2-domain structures)")
    ap.add_argument("--frames", default="balanced,fixed_l,host_domain")
    ap.add_argument("--fixed-len", type=int, default=200)
    ap.add_argument("--ratios", default="0.15,0.3,0.5,0.7", help="S:F ratios for the ratio_sweep frame")
    ap.add_argument("--lambdas", default="1,2")
    ap.add_argument("--num-designs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-timesteps", type=int, default=None,
                    help="DEPRECATED, use --sampler-arm; rejected if it disagrees with the arm.")
    from spa.eval.sampler_arms import add_arm_argument as _add_arm; _add_arm(ap)
    ap.add_argument("--feather", action="store_true")
    ap.add_argument("--deterministic", action="store_true",
                    help="opt-in bitwise determinism: sets eval.deterministic, which build_eval_engine "
                         "applies (RFD3 index_reduce shim, dev plan/91). Default off = byte-identical to prior runs.")
    ap.add_argument("--max-len", type=int, default=320,
                    help="drop examples whose design length L exceeds this (VRAM sanity cap; raise for an "
                         "H100). Default 320 preserves the prior hardcoded behaviour.")
    ap.add_argument("--seeds", default="",
                    help="comma seeds for K=1 draws (loops one design per seed within ONE engine, the "
                         "K=1 convention, plan/100). Empty = old behaviour (one --seed, K=--num-designs batch).")
    ap.add_argument("--no-global", action="store_true",
                    help="skip the uniform-lambda 'global' condition (the loc-index ceiling). On a 2|G| "
                         "balanced design a |G|-length prompt steering the whole 2|G| chain is length-mismatched, "
                         "so drop it when only free+localized (S-steer, F-drag) are wanted.")
    ap.add_argument("--pdb-dir", default=DEFAULT_PDB_DIR)
    ap.add_argument("--prompt-cache-dir", default=None,
                    help="reuse existing whole-chain ESM3 <id>.pt from here instead of re-encoding "
                         "(e.g. outputs/prompt_caches/perclass_chosen_v1). Skips loading ESM3 when all "
                         "prompts are cached -> gen is RFD3-only -> seed-laning is VRAM-safe.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=str(_OUTPUTS_ROOT / "_incoming" / "localization"))
    args = ap.parse_args()

    foreign = [s.strip() for s in args.foreign.split(",") if s.strip()]
    hosts = [s.strip() for s in args.hosts.split(",") if s.strip()]
    frames = [s.strip() for s in args.frames.split(",") if s.strip()]
    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out_dir).expanduser().resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    # Record the as-run config before spending GPU time. This driver bypasses
    # spa.eval.generate.generate(), which writes provenance for the drivers that use it,
    # so it writes its own (dev audit 2026-07-31).
    from spa.eval import provenance as _prov
    _prov.write(out_dir, None, prompts=_prov_prompts(args),
                purpose='localization probe: steer a sub-region toward a foreign fold, measure drag on the free region',
                scope='ADHERENCE ONLY; no ProteinMPNN/OpenFold3',
                extra=vars(args), started=_prov._now_pacific())


    # Cα counts for every structure referenced (foreign always; hosts if host_domain).
    need = set(foreign) | (set(hosts) if "host_domain" in frames else set())
    nca = {pid: len(_ca(_pdb(args.pdb_dir, pid))) for pid in need}
    nca_G = {g: _ca(_pdb(args.pdb_dir, g)) for g in foreign}   # scoring-reference Cα for each foreign fold
    print("[loc] Cα counts:", {k: nca[k] for k in sorted(nca)})

    caches = _precompute(foreign, args.pdb_dir, True, args.device, out_dir, cache_dir=args.prompt_cache_dir)

    # ONE sampler configuration for the whole run, all three knobs together (dev docs/plan/81 §7).
    from spa.eval.sampler_arms import resolve_with_legacy
    _sampler = resolve_with_legacy(getattr(args, "sampler_arm", None), args.num_timesteps)
    print(f"[sampler] arm={getattr(args, 'sampler_arm', None)} -> {_sampler}")

    results = {"config": vars(args), "sampler": _sampler, "frames": {}}
    for frame in frames:
        exs = _examples(frame, foreign, hosts, args.fixed_len, args.pdb_dir, nca, ratios)
        exs = [e for e in exs if e["L"] <= args.max_len]   # VRAM sanity cap (no OF3 here); --max-len, was hardcoded 320
        print(f"\n[loc] frame={frame}: {len(exs)} example(s): "
              + ", ".join(f"{e['name']}(L={e['L']},b={e['b']})" for e in exs))
        summ = []
        for ex in exs:
            rows = _run_example(ex, caches[ex["G"]], args.ckpt, lambdas, args.num_designs,
                                args.seed, _sampler, args.feather, out_dir, args.device, nca_G[ex["G"]],
                                deterministic=args.deterministic, seeds=seeds, no_global=args.no_global)
            summ.append(_summarize(ex, rows, lambdas))
        _print_frame(frame, summ, lambdas)
        if frame == "ratio_sweep":
            _print_ratio_trend(summ, lambdas)
        results["frames"][frame] = summ

    (out_dir / "localization_results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\n[loc] wrote {out_dir / 'localization_results.json'}")
    print("[read] localization holds where S-steer is strongly + AND F-drag ≈ 0 / loc-index ≈ 1.")


if __name__ == "__main__":
    main()
