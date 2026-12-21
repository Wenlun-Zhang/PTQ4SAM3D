"""Capture the ss_generator latent (ss_decoder input) and the decoded 64^3 occupancy logits
(ss_decoder output) for N test samples of one model: --mode fp (the floating-point model),
calib (a quantized run's calibrated state only) or recon (calibrated state + reconstructed
checkpoints; --q_config and --run_dir as for the solver). Output: one npz with
z[N,8,16,16,16] fp16 and occ[N,64,64,64] fp16, the input of motivation_figure.py.

    python ./visualization/capture_ss_occupancy.py --mode fp --dataset sa3dao --data_root ./dataset/sa3dao --n 24 --out fp.npz
    python ./visualization/capture_ss_occupancy.py --mode recon --dataset sa3dao --data_root ./dataset/sa3dao --n 24 --out w4a4.npz \
        --q_config ./exp/w4a4.yaml --run_dir ./work_w4a4_sa3dao
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the directory that contains the ptq4sam3d package
from ptq4sam3d.utils.common import load_yaml_config, load_manifest, resolve_benchmark_root, set_random_seed
from ptq4sam3d.solver.run_ptq4sam3d import REPO_ROOT, SEED, build_inference, configure_attention, load_calibrated_state, run_one_sample

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["fp", "calib", "recon"])
    ap.add_argument("--dataset", default="sa3dao"); ap.add_argument("--data_root", default=None)
    ap.add_argument("--q_config", default=None, help="quantization yaml (calib / recon)"); ap.add_argument("--run_dir", default=None, help="run directory with calibrated_state.pt [and recon_weights/] (calib / recon)")
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--start", type=int, default=0); ap.add_argument("--out", required=True); a = ap.parse_args()
    set_random_seed(SEED)
    _, bench = resolve_benchmark_root(REPO_ROOT, a.dataset, a.data_root)
    if a.mode != "fp" and not (a.q_config and a.run_dir):
        raise SystemExit("--mode calib / recon need --q_config and --run_dir")
    qconfig = load_yaml_config(Path(a.q_config)) if a.q_config else {"ptq4sam3d": {"attention": "sdpa"}}
    configure_attention(qconfig)
    inference = build_inference()
    if a.mode != "fp":
        from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference
        from ptq4sam3d.solver.recon import run_reconstruction
        io = Path(a.run_dir)
        quantize_sam3d_inference(inference, qconfig)
        load_calibrated_state(inference, io / "calibrated_state.pt")
        if a.mode == "recon":
            run_reconstruction(quant_inference=inference, qconfig=qconfig, io_cache_path=io, module_names=None,
                           recon_weights_path=io / "recon_weights", train_missing=False, gpr_masks=None)
    dec = inference._pipeline.models["ss_decoder"]
    store = {}
    def hook(_m, args, output):
        store["z"] = args[0].detach().float().cpu().numpy()
        store["occ"] = output.detach().float().cpu().numpy()
    h = dec.register_forward_hook(hook)
    samples = load_manifest(bench)["samples"][a.start: a.start + a.n]
    Z, O, ids = [], [], []
    for i, s in enumerate(samples):
        st = time.time(); store.clear()
        try:
            with torch.no_grad():
                run_one_sample(inference, bench, s, True)
        except Exception as e:  # keep going; record what the decoder saw if it ran
            print(f"[WARN] {s['sample_id']}: {type(e).__name__}: {e}", flush=True)
        if "z" not in store:
            print(f"[SKIP] {s['sample_id']}: decoder not reached", flush=True); continue
        Z.append(store["z"][0].astype(np.float16)); O.append(store["occ"][0, 0].astype(np.float16)); ids.append(s["sample_id"])
        print(f"[OK] {i+1}/{len(samples)} {s['sample_id']} z{store['z'].shape} occ{store['occ'].shape} ({time.time()-st:.0f}s)", flush=True)
    h.remove()
    np.savez_compressed(a.out, z=np.stack(Z), occ=np.stack(O), ids=np.array(ids))
    print(f"[DONE] {len(ids)} samples -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
