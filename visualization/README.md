# Visualization

`render_prediction.py` turns one prediction (a `predictions/<sample_id>` directory of any run, or a glb file) into one image of the predicted mesh with a fixed camera and the mesh's vertex colours, so the images of different runs for the same sample are directly comparable. Run it from the PTQ4SAM3D directory in the `ptq4sam3d` environment:

```bash
CUDA_VISIBLE_DEVICES=0 python ./visualization/render_prediction.py \
./run_quant_w4a4_sa3dao/predictions/sample_0059_sa3dao_0060_crate_1 \
--out crate_w4a4.png
```

`--view front34,side,top` renders one tile per view (`front34`, `front`, `side`, `back34`, `top`); `--tile` sets the tile size in px (default 512).

`capture_ss_occupancy.py` and `motivation_figure.py` are the scripts behind the paper's motivation figure; their usage is in their docstrings.
