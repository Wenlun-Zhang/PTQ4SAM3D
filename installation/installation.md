# Installation Guideline

Every command below is run from the root of this repository (the directory
that contains this `installation/` folder); the blocks can be pasted as they
are.

## 1. Prerequisites

* Linux x86-64, `conda` or `mamba`, `git`, a C/C++ compiler (`gcc`/`g++`
  ≥ 9) for the CUDA extensions.
* An NVIDIA GPU with ≥ 32 GB of memory. Validated on the RTX A6000 (48 GB,
  `sm_86`, driver 550.144; section 3.1) and the RTX 5090 (32 GB, `sm_120`,
  driver 580; section 3.2). The RTX 3090 (24 GB, `sm_86`, driver 580;
  section 3.2) is validated for inference only (the deployed models and the
  floating-point baseline); other GPUs: section 3.3.
* RTX A6000: NVIDIA driver ≥ 530 (CUDA 12.1 stack). The CUDA toolkit itself
  is installed into the conda environment (`nvcc` 12.1 comes with the
  upstream environment file); no system CUDA is required.
* RTX 5090 / RTX 3090: NVIDIA driver ≥ 570 and a CUDA 12.8 toolkit (`nvcc`)
  on the system, which builds the CUDA extensions.
* Disk: ~20 GB for the environment, 12 GB for the FP checkpoints, 2-3 GB per
  deployed checkpoint file, 8 GB for SA-3DAO, ~390 GB raw (1 GB after
  extraction) for ADT (optional).
* Network access to GitHub (code, the DINOv2 weights via `torch.hub`),
  Hugging Face (SAM 3D Objects checkpoints, MoGe) and PyPI.

## 2. Code

```bash
# SAM 3D Objects, unmodified, pinned to the commit PTQ4SAM3D was developed and validated against
git clone https://github.com/facebookresearch/sam-3d-objects.git sam-3d-objects
git -C sam-3d-objects checkout f91db41     # 2026-06-02, "SA-3DAO Release - README Update (#190)"

# CUTLASS headers (v3.5.1) for the INT4 / INT8 tensor-core GEMMs; header-only, built on first use
git clone --depth 1 --branch v3.5.1 https://github.com/NVIDIA/cutlass.git third_party/cutlass
```

Both can live elsewhere: `SAM3D_ROOT=<dir>` and `CUTLASS_PATH=<dir>` (the
directory that contains `include/`) override the defaults.

## 3. Python Environment

The reference environment is the upstream SAM 3D Objects environment
(python 3.11, torch 2.5.1 / CUDA 12.1) plus Triton 3.3.1, the version all
PTQ4SAM3D kernels are validated on (section 3.1). The RTX 5090 needs CUDA
12.8 and therefore the torch 2.7.1 build, which ships the same Triton 3.3.1
(section 3.2).

### 3.1 RTX A6000 (validated): upstream environment + Triton 3.3.1

This is the upstream `doc/setup.md` recipe followed by two PTQ4SAM3D-specific
steps. Build it on a machine with a GPU (PyTorch3D compiles CUDA code).

```bash
cd sam-3d-objects                       # the official steps run inside the checkout

# upstream environment (python 3.11, CUDA 12.1 toolkit, compilers)
conda env create -f environments/default.yml -n ptq4sam3d
conda activate ptq4sam3d

export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"
pip install -e '.[dev]'                 # torch 2.5.1+cu121, torchvision 0.20.1, hydra, lightning, ...
pip install -e '.[p3d]'                 # pytorch3d 0.7.8 (two-step install, see upstream setup.md)
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'           # kaolin 0.17.0, spconv-cu121 2.3.8, xformers 0.0.28.post3, warp, moge, open3d, ...
./patching/hydra                        # upstream patch of hydra (facebookresearch/hydra#2863)
cd ..

# PTQ4SAM3D step 1: Triton 3.3.1 (torch 2.5.1 ships 3.1.0; the kernels need 3.3)
pip install --no-deps triton==3.3.1

# PTQ4SAM3D step 2: xformers 0.0.28.post3 predates Triton 3.3 and assigns JITFunction.src directly;
# MoGe's DINOv2 imports xformers.ops, so patch the one function (4 lines, idempotent check inside)
patch -N -d "$(python -c 'import xformers, os; print(os.path.dirname(xformers.__file__))')" -p1 < installation/xformers_vararg_kernel.patch

# PTQ4SAM3D extras (metrics / tables; some are already present). pyarrow is pinned because
# the 26.x wheels need numpy >= 2 and crash on import in this numpy 1.26 environment
pip install pandas pyyaml trimesh scipy 'huggingface-hub[cli]<1.0' 'pyarrow<26'
```

The versions that matter are pinned by the commands above (torch 2.5.1+cu121,
Triton 3.3.1, xformers 0.0.28.post3, spconv-cu121 2.3.8, kaolin 0.17.0); the
remaining packages resolve freely.

Notes:

* `pip` ends with a harmless "dependency resolver" warning about version
  conflicts among upstream's own pins.
* `flash_attn` is listed by upstream but its wheel does not load on
  glibc < 2.32 machines; nothing in PTQ4SAM3D needs it (the sparse attention
  backend defaults to `sdpa`, the deployed model has its own kernel). Ignore
  an import failure of `flash_attn`.
* `PIP_EXTRA_INDEX_URL` / `PIP_FIND_LINKS` are needed only during the
  installs above.

### 3.2 RTX 5090 (validated): torch 2.7.1 + CUDA 12.8

The upstream CUDA 12.1 environment does not run on the RTX 5090 (`sm_120`).
This recipe installs torch 2.7.1+cu128 and builds the CUDA extensions with
the system CUDA 12.8 toolkit. `installation/requirements_rtx5090.txt` is
upstream's `requirements.txt` with the CUDA 12.1 packages replaced by their
cu128 counterparts (the list of changes is in its header).

```bash
export CUDA_HOME=/usr/local/cuda-12.8   # the system CUDA 12.8 toolkit
export TORCH_CUDA_ARCH_LIST="12.0"

conda create -y -n ptq4sam3d -c conda-forge --override-channels python=3.11 pip
conda activate ptq4sam3d

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu128"
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.1_cu128.html"
pip install -r installation/requirements_rtx5090.txt
FORCE_CUDA=1 pip install --no-build-isolation "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
pip install --no-build-isolation "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"
pip install --no-deps -e ./sam-3d-objects    # --no-deps: its metadata still pins the CUDA 12.1 packages
(cd sam-3d-objects && ./patching/hydra)

# xformers 0.0.31 dispatches its FA3 kernels on sm_120, for which the wheel has none:
# rule FA3 out there (dispatch falls back to FA2 / CUTLASS)
patch -N -d "$(python -c 'import xformers, os; print(os.path.dirname(xformers.__file__))')" -p1 < installation/xformers_fa3_sm120.patch
```

Notes:

* `pip check` lists the upstream packages replaced or left out above;
  ignore those lines.
* RTX 3090 (`sm_86`): the same recipe with `TORCH_CUDA_ARCH_LIST="8.6"`
  (`"8.6;12.0"` on a machine with both cards). Inference fits in its 24 GB
  (peak 19.2 GiB on SA-3DAO); the quantization stages were not run on it.
* The first run of the Triton kernels compiles their autotuning
  configurations (cached under `~/.triton/cache`), so the first run of
  `deploy/tests/test_int8_attn.py` takes much longer than later ones.

### 3.3 Other GPUs

Other NVIDIA GPUs with ≥ 32 GB of memory should work with the recipe that
matches their CUDA version: section 3.1 for cards CUDA 12.1 supports, section
3.2 for newer ones, with `TORCH_CUDA_ARCH_LIST` set to the card's compute
capability. They have not been validated. The deployed W4A4 model uses INT4
tensor cores on `sm_80` / `sm_86` / `sm_89` and CUTLASS's INT8 instance on
`sm_90` and newer; the choice is automatic.

## 4. SAM 3D Objects Checkpoints

Request access to the model on Hugging Face
(https://huggingface.co/facebook/sam-3d-objects), log in once
(`hf auth login`), then:

```bash
hf download --repo-type model --local-dir sam-3d-objects/checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects
mv sam-3d-objects/checkpoints/hf-download/checkpoints sam-3d-objects/checkpoints/hf
rm -rf sam-3d-objects/checkpoints/hf-download
```

`sam-3d-objects/checkpoints/hf/` then holds `pipeline.yaml`, one yaml and one `.ckpt` per
model (11.6 GB). The FP baseline, calibration and the packing of deployed
checkpoints read it. DINOv2 (via `torch.hub`, GitHub) and MoGe
(`Ruicheng/moge-vitl`, Hugging Face) are downloaded on first use into
`~/.cache/torch/hub` and `~/.cache/huggingface`; a transient
`HTTPError 504` from GitHub on first load is a known hiccup — re-run.
