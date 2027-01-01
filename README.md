# TRELLIS v1 on Google Colab (Tesla T4 — Clean Edition)

[Open In Colab](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2Fgithub%2FYOUR_USERNAME%2Ftrellis-v1-colab-t4%2Fblob%2Fmain%2FTRELLIS_T4_Clean.ipynb)

A clean, tested Google Colab notebook to run **[Microsoft TRELLIS v1](https://github.com/microsoft/TRELLIS)** (single-image and multi-image to 3D) on a free **NVIDIA Tesla T4 GPU (16 GB VRAM, SM 7.5)** using Colab's **Python 3.13** runtime—without Conda, CUDA 11.8 downgrades, `flash-attn`, or fragile `xformers` wheels.

## Highlights

- **Single consistent stack:** PyTorch `2.7.0+cu128` + official PyPI `cumm-cu126` / `spconv-cu126` (prebuilt `cp313` wheels with T4 SM 7.5 kernels).
- **Native PyTorch SDPA:** Patches `full_attn.py`, `windowed_attn.py`, and `serialized_attn.py` directly so sparse and dense attention run natively on T4 via `F.scaled_dot_product_attention`.
- **Google Drive caching (~4.5 GB total):** Saves the 3 compiled rasterizer `.whl` files, `TRELLIS-image-large`, and `dinov2_vitl14_reg4_pretrain.pth` so future sessions skip compilation and 4.4 GB of re-downloads.
- **RAM-safe background removal:** Uses `u2netp` on CPU (`CPUExecutionProvider`) to prevent Colab system-RAM crashes.
- **Interactive quality sliders:** Control `MODE` (`single` / `multi`), `SS_STEPS`, `SLAT_STEPS`, `SIMPLIFY` (`0.0` = zero decimation), `TEXTURE_SIZE` (`512`–`4096`), and optional raw mesh (`.glb`) / Gaussian (`.ply`) export.

## Google Drive Cache Layout (~4.5 GB)

When `USE_DRIVE_CACHE = True`, everything is stored under `MyDrive/TRELLIS_cache/`:

| Item | Size | Purpose |
| :--- | :--- | :--- |
| `wheels/` (`nvdiffrast`, `diffoctreerast`, `diff_gaussian_rasterization`) | ~50–100 MB | Skips CUDA extension compilation on future sessions |
| `TRELLIS-image-large/` | ~3.30 GB | Skips Hugging Face model re-downloads |
| `torch_hub/` (`dinov2_vitl14_reg4_pretrain.pth`) | ~1.13 GB | Skips DINOv2 re-download |

Heavy temporary packages (`torch`, `spconv`, `cuda-toolkit-12-8`, `rembg`) stay on Colab's local disk to save Drive quota.

## How to Run

1. Open `TRELLIS_T4_Clean.ipynb` in Google Colab.
2. Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save**.
3. Run cells in this exact order:
   - **Cell 1** — Mount Drive, configure paths & environment.
   - **Cell 2** — Install stack and compile (first run) or install cached wheels from Drive (subsequent runs).
   - **Runtime → Restart session**
   - **Cell 1** — Reload environment variables after restart.
   - **Cell 3** — Verify imports + run a real `spconv` GPU smoke test on the T4.
   - **Cell 4** — Upload input image(s) and remove background.
   - **Cell 5** — Generate `.glb` (and optional raw mesh / Gaussian `.ply`) with sliders.
   - **Cell 6** — Download outputs.

> **Next-day runs:** Colab resets the VM between sessions, so repeat the same order starting from **Cell 1 → Cell 2**—Cell 2 skips compilation and installs your cached `.whl` files directly from Drive.

## Getting High-Quality 3D Models

- **Never upload a full multi-view turnaround sheet as one image.** TRELLIS treats the entire sheet as one scene and generates disconnected floating pieces while wasting voxel and texture resolution.
  - For **`MODE = 'multi'`**: Crop `front.png`, `side.png`, `back.png`, and `top.png` into **separate square PNGs** (no text labels, color palettes, or detail inset boxes) and upload all of them in Cell 4.
  - For **`MODE = 'single'`**: Upload **one clean view** (Side or 3/4 view).
- **Reduce mesh decimation:** The default `simplify=0.95` throws away 95% of triangles. Use `SIMPLIFY = 0.0` (raw) or `0.25–0.50` for much sharper horns, spikes, fins, and edges.
- **Increase sampling steps & texture size:** `SS_STEPS = 25–30`, `SLAT_STEPS = 25–30`, and `TEXTURE_SIZE = 2048` (drop back to `1024` if T4 hits out-of-memory during UV baking).

---

## Troubleshooting: Every Error & Its Solution

| Error / Symptom | Root Cause | Solution |
| :--- | :--- | :--- |
| `RuntimeError: The detected CUDA version (13.0) mismatches PyTorch (12.8)` (or vice versa) | Colab's base image ships `nvcc 13.0` / newer `torch cu130`, or a helper `pip install` overwrote pinned PyTorch. | Install `cuda-toolkit-12-8`, point `CUDA_HOME=/usr/local/cuda-12.8`, and pin/verify `torch==2.7.0+cu128` (`torch.version.cuda == '12.8'`) before compiling wheels. |
| `ERROR: No matching distribution found for xformers==0.0.30` | `xformers==0.0.30` has no Python 3.13 wheel. | Remove `xformers` completely and use native PyTorch `sdpa` instead. |
| `ImportError: libnvrtc-builtins.so.12.8: cannot open shared object file` | PyTorch's pip-installed `nvidia/*/lib` folder wasn't registered with the dynamic linker before importing `spconv`. | Preload `nvidia/cuda_nvrtc/lib/libnvrtc*.so*` via `ctypes.CDLL(..., RTLD_GLOBAL)` and add `site-packages/nvidia/*/lib` to `/etc/ld.so.conf.d/nvidia-pip.conf` + run `ldconfig`. |
| `undefined symbol: _ZN3c106detail14torchCheckFail...` when importing rasterizers | `torch` was downgraded/changed after compiling `nvdiffrast`, `diffoctreerast`, or `diff_gaussian_rasterization` (ABI mismatch). | Keep `torch==2.7.0+cu128` consistent across compiling and running, or rebuild the `.whl` files against the active `torch` version. |
| `diff_gaussian_rasterization` build fails (`glm.hpp` missing) | Git submodule `third_party/glm` was missing/empty. | Clone `https://github.com/g-truc/glm.git` into `third_party/glm` before running `python setup.py bdist_wheel` with `MAX_JOBS=1`. |
| `ModuleNotFoundError: No module named 'ninja'` / `'rembg'` / `'pyvista'` | Missing runtime dependencies when skipping `setup.sh --basic`. | Install `ninja`, `rembg`, `onnxruntime`, `easydict`, `trimesh`, `xatlas`, `imageio`, `tqdm`, `pyvista`, `pymeshfix`, `igraph`, and `utils3d`. |
| `OSError: _torchaudio.abi3.so: undefined symbol` or `ModuleNotFoundError: open3d` | `trellis/pipelines/__init__.py` imports unused `trellis_text_to_3d`, which triggers `CLIPTextModel` → `torchaudio` → `open3d`. | Comment out `from .trellis_text_to_3d import TrellisTextTo3DPipeline` in `trellis/pipelines/__init__.py` and set `transformers.utils.import_utils.is_torchaudio_available = lambda: False`. |
| `ValueError: Unknown attention module: sdpa` or `No module named 'flash_attn'` | TRELLIS sparse attention modules only check `xformers` and `flash_attn` by default. | Patch `elif ATTN == 'sdpa':` using `torch.nn.functional.scaled_dot_product_attention` into `full_attn.py`, `windowed_attn.py`, and `serialized_attn.py`, and set `sparse_mod.ATTN = 'sdpa'`. |
| `401 Client Error: Repository Not Found for url: https://huggingface.co/ckpts/.../.json` | **Misleading error!** `trellis/pipelines/base.py` wraps `models.from_pretrained(f"{path}/{v}")` in a bare `except:` that swallows the real error (like `Unknown attention module: sdpa` or missing `spconv` lib) and falls back to `ckpts/...` as a Hugging Face repo ID. | Check the **first** exception printed right above `During handling of the above exception` (`ValueError`, `ImportError`, `CalledProcessError`, etc.) and fix that root error. Also pre-download the model locally with `snapshot_download`. |
| `CUDA error: no kernel image is available` (`your gpu arch (7, 5) isn't compiled in prebuilt`) | Unofficial `fafraob/spconv_cu128` wheels omit Turing SM 7.5 (Tesla T4). | Replace with official PyPI **`cumm-cu126` + `spconv-cu126`** (`--no-deps --force-reinstall`), which include prebuilt `cp313` + SM 7.5 kernels. |
| `fatal error: tensorview/pybind_utils.h: No such file or directory` (`cumm` JIT fails) | `cumm` attempted to JIT-build `core_cc` without bundled headers (or `CUMM_DISABLE_JIT` wasn't `'1'`). | Remove leftover `site-packages/cumm` and `spconv` folders, force-reinstall official `cumm-cu126` + `spconv-cu126`, and keep `CUMM_DISABLE_JIT='1'` and `SPCONV_DISABLE_JIT='1'`. |
| Cell 4 crashes / disconnects during background removal | `birefnet-general-lite` on `onnxruntime` exceeds Colab's free system RAM limit. | Switch to `u2netp` with `providers=['CPUExecutionProvider']` and `MAX_SIDE = 1024`. |
| `SyntaxError` on `verify_torch_cu128` line in Cell 2 | Unescaped single quotes inside an `f'...'` string (`'12.8'`). | Use double quotes outside: `run(f"{PY} -c \"import torch; assert torch.version.cuda == '12.8', torch.__version__\"", 'verify_torch_cu128')`. |
| `RuntimeError: Found no NVIDIA driver on your system` | Colab connected to a CPU runtime or a stale VM lost its GPU attachment. | Check `!nvidia-smi`. If missing, run **Runtime → Disconnect and delete runtime**, verify **T4 GPU** is selected under **Change runtime type**, and reconnect. |
| Generated 3D model is 4 flat floating pieces / low detail | Full turnaround reference sheet uploaded as a single image + `simplify=0.95` decimates 95% of triangles. | Crop views into separate PNGs for `MODE = 'multi'` (or 1 clean view for `single`), lower `SIMPLIFY` to `0.0–0.50`, and raise `SS_STEPS`/`SLAT_STEPS` to `25–30`. |

## License

This notebook is released under the **MIT License**.

- **Microsoft TRELLIS** code and model weights are licensed under the MIT License.
- **`nvdiffrast`** is governed by NVIDIA's own license—check it before any commercial use.
