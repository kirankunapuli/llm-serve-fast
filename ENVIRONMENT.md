# Bench environment

The state of the machine the numbers in `results/` were produced on, and how to keep the
disk from filling up again. Both engines were re-verified on 2026-12-03 after a disk cleanup.

## Host

- Windows 11 with WSL2 Ubuntu 24.04 (default distro `Ubuntu`, version 2)
- GPU: NVIDIA GeForce RTX 3090, 24 GiB, driver 621.40
- Python 3.12.3 (`/usr/bin/python3.12`), venvs created with `python3 -m venv`

## Engine environments

Two venvs, both gitignored, both required by `LAB.md`. The engines pin incompatible
torch builds, so they cannot share one environment.

| | `.venv` (vLLM) | `.venv-sglang` (SGLang) |
|---|---|---|
| Engine | `vllm 0.34.0` | `sglang 1.0.0` |
| torch | `2.14.0+cu130` | `2.14.1+cu130` |
| system site packages | yes | no |
| size on disk | 904 MB | 582 MB |

Rebuild with the commands in `LAB.md` section 2. Total ~1.5 GB; treat them as derived
artifacts and delete them before archiving or moving the repo.

## Checkpoint

`../llm-think-small/out/reasoning-v2/merged` (9.6 GB) is the served checkpoint, kept
outside this repo. The archived test split referenced by `LAB.md` lives in the Hugging
Face dataset cache.

## Verification

Import, CUDA, serving-class, and unit-test checks, no server started and no weights loaded:

```bash
for v in .venv .venv-sglang; do
  $v/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
done
.venv/bin/python -c "import vllm; from vllm.entrypoints.openai.api_server import build_app; print(vllm.__version__)"
.venv-sglang/bin/python -c "import sglang; from sglang import Engine; print(sglang.__version__)"
.venv/bin/python -m unittest test_serve_bench test_simulate
```

Last run: both engines imported cleanly, both saw the 3090 with a working BF16 matmul,
the serving entry points loaded, and 4 unit tests passed.

## Disk budget

The WSL virtual disk is a single `ext4.vhdx` under
`%LOCALAPPDATA%\Packages\CanonicalGroupLimited.Ubuntu_79rhkp1fndgsc\LocalState\`.
It grows to fit whatever is written and **does not shrink when files are deleted inside
WSL**, so deleting a checkpoint or a venv frees no space on the Windows drive until the
disk is compacted.

Current: 55 GB allocated, ~53 GB used. Before the cleanup it was 118 GB.

### Compact after deleting large files inside WSL

`wsl --manage Ubuntu --set-sparse true` is disabled by Microsoft as unsafe, so compact
manually. Close everything in WSL first, then from an elevated prompt:

```
wsl --shutdown
diskpart
select vdisk file="C:\Users\<you>\AppData\Local\Packages\CanonicalGroupLimited.Ubuntu_79rhkp1fndgsc\LocalState\ext4.vhdx"
attach vdisk readonly
compact vdisk
detach vdisk
exit
```

### What is safe to delete

Regenerable, no reprocurement cost: `~/.cache/pip`, `~/.cache/huggingface`,
`~/.cache/uv`, `~/.triton`, `/tmp/torchinductor_*`, `__pycache__`.

Costly, re-download required: the engine venvs (1.5 GB), the merged checkpoint (9.6 GB),
Ollama or other model blobs, and the dataset cache. Measure before deleting these.
