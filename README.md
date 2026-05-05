# gpu-burn-tui

**WARNING**: Not finished, feel free to pull request. 

A live TUI dashboard for [wilicc/gpu-burn](https://github.com/wilicc/gpu-burn).

Wraps the `gpu_burn` binary as a subprocess and renders real-time NVIDIA GPU
metrics — utilization, temperature, power, memory, clocks, fan — with bars and
sparklines, alongside a tail of `gpu-burn`'s own output.

## Features

- Per-GPU panels with progress bars
- Color coded thresholds (cool -> hot gradient for temp/power/util)
- Big Gflop/s readout in the header, parsed live from `gpu-burn` stdout
- MIG (Multi-Instance GPU) support via `pynvml`

## Requirements

- An NVIDIA GPU with `nvidia-smi` on `$PATH`
- Python 3.8+
- A built `gpu_burn` binary from [wilicc/gpu-burn](https://github.com/wilicc/gpu-burn)
- Python packages:
  ```
  pip install rich
  pip install nvidia-ml-py   # optional, only needed for MIG
  ```

## Usage

Put binary inside the gpu-burn dir

```bash
cd /path/to/gpu-burn
/path/to/gpu_burn_tui.py 60          # burn for 60 seconds
```


Press `Ctrl-C` to quit.
