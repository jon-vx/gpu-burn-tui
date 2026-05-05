#!/usr/bin/env python3
"""Live TUI dashboard for wilicc/gpu-burn.

Wraps the gpu_burn binary as a subprocess and renders live nvidia-smi metrics
(util, temp, power, mem, clocks, fan) with bars + sparklines, plus a tail of
gpu-burn's own stdout.

Usage:
    cd /path/to/gpu-burn      
    ./gpu_burn_tui.py 60  # run gpu_burn for 60 seconds
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

try:
    import pynvml  # type: ignore
    _PYNVML_OK = True
except ImportError:
    _PYNVML_OK = False

_pynvml_inited = False


def _ensure_pynvml() -> bool:
    global _pynvml_inited
    if not _PYNVML_OK:
        return False
    if not _pynvml_inited:
        try:
            pynvml.nvmlInit()
            _pynvml_inited = True
        except Exception:
            return False
    return True


SPARK = "▁▂▃▄▅▆▇█"
HEAT = ["blue", "bright_blue", "cyan", "bright_cyan", "green", "yellow", "orange1", "red"]
FLAT = "color(240)"  
HISTORY_SECS = 60
POLL_HZ = 5
HISTORY_LEN = HISTORY_SECS * POLL_HZ
RENDER_HZ = 10

BIG_GLYPHS = {
    "0": [" ███ ", "█   █", "█   █", "█   █", " ███ "],
    "1": ["  █  ", " ██  ", "  █  ", "  █  ", " ███ "],
    "2": [" ███ ", "█   █", "  ██ ", " █   ", "█████"],
    "3": [" ███ ", "█   █", "   █ ", "█   █", " ███ "],
    "4": ["█   █", "█   █", "█████", "    █", "    █"],
    "5": ["█████", "█    ", "████ ", "    █", "████ "],
    "6": [" ███ ", "█    ", "████ ", "█   █", " ███ "],
    "7": ["█████", "    █", "   █ ", "  █  ", "  █  "],
    "8": [" ███ ", "█   █", " ███ ", "█   █", " ███ "],
    "9": [" ███ ", "█   █", " ████", "    █", " ███ "],
    ".": ["     ", "     ", "     ", "     ", "  █  "],
    "-": ["     ", "     ", " ███ ", "     ", "     "],
    " ": ["  ", "  ", "  ", "  ", "  "],
}


def render_big(s: str, style: str) -> Text:
    rows = ["", "", "", "", ""]
    for ch in s:
        glyph = BIG_GLYPHS.get(ch, BIG_GLYPHS[" "])
        for i in range(5):
            if rows[i]:
                rows[i] += " "
            rows[i] += glyph[i]
    return Text("\n".join(rows), style=style)

QUERY = [
    "index", "name",
    "utilization.gpu", "utilization.memory",
    "temperature.gpu",
    "power.draw", "power.limit",
    "memory.used", "memory.total",
    "clocks.sm", "clocks.mem",
    "fan.speed",
]

GFLOPS_PER_GPU_RE = re.compile(r"GPU\s+(\d+)[^\n]*?(\d+(?:\.\d+)?)\s*Gflop/?s", re.IGNORECASE)
GFLOPS_GLOBAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*Gflop/?s", re.IGNORECASE)
ERRORS_RE = re.compile(r"errors?[:\s]+(\d+)", re.IGNORECASE)


def sparkline(values, width: int) -> Text:
    """Sparkline as a per-character coloured Text (cool→hot gradient)."""
    vals = list(values)[-width:]
    text = Text(no_wrap=True, overflow="crop")
    if not vals:
        return text
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span < 1e-9:
        for _ in vals:
            text.append(SPARK[0], style=FLAT)
        return text
    last = len(SPARK) - 1
    for v in vals:
        idx = int((v - lo) / span * last)
        text.append(SPARK[idx], style=HEAT[idx])
    return text


@dataclass
class GpuState:
    index: int
    name: str = "?"
    util: float = 0.0
    util_mem: float = 0.0
    temp: float = 0.0
    power: float = 0.0
    power_limit: float = 1.0
    mem_used: float = 0.0
    mem_total: float = 1.0
    clock_sm: float = 0.0
    clock_mem: float = 0.0
    fan: float = 0.0
    mig_uuid: Optional[str] = None     
    parent_idx: int = -1               
    util_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=HISTORY_LEN))
    temp_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=HISTORY_LEN))
    power_hist: Deque[float] = field(default_factory=lambda: collections.deque(maxlen=HISTORY_LEN))


@dataclass
class MigInstance:
    parent_idx: int
    profile: str   
    uuid: str      


MIG_LIST_RE = re.compile(
    r"MIG\s+(\S+)\s+Device\s+\d+:\s+\(UUID:\s+(MIG-[^)]+)\)"
)
MIG_PARENT_RE = re.compile(r"^\s*GPU\s+(\d+):")


def discover_mig() -> List[MigInstance]:
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    except Exception:
        return []
    instances: List[MigInstance] = []
    parent: Optional[int] = None
    for line in out.splitlines():
        pm = MIG_PARENT_RE.match(line)
        if pm:
            parent = int(pm.group(1))
            continue
        mm = MIG_LIST_RE.search(line)
        if mm and parent is not None:
            instances.append(MigInstance(parent_idx=parent, profile=mm.group(1), uuid=mm.group(2)))
    return instances


def poll_mig(uuids: List[str]) -> Dict[str, dict]:
    if not uuids or not _ensure_pynvml():
        return {}
    result: Dict[str, dict] = {}
    for uuid in uuids:
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                sm = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            except Exception:
                sm = 0
            try:
                mc = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
            except Exception:
                mc = 0
            result[uuid] = {
                "mem_used": mem.used / (1024 * 1024),
                "mem_total": max(mem.total / (1024 * 1024), 1.0),
                "clock_sm": float(sm),
                "clock_mem": float(mc),
            }
        except Exception:
            continue
    return result


def _f(s: str) -> float:
    s = s.strip()
    if not s or s == "[N/A]":
        return 0.0
    try:
        return float(s.split()[0])
    except ValueError:
        return 0.0


def poll_smi() -> List[dict]:
    cmd = ["nvidia-smi", f"--query-gpu={','.join(QUERY)}", "--format=csv,noheader,nounits"]
    out = subprocess.check_output(cmd, text=True)
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(QUERY):
            continue
        rows.append({
            "index": int(parts[0]),
            "name": parts[1],
            "util": _f(parts[2]),
            "util_mem": _f(parts[3]),
            "temp": _f(parts[4]),
            "power": _f(parts[5]),
            "power_limit": max(_f(parts[6]), 1.0),
            "mem_used": _f(parts[7]),
            "mem_total": max(_f(parts[8]), 1.0),
            "clock_sm": _f(parts[9]),
            "clock_mem": _f(parts[10]),
            "fan": _f(parts[11]),
        })
    return rows


def temp_color(t: float) -> str:
    if t < 60: return "green"
    if t < 75: return "yellow"
    if t < 85: return "orange1"
    return "red"


def util_color(u: float) -> str:
    if u < 20: return "red"
    if u < 50: return "yellow"
    return "bright_green"


def frac_color(f: float) -> str:
    if f < 0.5: return "green"
    if f < 0.8: return "yellow"
    if f < 0.95: return "orange1"
    return "red"


def gpu_panel(g: GpuState, spark_w: int) -> Panel:
    uc = util_color(g.util)
    tc = temp_color(g.temp)
    pc = frac_color(g.power / g.power_limit)
    mc = frac_color(g.mem_used / g.mem_total)

    bars = Table.grid(expand=True, padding=(0, 1))
    bars.add_column(width=6, no_wrap=True, style="bold dim")
    bars.add_column(ratio=1)
    bars.add_column(width=24, no_wrap=True, justify="right")

    def add(label: str, val: float, total: float, color: str, label_text: str):
        pb = ProgressBar(
            total=max(total, 1e-9),
            completed=max(min(val, total), 0.0),
            complete_style=color,
            finished_style=color,
        )
        bars.add_row(label, pb, Text.from_markup(label_text))

    add("UTIL",  g.util,     100.0,           uc, f"[bold {uc}]{g.util:5.1f}%[/]")
    add("TEMP",  g.temp,     100.0,           tc, f"[bold {tc}]{g.temp:5.1f}°C[/]")
    add("POWER", g.power,    g.power_limit,   pc, f"[bold {pc}]{g.power:5.1f}W[/] [dim]/ {g.power_limit:.0f}W[/]")
    add("MEM",   g.mem_used, g.mem_total,     mc, f"[bold {mc}]{g.mem_used/1024:5.2f}[/]/[dim]{g.mem_total/1024:.2f} GiB[/]")

    sw = max(spark_w, 10)
    sparks = Table.grid(expand=True, padding=(0, 1))
    sparks.add_column(width=6, no_wrap=True, style="dim")
    sparks.add_column(ratio=1, no_wrap=True, overflow="crop")
    sparks.add_row("util",  sparkline(g.util_hist,  sw))
    sparks.add_row("temp",  sparkline(g.temp_hist,  sw))
    sparks.add_row("power", sparkline(g.power_hist, sw))

    info = Text.assemble(
        ("SM ", "dim"),       (f"{g.clock_sm:.0f} MHz", "cyan"),
        ("   MEM ", "dim"),   (f"{g.clock_mem:.0f} MHz", "cyan"),
        ("   FAN ", "dim"),   (f"{g.fan:.0f}%", "cyan"),
        ("   memutil ", "dim"), (f"{g.util_mem:.0f}%", "cyan"),
    )

    body = Group(bars, Text(""), sparks, Text(""), info)
    return Panel(body, title=f"[bold]GPU {g.index}[/] · [white]{g.name}[/]", border_style=tc)


class Burn:
    def __init__(self, argv: List[str], cwd: str):
        self.argv = argv
        self.cwd = cwd
        self.proc: Optional[subprocess.Popen] = None
        self.lines: Deque[str] = collections.deque(maxlen=400)
        self.gflops_per_gpu: Dict[int, str] = {}
        self.gflops_global: Optional[str] = None
        self.errors: int = 0
        self.started: Optional[float] = None
        self.exit_code: Optional[int] = None
        self._lock = threading.Lock()

    def _resolve_bin(self) -> str:
        binname = self.argv[0]
        path = shutil.which(binname)
        if path:
            return path
        local = os.path.join(self.cwd or ".", binname)
        if os.path.isfile(local) and os.access(local, os.X_OK):
            return os.path.abspath(local)
        raise FileNotFoundError(
            f"could not find {binname!r} on PATH or in {self.cwd!r}; "
            f"pass --burn-dir or --burn-bin"
        )

    def start(self):
        path = self._resolve_bin()
        cmd = [path] + self.argv[1:]
        if shutil.which("stdbuf"):
            cmd = ["stdbuf", "-o0", "-e0"] + cmd
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0,
        )
        self.started = time.time()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        assert self.proc and self.proc.stdout
        buf = b""
        while True:
            chunk = self.proc.stdout.read(256)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()  
            for raw in parts:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self._ingest(line)
        if buf.strip():
            self._ingest(buf.decode("utf-8", errors="replace").strip())
        self.exit_code = self.proc.wait()

    def _ingest(self, line: str) -> None:
        with self._lock:
            self.lines.append(line)
            m = GFLOPS_PER_GPU_RE.search(line)
            if m:
                self.gflops_per_gpu[int(m.group(1))] = m.group(2)
            else:
                m = GFLOPS_GLOBAL_RE.search(line)
                if m and "Gflop" in line:
                    self.gflops_global = m.group(1)
            m = ERRORS_RE.search(line)
            if m:
                try:
                    self.errors = max(self.errors, int(m.group(1)))
                except ValueError:
                    pass

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGINT)
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


def _gflops_total(burn: Burn) -> Optional[float]:
    if burn.gflops_per_gpu:
        try:
            return sum(float(v) for v in burn.gflops_per_gpu.values())
        except ValueError:
            return None
    if burn.gflops_global is not None:
        try:
            return float(burn.gflops_global)
        except ValueError:
            return None
    return None


def _gflops_color(g: Optional[float]) -> str:
    if g is None or g <= 0:
        return "color(240)"
    if g < 5_000:
        return "bright_blue"
    if g < 15_000:
        return "bright_cyan"
    if g < 30_000:
        return "bright_green"
    if g < 60_000:
        return "yellow"
    return "bright_red"


def header_panel(burn: Burn) -> Panel:
    elapsed = time.time() - burn.started if burn.started else 0.0
    mins, secs = divmod(int(elapsed), 60)

    gflops = _gflops_total(burn)
    if gflops is None:
        big_str = "----"
        big_style = "bold color(240)"
    else:
        big_str = f"{gflops:.0f}"
        big_style = f"bold {_gflops_color(gflops)}"
    big = render_big(big_str, style=big_style)

    if burn.is_running():
        phase = int(time.time() * 3) % 4
        pulse_ch = ["⬤", "●", "⬤", "●"][phase]
        pulse_style = ["bold bright_red", "bold red", "bold bright_red", "bold red3"][phase]
        state_markup = f"[{pulse_style}]{pulse_ch}[/] [bold bright_red]RUNNING[/]"
    elif burn.exit_code is not None:
        ok = burn.exit_code == 0 and burn.errors == 0
        state_markup = (
            f"[bold {'bright_green' if ok else 'red'}]■ EXITED ({burn.exit_code})[/]"
        )
    else:
        state_markup = "[dim]…[/]"

    err_color = "red" if burn.errors else "bright_green"
    status = Text.from_markup(
        f"\n"
        f"  {state_markup}\n"
        f"  [dim]elapsed[/]  [bold]{mins:02d}:{secs:02d}[/]\n"
        f"  [dim]errors[/]   [bold {err_color}]{burn.errors}[/]\n"
        f"  [dim]Gflop/s   ·   Ctrl-C to quit[/]"
    )

    grid = Table.grid(padding=(0, 3), expand=True)
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1)
    grid.add_row(big, status)

    return Panel(grid, border_style="bright_blue", title="[bold]gpu-burn[/]", padding=(0, 1))


def burn_output_panel(burn: Burn, max_lines: int) -> Panel:
    with burn._lock:
        tail = list(burn.lines)[-max_lines:]
    body = Text("\n".join(tail) if tail else "(no output yet)",
                style="" if tail else "dim", no_wrap=False, overflow="crop")
    return Panel(body, title="[bold]gpu-burn output[/]", border_style="dim")


def main():
    ap = argparse.ArgumentParser(
        description="Live TUI dashboard for wilicc/gpu-burn",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Tip: run from the gpu-burn build dir, or pass --burn-dir, "
               "so gpu_burn can find compare.ptx.",
    )
    ap.add_argument("burn_args", nargs=argparse.REMAINDER,
                    help="Arguments forwarded to gpu_burn (e.g. -- 60, or -- -d 120)")
    ap.add_argument("--burn-dir", default=os.environ.get("GPU_BURN_DIR", "."),
                    help="Directory containing gpu_burn + compare.ptx (default: cwd)")
    ap.add_argument("--burn-bin", default="gpu_burn",
                    help="Name of the gpu-burn binary (default: gpu_burn)")
    args = ap.parse_args()

    forwarded = [a for a in args.burn_args if a != "--"]
    burn = Burn([args.burn_bin] + forwarded, cwd=args.burn_dir)

    try:
        rows = poll_smi()
    except FileNotFoundError:
        print("nvidia-smi not found on PATH — is this an NVIDIA box?", file=sys.stderr)
        sys.exit(2)
    except subprocess.CalledProcessError as e:
        print(f"nvidia-smi failed: {e}", file=sys.stderr)
        sys.exit(2)

    parents_by_idx = {r["index"]: r for r in rows}
    mig_instances = discover_mig()

    if mig_instances and not _PYNVML_OK:
        print(
            "warning: MIG instances detected but pynvml is not installed — "
            "per-instance memory and clocks will be blank.\n"
            "  fix: pip install nvidia-ml-py",
            file=sys.stderr,
        )
        time.sleep(1.5)  

    gpus: Dict[int, GpuState] = {}
    if mig_instances:
        for i, mig in enumerate(mig_instances):
            parent = parents_by_idx.get(mig.parent_idx, {})
            parent_name = parent.get("name", "GPU")
            gpus[i] = GpuState(
                index=i,
                name=f"{parent_name} · MIG {mig.profile}",
                mig_uuid=mig.uuid,
                parent_idx=mig.parent_idx,
            )
    else:
        for r in rows:
            gpus[r["index"]] = GpuState(
                index=r["index"], name=r["name"], parent_idx=r["index"]
            )

    try:
        burn.start()
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)

    console = Console()
    stop_flag = threading.Event()

    def poller():
        while not stop_flag.is_set():
            try:
                parent_rows = poll_smi()
                parents = {r["index"]: r for r in parent_rows}
                mig_uuids = [g.mig_uuid for g in gpus.values() if g.mig_uuid]
                mig_data = poll_mig(mig_uuids) if mig_uuids else {}

                for g in gpus.values():
                    parent = parents.get(g.parent_idx)
                    if parent is None:
                        continue
                    g.temp = parent["temp"]
                    g.power = parent["power"]
                    g.power_limit = parent["power_limit"]
                    g.fan = parent["fan"]
                    g.clock_sm = parent["clock_sm"]
                    g.clock_mem = parent["clock_mem"]

                    if g.mig_uuid:
                        m = mig_data.get(g.mig_uuid)
                        if m:
                            g.mem_used = m["mem_used"]
                            g.mem_total = m["mem_total"]
                        g.util = 0.0
                        g.util_mem = 0.0
                    else:
                        g.util = parent["util"]
                        g.util_mem = parent["util_mem"]
                        g.mem_used = parent["mem_used"]
                        g.mem_total = parent["mem_total"]

                    g.util_hist.append(g.util)
                    g.temp_hist.append(g.temp)
                    g.power_hist.append(g.power)
            except Exception:
                pass
            stop_flag.wait(1.0 / POLL_HZ)

    threading.Thread(target=poller, daemon=True).start()

    def render() -> Layout:
        gpu_list = [gpus[i] for i in sorted(gpus)]
        n = max(len(gpu_list), 1)
        cols = 1 if n == 1 else 2
        cw = max(console.size.width, 80)
        spark_w = max(20, cw // cols - 32)

        gpu_grid = Table.grid(expand=True, padding=(0, 1))
        for _ in range(cols):
            gpu_grid.add_column(ratio=1)
        for i in range(0, n, cols):
            row_panels = [gpu_panel(g, spark_w) for g in gpu_list[i:i + cols]]
            while len(row_panels) < cols:
                row_panels.append(Text(""))
            gpu_grid.add_row(*row_panels)

        layout = Layout()
        layout.split_column(
            Layout(header_panel(burn), size=7, name="header"),
            Layout(gpu_grid, name="gpus"),
            Layout(burn_output_panel(burn, max_lines=10), size=12, name="output"),
        )
        return layout

    try:
        with Live(render(), console=console, refresh_per_second=RENDER_HZ, screen=True) as live:
            while burn.is_running():
                live.update(render())
                time.sleep(1.0 / RENDER_HZ)
            for _ in range(int(RENDER_HZ * 3)):
                live.update(render())
                time.sleep(1.0 / RENDER_HZ)
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        burn.stop()


if __name__ == "__main__":
    main()
