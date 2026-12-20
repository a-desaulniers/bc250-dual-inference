# Dual BC-250 Qwen4-35B-A3B, UD-IQ4_XS Inference using llama.cpp ``ggml-rpc-server``

Qwen4-35B-A3B split across two AMD BC-250 boards (salvaged PS5-APU mining boards), running llama.cpp on Vulkan with the second board connected over gigabit Ethernet.

**47.8 tok/s generation · 412 tok/s prompt processing · 128K context**

![Where the time goes per generated token](docs/img/token-time.svg)

Measured on a short prompt (about 52 tok/s, so 19.2 ms per token). The boards take turns, so the parts add up: about 80% is GPU work and 13% is the gigabit link. The single largest operation is the main board's vocabulary output (a 248K-row matrix, checked for every token and every draft). GPU times come from llama.cpp's Vulkan profiler (`GGML_VK_PERF_LOGGER=1`) on each board. Network time comes from the interface byte counters, and "round trips, sync, CPU" is what remains of the measured total.

## Results

| Metric | Value |
|---|---|
| Generation | **47.8 tok/s** (128K context) |
| Prompt processing | **412 tok/s** |
| Speculative decoding | MTP, 2 draft tokens, about 60% acceptance |
| Chip power, working | about 75 W (main board) |
| Chip power, idle | about 53 W (main board, GPU clock locked) |
| Network traffic | 438 KB per generated token, about 17% of 1 GbE |

Measured with llama.cpp `llama-server` and a fixed benchmark prompt (about 6K tokens of prompt, three generation runs averaged) using [`bench/bench.py`](bench/bench.py).

### Standard benchmark (`llama-bench`)

| Test | tok/s |
|---|---|
| pp512 | **451 ± 2.5** |
| tg128 | **47.6 ± 0.5** |

```bash
llama-bench -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --rpc <second-board-ip>:50052 \
  -ngl 99 -sm layer -ts 0.55/0.45 -fa 1 -ctk q8_0 -ctv q8_0 -t 8 -ub 512 \
  -lm mmap --repack 0 -p 512 -n 128 -r 3
```

`llama-bench` doesn't use MTP drafting, and it starts from an empty context. Without `-lm mmap --repack 0` it copies the model into RAM and runs the main board out of memory.

## Hardware (per board)

| Part | Spec |
|---|---|
| Board | AMD BC-250 (Cyan Skillfish APU, gfx1013), BIOS P3.00 |
| CPU | 8 Zen 2 cores / 16 threads (unlocked from 6c/12t) |
| GPU | 40 RDNA2 CUs (unlocked from 24), locked at 1500 MHz |
| Memory | 16 GB GDDR6, shared between CPU and GPU (512 MiB VRAM carve-out) |
| Model share | 55% of the layers on the second board, 45% on the main board |

The boards are connected over 1 GbE through a switch, with a 0.33 ms average round trip.

![Where each board's memory goes](docs/img/memory.svg)

## Software

- **OS:** [CachyOS](https://cachyos.org) with the [`linux-cachyos-bc250`](https://github.com/MastaG/linux-cachyos-bc250) kernel and its patched Mesa
- **40 CU unlock:** done by the kernel at boot (`amdgpu.bc250_cc_wgp_mask`), so Vulkan and ROCm both see all 40 CUs
- **8-core telemetry fix:** [`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock), reapplied at every boot (see below)
- **GPU governor:** [`cyan-skillfish-governor-smu`](https://github.com/filippor/cyan-skillfish-governor) 0.4.15, used to lock both GPUs at 1500 MHz
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp), Vulkan (RADV) backend, RPC to the second board; the same commit on both boards (`8ea3a8cca`)
- **Model:** [Huihui Qwen4-35B-A3B abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF), Unsloth UD-IQ4_XS quant (about 30 GB; mixture of experts with 3B active parameters)
- **Extras:** vision (mmproj), MCP tools in the web UI, OpenAI- and Anthropic-compatible API used by the [Cline](https://github.com/cline/cline) agent

## Repository layout

| Path | What it is |
|---|---|
| [`scripts/start-server.sh`](scripts/start-server.sh) | Launches `llama-server` across both boards with the settings below |
| [`scripts/gpu-clock.sh`](scripts/gpu-clock.sh) | Locks (or unlocks) the GPU clock on both boards |
| [`scripts/smu-telemetry-boot.sh`](scripts/smu-telemetry-boot.sh), [`config/bc250-smu-telemetry.service`](config/bc250-smu-telemetry.service) | Reapplies the 8-core telemetry fix at boot |
| [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) | GPU governor config (D-Bus on, kernel-side telemetry) |
| [`config/qwen4-emdash-token-ids.txt`](config/qwen4-emdash-token-ids.txt) | Qwen4 token ids banned at sampling time (no em dashes) |
| [`mcp/`](mcp/) | MCP tool servers for the web UI and agents (see below) |
| [`bench/bench.py`](bench/bench.py) | Starts the server, measures load time, prompt processing, generation and network traffic |
| [`bench/ee_eval/`](bench/ee_eval/) | 15 electrical engineering problems with known answers, to check accuracy after a change |

## MCP tools

`llama-server`'s web UI can call [MCP](https://modelcontextprotocol.io) tools during a chat. These four run on the main board:

| Server | Tool | What it does |
|---|---|---|
| [`ee_mcp.py`](mcp/ee_mcp.py) | `run_python` | Isolated Python for engineering math: numpy, sympy and scipy, plus phasors, engineering notation, parallel impedance, symmetrical components, Δ/Y conversion, per-unit, E-series values and Laplace transforms. Each call runs in a fresh process with time and memory limits. |
| [`web_mcp.py`](mcp/web_mcp.py) | `search_papers`, `web_search`, `fetch_page` | Paper search (OpenAlex), web search ranked by source quality (papers, datasheets and official docs first) using Tavily with free search engines as fallback, and page or PDF reading. Refuses to fetch local or private addresses. |
| [`spice_mcp.py`](mcp/spice_mcp.py) | `simulate_circuit` | Circuit simulation with ngspice: operating point, AC, DC and transient analyses, with summaries such as −3 dB points and overshoot. The tool writes the control commands itself, so a netlist cannot run shell commands. |
| [`writing_mcp.py`](mcp/writing_mcp.py) | `get_writing_style` | Returns your writing-style guide ([`mcp/writing/style.md`](mcp/writing/style.md), an example to replace) and optional samples, so the model matches your voice when drafting. |

![How web_search finds sources](docs/img/search-flow.svg)

Each search runs twice at once: the plain question, and the same question limited to Q&A sites and Reddit, which search engines rarely return on their own. Both lists are merged, duplicates and blocked sites are dropped, and results are sorted by source type, so papers and official documentation come before forums and general web pages. The model then reads the pages it picks with `fetch_page`.

Setup:

```bash
python3 -m venv ~/mcp-venv && ~/mcp-venv/bin/pip install -r mcp/requirements.txt
sudo pacman -S ngspice                     # for the SPICE tool
mcp/make-config.sh ~/mcp-venv/bin/python   # writes mcp/mcp.json with this checkout's paths
```

`scripts/start-server.sh` passes `mcp/mcp.json` to `llama-server`. For web search, put a [Tavily](https://tavily.com) API key in `~/.config/web-mcp/tavily.key` (optional: without one it uses free engines). To use a tool from another MCP client, such as an editor over SSH, run `mcp/run.sh <name>` as a stdio server.

The tools strip the extra keys that `llama-server` adds to every tool call (`conversation_id`, `cwd` and others), which FastMCP would otherwise reject.

## Setup

These are the steps used on this cluster. Check each project's own README for current instructions before you start.

### 1. Kernel and repository (CachyOS)

Add the BC-250 repository above `[cachyos-v3]` in `/etc/pacman.conf` (exact command in the [linux-cachyos-bc250 README](https://github.com/MastaG/linux-cachyos-bc250#1-add-the-bc-250-package-repository)), then:

```bash
sudo pacman -Syu linux-cachyos-bc250 linux-cachyos-bc250-headers bc250-fixes
echo nct6687 | sudo tee /etc/modules-load.d/nct6687.conf
```

Kernel arguments (GRUB, `GRUB_CMDLINE_LINUX_DEFAULT`):

```
ttm.pages_limit=3670016 ttm.page_pool_size=3670016
amdgpu.bc250_cc_wgp_mask=0x1f,0x1f,0x1f,0x1f
```

- `ttm.*` gives the GPU about 14 GiB of system memory (GTT).
- `bc250_cc_wgp_mask` unlocks all 40 CUs. Use a smaller mask if some of your board's WGPs are unstable; see the kernel's docs.

Then `sudo grub-mkconfig -o /boot/grub/grub.cfg` and reboot. Check with `dmesg | grep active_cu_number` (expect 40).

### 2. 8-core boards: fix the telemetry

If your board runs 8 CPU cores on stock SMU firmware, this kernel decodes the GPU telemetry wrong (0 °C GPU temperature, nonsense clocks and voltages). The GPU governor then cannot throttle on temperature.

[`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock) fixes it at runtime. It is a proof-of-concept exploit of an SMU firmware bug, supports BIOS 3 only, and is lost at every reboot, so run it at boot before the governor starts:

```bash
sudo python3 unlock.py && sudo python3 patcher.py
sudo python3 patcher.py --check   # all sites should read OK
```

To reapply it at every boot, before the governor starts:

```bash
sudo cp -r bc250-smu-unlock /opt/bc250-smu-unlock
sudo install -m755 scripts/smu-telemetry-boot.sh /opt/bc250-smu-unlock/apply-boot.sh
sudo cp config/bc250-smu-telemetry.service /etc/systemd/system/
sudo systemctl enable bc250-smu-telemetry.service
```

The boot script skips the patch when the board runs 6 cores and retries up to three times if the SMU is busy. A failed unlock can leave the SMU in a state that only a cold power-off clears. Boards running 6 cores don't need this step.

### 3. GPU governor

Build `cyan-skillfish-governor-smu` from the AUR. In `/etc/cyan-skillfish-governor-smu/config.toml`, turn D-Bus on (needed for the clock lock) and use the settings the kernel's README recommends:

```toml
[dbus]
enabled = true

[gpu-usage]
fix-metrics = false
fix-freq    = false
method      = "kernel"
flush-every = 10
temp-read   = "sysfs"

[gpu]
set-method = "kernel"
```

Lock the clock on each board before starting inference:

```bash
cyan-skillfish-performance-mode --fixed-frequency 1500
```

The lock was the biggest single speed-up: without it the governor drops the clock while each board waits on the other. 2000 MHz was not viable on the main board (64 → 83 °C in two minutes at 167 W).

### 4. llama.cpp

Build with Vulkan and RPC on **both** boards, from the **same commit** (the RPC protocol must match):

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server ggml-rpc-server -j8
```

### 5. Second board: RPC server

```bash
./build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -c
```

`-c` caches received tensors on disk, so later model loads skip the network transfer.

### 6. Main board: server

```bash
RPC_HOST=<second-board-ip> API_KEY=<your-key> scripts/start-server.sh
```

The script locks the clock on both boards, then runs `llama-server` with these settings (paths, split, context size and the rest can be changed through environment variables; see the top of the script):

```bash
./build/bin/llama-server \
  -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj models/mmproj-Qwen4-35B-A3B-F16.gguf --mmproj-device RPC0 \
  --rpc <second-board-ip>:50052 \
  -ngl 99 --split-mode layer --tensor-split 0.55,0.45 \
  -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --load-mode mmap --fit off \
  -t 8 -c 131072 -b 2048 -ub 512 --cache-ram 1024 -ctxcp 8 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --reasoning-budget 8192 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8080 --api-key <your-key>
```

Notes:

- llama.cpp lists the RPC device first, so `--tensor-split` is *remote, local*. The second board gets 55% because the main board also holds the per-layer embedding table.
- `--spec-type draft-mtp` needs a GGUF that keeps the MTP layer (`nextn_predict_layers = 1` in its metadata). Some uncensored versions drop it, which costs speed.
- Keep context checkpoints on (`-ctxcp 8`). Chat UIs drop earlier reasoning from the history, so without checkpoints every follow-up reprocesses the whole conversation.
- The vision projector goes on the second board, which has more free memory.

## Speed history

![Generation speed over each change](docs/img/speed-history.svg)

| tok/s | Change |
|---|---|
| 32 | Baseline |
| 38.1 | Tuned launch flags |
| 42 | MTP speculative decoding |
| 46.4 | 1500 MHz clock lock on both boards |
| **47.8** | CachyOS with the `linux-cachyos-bc250` kernel |

Prompt processing went from 493 to 412 tok/s with the CachyOS move. The likely cause is that the driver now reports 40 CUs instead of 24, which changes how llama.cpp splits its matrix work; this has not been tested yet.

## Power and thermals

![Main board power, idle and working](docs/img/power.svg)

Agent workload (Cline), main board unless noted:

| | Value |
|---|---|
| Chip power while working | about 75 W (52–121 W) |
| Chip power idle | about 53 W |
| Main board GPU / CPU | 50–53 °C / 56 °C |
| Second board CPU | 69 °C |

These are chip-level readings (PPT); power at the wall is higher. Idle stays at 53 W because the GPU clock lock stays on; turn it off when the server sits unused.

## Gotchas

- **Distrobox images from Fedora/Bazzite** may carry an SELinux volume (`/sys/fs/selinux`) that fails on Arch. Create the container with `--additional-flags "--image-volume ignore"`.
- **`distrobox-host-exec` on Arch** needs the `flatpak` package on the host (it provides the session helper `host-spawn` talks to).
- **The GPU is `card1` on CachyOS** (`card0` on Bazzite); scripts that read `/sys/class/drm/card0` break.
- **Memory is tight.** With the model loaded, the main board has about 1 GB free and the second board about 0.2 GB, with compressed swap (zram) in use.

## Credits

- [MastaG/linux-cachyos-bc250](https://github.com/MastaG/linux-cachyos-bc250): kernel, Mesa and BC-250 fixes
- [rw-r-r-0644/bc250-smu-unlock](https://github.com/rw-r-r-0644/bc250-smu-unlock): SMU unlock and 8-core telemetry patch
- [filippor/cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor): GPU governor
- [duggasco/bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock): the original 40 CU research
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [huihui-ai](https://huggingface.co/huihui-ai) and [Unsloth](https://huggingface.co/unsloth) for the model files
- Charts drawn with matplotlib's sketch mode in [Patrick Hand](https://fonts.google.com/specimen/Patrick+Hand) (SIL Open Font License)
