# Dual BC-250 Qwen4-35B-A3B, UD-IQ4_XS Inference using llama.cpp ``ggml-rpc-server``

Qwen4-35B-A3B split across two AMD BC-250 boards (salvaged PS5-APU mining boards), running llama.cpp on Vulkan with the second board connected over gigabit Ethernet.

**75–92 tok/s generation with the patched llama.cpp in this repository, 49–53 tok/s with stock llama.cpp · 128K context**

![Generation speed, stock and patched](docs/img/speed-patched.svg)

Same model, same quant, same prompts, same 1500 MHz clocks: the difference is mostly in how the two boards share the work. See the [results](#patched-llamacpp), [how to set it up](#setup) and [what the patch does](docs/llama-cpp-changes.md).

![Where the time goes per generated token](docs/img/token-time.svg)

Stock llama.cpp, measured on a short prompt (about 52 tok/s, so 19.2 ms per token). The boards take turns, so the parts add up: about 80% is GPU work and 13% is the gigabit link. The single largest operation is the main board's vocabulary output (a 248K-row matrix, checked for every token and every draft). GPU times come from llama.cpp's Vulkan profiler (`GGML_VK_PERF_LOGGER=1`) on each board. Network time comes from the interface byte counters, and "round trips, sync, CPU" is what remains of the measured total.

## Results

### Stock llama.cpp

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

### Patched llama.cpp

| | Stock (`8ea3a8cca`) | Patched | |
|---|---|---|---|
| 12 short prompts, temperature 0 | 52.8 tok/s | **92.2 tok/s** | +75% |
| The same prompts, temperature 1 | 51.9 tok/s | **87.5 tok/s** | +69% |
| Longer chats with thinking, temperature 1 | 48.8 tok/s | **75.1 tok/s** | +54% |
| Prompt processing, 6K–10K tokens | about 412 tok/s | **670–694 tok/s** | |
| Wait before a follow-up reply | about 1.7 s | **about 0.4 s** | |

The longer chats start with a document and run for six messages, up to 5.4K tokens. Speed depends on how predictable the text is: in everyday use, single replies ranged from about 65 to 100 tok/s. The first replies after a start are slower, and loading the model again shifts results by 1–2%. The prompt processing figures come from different prompts, so treat that row as approximate.

![What both boards do during five steps](docs/img/timeline-patched.svg)

An excerpt from the scheduler's trace. In a stock build the boards take turns. Here the second board already starts the next step while the main board finishes the current one. If that guess was right, the next step is done about 16 ms later instead of about 25.5 (medians). If it was wrong, the work is thrown away and the step starts again. About a third are right. (The main board's times are measured. The end of an early start is estimated from a normal step.)

The weights are untouched. The patch changes rounding, so greedy replies are not word for word those of a stock build. What was checked:

| Check | Result |
|---|---|
| Top token agrees with the stored reference run | 96.8% (mean KL divergence 0.0128) |
| Perplexity, 3-token batches | 2.941 (unmodified: 2.950) |
| [`bench/ee_eval`](bench/ee_eval/), 15 problems with 4 seeds | 60 of 60 |

This is one model on one pair of boards, and the problem set is small.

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
| [`scripts/start-second-board.sh`](scripts/start-second-board.sh) | Starts the RPC server of the patched build on the second board |
| [`patches/`](patches/) | The llama.cpp patch, against upstream `1d113fe07` |
| [`docs/charts.py`](docs/charts.py) | Draws the charts of the patched build |
| [`docs/llama-cpp-changes.md`](docs/llama-cpp-changes.md) | What the patch does, its switches, measured gains, and what didn't work |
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

This takes two boards from a fresh OS to a working chat page. It is written down from this cluster and has not been repeated on a clean install, so check each project's own README when something differs.

"Main board" is the one you talk to. "Second board" only runs a small RPC server. This cluster uses CachyOS on the main board and Bazzite on the second.

**You need:** two BC-250 boards with 16 GB each, a wired gigabit network between them, about 35 GB free on the main board for the model, and about 15 GB free on the second board for its tensor cache.

### 1. Prepare each board

Both boards need all 40 CUs unlocked and about 14–15 GiB of system memory available to the GPU.

**CachyOS.** Add the BC-250 repository above `[cachyos-v3]` in `/etc/pacman.conf` (exact lines in the [linux-cachyos-bc250 README](https://github.com/MastaG/linux-cachyos-bc250#1-add-the-bc-250-package-repository)), then:

```bash
sudo pacman -Syu linux-cachyos-bc250 linux-cachyos-bc250-headers bc250-fixes
echo nct6687 | sudo tee /etc/modules-load.d/nct6687.conf
sudo pacman -S distrobox podman flatpak
```

Add these to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, run `sudo grub-mkconfig -o /boot/grub/grub.cfg`, and reboot:

```
ttm.pages_limit=3670016 ttm.page_pool_size=3670016
amdgpu.bc250_cc_wgp_mask=0x1f,0x1f,0x1f,0x1f
```

`ttm.*` sets the GPU's share of system memory. `bc250_cc_wgp_mask` unlocks the CUs; use a smaller mask if some of your board's WGPs are unstable. Check with `sudo dmesg | grep active_cu_number` (expect 40).

**Bazzite.** Distrobox and Podman are already there. Set the memory limits and reboot:

```bash
sudo rpm-ostree kargs --append=ttm.pages_limit=3932160 --append=ttm.page_pool_size=3932160
```

The Bazzite kernel has no `bc250_cc_wgp_mask` option. The second board here unlocks its CUs at boot with [`bc250-cu-live-manager`](https://github.com/WinnieLV/bc250-cu-live-manager), which needs `umr`; follow its README. Test for artifacts and wrong results before you make the unlock permanent, since these units were disabled at the factory.

### 2. 8-core boards: fix the telemetry

Skip this if your board runs 6 CPU cores.

With 8 cores on stock SMU firmware, the `linux-cachyos-bc250` kernel decodes the GPU telemetry wrong (0 °C GPU temperature, nonsense clocks and voltages). The GPU governor then cannot throttle on temperature.

[`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock) fixes it at runtime. It is a proof-of-concept exploit of an SMU firmware bug, supports BIOS 3 only, and is lost at every reboot. Try it by hand first, from its checkout:

```bash
sudo python3 unlock.py && sudo python3 patcher.py
sudo python3 patcher.py --check   # all sites should read OK
```

Then apply it at every boot, before the governor starts. From this repository, with the `bc250-smu-unlock` checkout next to it:

```bash
sudo cp -r ../bc250-smu-unlock /opt/bc250-smu-unlock
sudo install -m755 scripts/smu-telemetry-boot.sh /opt/bc250-smu-unlock/apply-boot.sh
sudo cp config/bc250-smu-telemetry.service /etc/systemd/system/
sudo systemctl enable bc250-smu-telemetry.service
```

The boot script skips the patch on 6 cores and retries up to three times if the SMU is busy. A failed unlock can leave the SMU in a state that only a cold power-off clears.

### 3. Lock the GPU clock

Install `cyan-skillfish-governor-smu` on both boards: from the AUR on CachyOS, or on Bazzite from the author's COPR (`filippor/bazzite`) with `rpm-ostree install`, followed by a reboot.

On CachyOS, [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) is the complete config used here. On Bazzite, leave out its last two sections, `[gpu-usage]` and `[gpu]`: they are meant for the `linux-cachyos-bc250` kernel.

```bash
sudo cp config/cyan-skillfish-governor-smu.toml /etc/cyan-skillfish-governor-smu/config.toml
sudo systemctl enable --now cyan-skillfish-governor-smu
sudo systemctl restart cyan-skillfish-governor-smu
cyan-skillfish-performance-mode --fixed-frequency 1500
```

Without the lock, the governor drops the clock while each board waits on the other; on stock llama.cpp it was one of the biggest speed-ups. 2000 MHz was not viable on the main board (64 → 83 °C in two minutes at 167 W), so watch your temperatures before going higher.

The start script sets the lock on both boards by itself if the main board can log in to the second one with an SSH key:

```bash
ssh-keygen -t ed25519                  # skip if you already have a key
ssh-copy-id <user>@<second-board-ip>
```

### 4. Build llama.cpp

Do this **on the main board**, then copy the result. Compiling on the second board can run it out of memory while a model is loaded, and both boards must run the same build anyway.

Create the same Fedora container on **both** boards. On CachyOS, add `--additional-flags "--image-volume ignore"` to `distrobox create`.

```bash
distrobox create --name llama --image registry.fedoraproject.org/fedora:43
distrobox enter llama
sudo dnf install -y git cmake gcc-c++ glslc vulkan-loader-devel spirv-headers-devel openssh-clients \
  mesa-vulkan-drivers vulkan-tools openssl-devel libcurl-devel
vulkaninfo --summary                   # should list "AMD BC-250 (RADV GFX1013)"
```

Get this repository and llama.cpp, inside the container on the main board. Choose **one** of the two versions:

```bash
cd ~
git clone https://github.com/a-desaulniers/bc250-dual-inference
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp

# A. Patched: about 75-90 tok/s, tested on this setup only
git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
git apply ~/bc250-dual-inference/patches/llama.cpp-1d113fe07-bc250.patch

# B. Stock: about 50 tok/s
git checkout 8ea3a8cca
```

Build it, then copy the programs and the scripts to the same places on the second board:

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server ggml-rpc-server -j8

ssh <user>@<second-board-ip> mkdir -p llama.cpp/build
scp -r build/bin <user>@<second-board-ip>:llama.cpp/build/
scp -r ~/bc250-dual-inference <user>@<second-board-ip>:
```

Keep the user name the same on both boards, or build in each place: the programs look for their libraries in the folder they were built in. **Never mix a patched board with a stock one.** The patch changes the RPC messages, and nothing checks for a mismatch.

[docs/llama-cpp-changes.md](docs/llama-cpp-changes.md) describes what the patch does.

### 5. Download the model

On the main board only. The second board gets its share over the network.

```bash
mkdir -p ~/models && cd ~/models
B=https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/resolve/main/unsloth/UD-IQ4_XS
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf     # 20.5 GB
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf     # 11.5 GB
curl -L -C - -o mmproj-Qwen4-35B-A3B-F16.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf   # 0.9 GB, for images
```

This is an uncensored version. The original from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) has the same file names under `UD-IQ4_XS/` and runs at the same speed. Whichever you use, it has to keep the MTP layer (`nextn_predict_layers = 1` in its metadata); without it, replies are slower.

### 6. Start both boards

**Second board first**, from its home folder:

```bash
# A. Patched
distrobox enter llama -- bc250-dual-inference/scripts/start-second-board.sh
# B. Stock
distrobox enter llama -- llama.cpp/build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -c
```

The RPC server has no password, so only run it on a network you trust. If the main board can't reach it, open TCP port 50052 in the second board's firewall. `-c` keeps the received tensors on disk, so later starts are faster.

**Then the main board**, with a key of your choice:

```bash
distrobox enter llama
cd ~/bc250-dual-inference
# A. Patched
PATCHED=1 RPC_HOST=<second-board-ip> API_KEY=<your-key> scripts/start-server.sh
# B. Stock
RPC_HOST=<second-board-ip> API_KEY=<your-key> scripts/start-server.sh
```

The first start sends about 13 GB to the second board. Later ones take about two minutes. Add `SECOND_BOARD=<user>@<second-board-ip>` if the user name differs on the second board.

### 7. Check that it works

```bash
curl -s http://localhost:8080/health       # {"status":"ok"} once the model is loaded

curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer <your-key>" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain how a diesel engine works."}],"max_tokens":400}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

Run the second command twice, because the first reply after a start is slower. Expect roughly 65–100 tok/s patched, depending on the text, or around 50 stock. Then open `http://<main-board-ip>:8080` in a browser and enter the key in the settings. If another computer can't open the page, allow TCP port 8080 in the main board's firewall.

| Problem | Likely cause |
|---|---|
| The main board can't connect | The second board's server isn't running, or its firewall blocks port 50052 |
| Much slower than expected | The clock lock failed (the start script prints a warning), or fewer than 40 CUs are active |
| Out of memory while loading | The `ttm.*` settings aren't active, or other programs are using memory. `MMPROJ=` (empty) turns image support off |
| Errors or nonsense replies right after an update | The boards run different builds |

### Server settings

`scripts/start-server.sh` runs `llama-server` with these settings; the top of the script lists what can be changed through environment variables:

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

- llama.cpp lists the RPC device first, so `--tensor-split` is *remote, local*. The second board gets 55% because the main board also holds the per-layer embedding table.
- Keep context checkpoints on (`-ctxcp 8`). Chat UIs drop earlier reasoning from the history, so without checkpoints every follow-up reprocesses the whole conversation.
- The vision projector goes on the second board, which has more free memory.
- `PATCHED=1` also raises `-b` to 8192 and sets the switches listed in [docs/llama-cpp-changes.md](docs/llama-cpp-changes.md).

## Speed history

![Generation speed over each change](docs/img/speed-history.svg)

| tok/s | Change |
|---|---|
| 32 | Baseline |
| 38.1 | Tuned launch flags |
| 42 | MTP speculative decoding |
| 46.4 | 1500 MHz clock lock on both boards |
| **47.8** | CachyOS with the `linux-cachyos-bc250` kernel |

Prompt processing went from 493 to 412 tok/s around the CachyOS move. That turned out to be the context checkpoints, not the OS: each one copied the model's state from the second board over the network. Without checkpoints it is back at 479 tok/s. The patched build keeps them on the boards instead.

The patched llama.cpp is not in this chart, because this history used different prompts. See [the comparison on equal prompts](#patched-llamacpp).

## Power and thermals

![Main board power and energy per token](docs/img/power.svg)

Measured during the same longer chats on both builds. The patched build draws about 6 W more, because the CPUs poll instead of sleeping, but needs about 30% less energy per token. The second board's power sensor reads 0 W, so this covers the main board only.

Stock build, agent workload (Cline), main board unless noted:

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
- **Memory is tight.** With the model loaded, the main board has about 1 GiB free and the second board about 0.2 GiB, with compressed swap (zram) in use.

## Credits

- [MastaG/linux-cachyos-bc250](https://github.com/MastaG/linux-cachyos-bc250): kernel, Mesa and BC-250 fixes
- [rw-r-r-0644/bc250-smu-unlock](https://github.com/rw-r-r-0644/bc250-smu-unlock): SMU unlock and 8-core telemetry patch
- [filippor/cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor): GPU governor
- [WinnieLV/bc250-cu-live-manager](https://github.com/WinnieLV/bc250-cu-live-manager): 40 CU unlock at runtime, on the second board
- [duggasco/bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock): the original 40 CU research
- [Trecto34/PreonStar](https://github.com/Trecto34/PreonStar) and [iTroy0/Keyhole](https://github.com/iTroy0/Keyhole): the idea of drafting from a smaller vocabulary (no code used)
- [Naster17/llama250.cpp](https://github.com/Naster17/llama250.cpp) (MIT): the full warm-up and several of the Vulkan changes in the patch
- llama.cpp pull requests [#35586](https://github.com/ggml-org/llama.cpp/pull/35586) by candrews (q4_K/q5_K loads) and [#28507](https://github.com/ggml-org/llama.cpp/pull/28507) by MelonUsk1337 (shared-memory staging), both used in the patch
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [huihui-ai](https://huggingface.co/huihui-ai) and [Unsloth](https://huggingface.co/unsloth) for the model files
- Charts drawn with matplotlib's sketch mode in [Patrick Hand](https://fonts.google.com/specimen/Patrick+Hand) (SIL Open Font License)
