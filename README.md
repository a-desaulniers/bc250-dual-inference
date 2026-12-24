# Dual BC-250 Qwen4-35B-A3B, UD-IQ4_XS Inference using llama.cpp ``ggml-rpc-server``

This is how I run Qwen4-35B-A3B at home on two AMD BC-250s. The model is too big for one board, so it's split across both, and they talk to each other over a normal gigabit network cable.

**Generation runs at 93 to 99 tok/s with a 128K context.**

![Generation speed, stock and patched](docs/img/speed-patched.svg)

Most of this comes from the llama.cpp patch in this repository: at the same clock speed, it is about 1.7 times as fast as unmodified llama.cpp. Splitting a model over a network normally costs speed, because each board sits idle while the other works. The patch recovers much of that lost time by letting the two boards work at once. Raising the GPU clock from 1500 to 1850 MHz adds about 10% more.

To build the same system, start at [Setup](#setup). The individual changes and their measured effects are described in [docs/llama-cpp-changes.md](docs/llama-cpp-changes.md).

## Results

| Test | 1850 MHz | 1500 MHz | Unmodified llama.cpp, 1500 MHz |
|---|---|---|---|
| 12 short prompts, temperature 0 | **98.7 tok/s** | 90.0 | 52.8 |
| The same prompts, temperature 1 | **95.0 tok/s** | 87.2 | 51.9 |
| Longer chats with reasoning enabled, temperature 1 | **92.8 tok/s** | 84.7 | 48.8 |
| Prompt processing, about 6K tokens | **752 tok/s** | 651 | 412 |
| Wait before a follow-up reply | **about 0.35 s** | 0.35 s | 1.7 s |

The longer chats begin with a document and continue for six messages, reaching about 5.4K tokens.

Speed depends on how predictable the text is: code is generated quickly, creative writing more slowly. In my tests at 1850 MHz, single replies ranged from 72 to 121 tok/s. The first few replies after a restart are slower while the system warms up, and results shift by 1 to 2% each time the model is reloaded.

### Where the speed comes from

When a model is split across two boards, each step passes through the second board and then the main board, so one is always waiting. Here, the second board does not wait: it predicts how the current step will end and begins the next one while the main board is still finishing.

![What both boards do during five steps](docs/img/timeline-patched.svg)

At 1500 MHz, a correct prediction shortens the step from about 25.5 ms to 16 ms; an incorrect one is discarded, and the step starts again. Only about a third of the predictions are correct, yet that is enough to matter, because the second board would otherwise have been idle.

The figure shows a real excerpt from the scheduler's log. The main board's times are measured, while the end of each early start is estimated from the length of a normal step.

### Does the patch affect accuracy?

I found no measurable loss. The model files are untouched; the patch changes only how and when the calculations are carried out. It does shift the rounding slightly, so replies are not word for word identical to those of an unmodified build.

| Check | Result |
|---|---|
| Same most likely token as the reference run | 96.8% (mean KL divergence 0.0128) |
| Perplexity, 3-token batches | 2.941 (unmodified: 2.950) |
| [`bench/ee_eval`](bench/ee_eval/): 15 electrical engineering problems, four runs each | 60 of 60 |

These checks have limits: they cover one model on one pair of boards, and 15 problems is a small set.

### Standard benchmark (`llama-bench`)

| Test, at 1500 MHz | tok/s |
|---|---|
| pp512 | **477 ± 2.8** |
| tg128 | **62.3 ± 0.6** |

```bash
export GGML_VK_DISABLE_GRAPH_REPLAY=1 GGML_VK_RDNA1_TUNE=1 GGML_VK_MOE_SG=32 \
  GGML_VK_GDN_STATE_CPY=1 GGML_SPIN_MS=40 GGML_SCHED_OPTIMIZE_RPC=1
llama-bench -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --rpc <second-board-ip>:50052 \
  -ngl 99 -sm layer -ts 0.55/0.45 -fa 1 -ctk q8_0 -ctv q8_0 -t 8 -ub 512 \
  -lm mmap --repack 0 -p 512 -n 128 -r 3
```

These figures are lower than those above because `llama-bench` measures the model without any speculation: no MTP drafting and no early starts. They remain the most useful numbers for comparison with other hardware. To reproduce them, build the `llama-bench` target as well, and keep `-lm mmap --repack 0`; without it, the main board runs out of memory.

## Hardware (per board)

| Part | Spec |
|---|---|
| Board | AMD BC-250 (Cyan Skillfish APU, gfx1013), BIOS P3.00 |
| CPU | 8 Zen 2 cores / 16 threads (unlocked from 6c/12t) |
| GPU | 40 RDNA2 CUs (unlocked from 24), at 1850 MHz while the server runs |
| Memory | 16 GB GDDR6, shared between CPU and GPU (512 MiB VRAM carve-out) |
| Model share | 55% of the layers on the second board, 45% on the main board |

The boards are connected through a standard gigabit switch, with an average round trip of 0.33 ms.

![Where each board's memory goes](docs/img/memory.svg)

Memory is the main constraint of this setup, as the figure shows.

## Software

- **OS:** [CachyOS](https://cachyos.org) with the [`linux-cachyos-bc250`](https://github.com/MastaG/linux-cachyos-bc250) kernel and its patched Mesa
- **40 CU unlock:** applied by the kernel at boot (`amdgpu.bc250_cc_wgp_mask`), so both Vulkan and ROCm see all 40 CUs
- **8-core telemetry fix:** [`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock), reapplied at every boot (see [step 2](#2-8-core-boards-fix-the-telemetry))
- **GPU governor:** [`cyan-skillfish-governor-smu`](https://github.com/filippor/cyan-skillfish-governor) 0.4.15, used to lock both GPUs at a fixed clock
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp), Vulkan (RADV) backend, with RPC to the second board. Both boards run upstream `1d113fe07` with [the patch](patches/); the comparison figures come from unmodified `8ea3a8cca`
- **Model:** [Huihui Qwen4-35B-A3B abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF), in Unsloth's UD-IQ4_XS quant (about 30 GiB). It is a mixture of experts: only 3B of its 35B parameters are active for each token
- **Extras:** image input, MCP tools in the web UI, and an OpenAI- and Anthropic-compatible API, which I use with [Cline](https://github.com/cline/cline)

## Repository contents

| Path | Purpose |
|---|---|
| [`scripts/start-server.sh`](scripts/start-server.sh) | Starts `llama-server` across both boards |
| [`scripts/start-second-board.sh`](scripts/start-second-board.sh) | Starts the patched RPC server on the second board |
| [`patches/`](patches/) | The llama.cpp patch, made for upstream `1d113fe07` |
| [`docs/charts.py`](docs/charts.py) | Draws most of the charts in this README |
| [`docs/llama-cpp-changes.md`](docs/llama-cpp-changes.md) | What each part of the patch does, its measured effect, and what did not help |
| [`scripts/gpu-clock.sh`](scripts/gpu-clock.sh) | Locks (or unlocks) the GPU clock on both boards |
| [`scripts/clock-guard.py`](scripts/clock-guard.py), [`scripts/board-guard.sh`](scripts/board-guard.sh) | Run both boards at 1850 MHz while watching their temperatures (see [step 8](#8-optional-run-at-1850-mhz)) |
| [`scripts/smu-telemetry-boot.sh`](scripts/smu-telemetry-boot.sh), [`config/bc250-smu-telemetry.service`](config/bc250-smu-telemetry.service) | Reapply the 8-core telemetry fix at boot |
| [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) | GPU governor configuration |
| [`config/qwen4-emdash-token-ids.txt`](config/qwen4-emdash-token-ids.txt) | Token ids banned so that the model never writes an em dash |
| [`mcp/`](mcp/) | Tools the model can call (see [MCP tools](#mcp-tools)) |
| [`bench/bench.py`](bench/bench.py) | Measures load time, prompt processing, generation speed and network traffic |
| [`bench/ee_eval/`](bench/ee_eval/) | 15 electrical engineering problems with known answers, used to confirm that a change has not reduced accuracy |

## MCP tools

A language model is far more useful for engineering when it can calculate, simulate, and look things up rather than rely on memory. `llama-server`'s web page supports [MCP](https://modelcontextprotocol.io) tools for this purpose, and the repository includes four servers that run on the main board:

| Server | Tool | What it does |
|---|---|---|
| [`ee_mcp.py`](mcp/ee_mcp.py) | `run_python` | Runs Python for engineering mathematics: numpy, sympy, and scipy, with helpers for phasors, engineering notation, parallel impedance, symmetrical components, Δ/Y conversion, per-unit, E-series values, and Laplace transforms. Each call runs in a fresh process with time and memory limits. |
| [`web_mcp.py`](mcp/web_mcp.py) | `search_papers`, `web_search`, `fetch_page` | Searches papers (OpenAlex) and the web, and reads pages and PDFs. Papers, datasheets, and official documentation are ranked first. It uses Tavily, or free search engines when no key is set, and refuses to open local or private addresses. |
| [`spice_mcp.py`](mcp/spice_mcp.py) | `simulate_circuit` | Simulates circuits with ngspice (operating point, AC, DC and transient) and summarizes results such as the −3 dB point and overshoot. The tool writes the control commands itself, so a netlist cannot run shell commands. |
| [`writing_mcp.py`](mcp/writing_mcp.py) | `get_writing_style` | Gives the model a guide to your writing style, so that its drafts match your voice. [`mcp/writing/style.md`](mcp/writing/style.md) is an example to replace with your own. |

![How web_search finds sources](docs/img/search-flow.svg)

Each web search runs as two simultaneous queries: the original question, and the same question restricted to Q&A sites and Reddit, which search engines rarely surface on their own. The two lists are merged, duplicates and blocked sites are removed, and the results are sorted so that papers and official documentation come before forums and general web pages. The model then chooses which pages to read.

To install the tools:

```bash
python3 -m venv ~/mcp-venv && ~/mcp-venv/bin/pip install -r mcp/requirements.txt
sudo pacman -S ngspice                     # for the SPICE tool
mcp/make-config.sh ~/mcp-venv/bin/python   # writes mcp/mcp.json with this checkout's paths
```

`scripts/start-server.sh` loads `mcp/mcp.json` automatically. For better web search, place a [Tavily](https://tavily.com) API key in `~/.config/web-mcp/tavily.key`. To use a tool from another client, such as an editor over SSH, run `mcp/run.sh <name>` as a stdio server.

One detail matters if you write your own tools with FastMCP: `llama-server` adds extra keys to every call (`conversation_id`, `cwd`, and others), which FastMCP rejects. The tools here remove them first.

## Setup

These steps lead from two freshly installed boards to a working chat page. I wrote them from my own running system and have not repeated them on a clean install, so where something differs, the linked project's README should take precedence.

The *main board* is the one you interact with; the *second board* runs only a small RPC server. Mine use CachyOS and Bazzite, respectively.

**Requirements:** two 16 GB BC-250 boards on a wired gigabit network, about 35 GB of free disk space on the main board for the model, and about 15 GB on the second for its cached share.

### 1. Prepare each board

Both boards need all 40 CUs unlocked and a GPU memory limit of about 14 to 15 GiB.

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

The `ttm` options set how much memory the GPU may use, and `bc250_cc_wgp_mask` unlocks the CUs; if some prove unstable, use a smaller mask. Afterwards, `sudo dmesg | grep active_cu_number` should report 40.

**Bazzite.** Distrobox and Podman are already installed, so only the memory limits need to be set, followed by a reboot:

```bash
sudo rpm-ostree kargs --append=ttm.pages_limit=3932160 --append=ttm.page_pool_size=3932160
```

Bazzite's kernel does not have the `bc250_cc_wgp_mask` option. My second board instead unlocks its CUs at boot with [`bc250-cu-live-manager`](https://github.com/WinnieLV/bc250-cu-live-manager), which needs `umr`. Follow its README, and test for visual glitches and incorrect results before making the unlock permanent: these units were disabled at the factory, and some may be defective.

### 2. 8-core boards: fix the telemetry

This step applies only to boards running all 8 CPU cores; skip it if yours runs 6.

With 8 cores and the stock SMU firmware, the `linux-cachyos-bc250` kernel misreads the sensors: the GPU temperature reads 0 °C, and the clocks and voltages are meaningless. This is a safety problem rather than a cosmetic one, because the governor cannot slow the GPU down when it overheats.

[`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock) corrects this at runtime. It is a proof of concept that exploits a firmware bug, supports only BIOS 3, and does not survive a reboot. Test it by hand first, from its own folder:

```bash
sudo python3 unlock.py && sudo python3 patcher.py
sudo python3 patcher.py --check   # all sites should read OK
```

If that succeeds, apply it at every boot, before the governor starts. Run the following from this repository, with the `bc250-smu-unlock` folder beside it:

```bash
sudo cp -r ../bc250-smu-unlock /opt/bc250-smu-unlock
sudo install -m755 scripts/smu-telemetry-boot.sh /opt/bc250-smu-unlock/apply-boot.sh
sudo cp config/bc250-smu-telemetry.service /etc/systemd/system/
sudo systemctl enable bc250-smu-telemetry.service
```

The script does nothing on 6 cores and tries up to three times if the SMU is busy. A failed unlock can leave the SMU in a state that only a full power-off clears.

### 3. Lock the GPU clock

Install `cyan-skillfish-governor-smu` on both boards. CachyOS users will find it in the AUR; on Bazzite, install it from the author's COPR (`filippor/bazzite`) with `rpm-ostree install` and reboot.

On CachyOS, [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) is the complete configuration I use. On Bazzite, omit its last two sections, `[gpu-usage]` and `[gpu]`, which are intended for the `linux-cachyos-bc250` kernel.

```bash
sudo cp config/cyan-skillfish-governor-smu.toml /etc/cyan-skillfish-governor-smu/config.toml
sudo systemctl enable --now cyan-skillfish-governor-smu
sudo systemctl restart cyan-skillfish-governor-smu
cyan-skillfish-performance-mode --fixed-frequency 1500
```

This step matters more than it appears to. Without the lock, the governor lowers the clock whenever one board waits for the other, and correcting that was one of the largest early gains. Begin at 1500 MHz; once everything works, [step 8](#8-optional-run-at-1850-mhz) covers higher clocks.

The start script locks both boards automatically, provided the main board can log in to the second with an SSH key:

```bash
ssh-keygen -t ed25519                  # skip if you already have a key
ssh-copy-id <user>@<second-board-ip>
```

### 4. Build llama.cpp

Build on the **main board** and copy the result to the second. Both must run the same build in any case, and compiling on the second board can exhaust its memory if a model is loaded.

Create the same Fedora container on **both** boards. On CachyOS, add `--additional-flags "--image-volume ignore"` to `distrobox create`.

```bash
distrobox create --name llama --image registry.fedoraproject.org/fedora:43
distrobox enter llama
sudo dnf install -y git cmake gcc-c++ glslc vulkan-loader-devel spirv-headers-devel openssh-clients \
  mesa-vulkan-drivers vulkan-tools openssl-devel libcurl-devel
vulkaninfo --summary                   # should list "AMD BC-250 (RADV GFX1013)"
```

Then, inside the container on the main board, download this repository and llama.cpp, then apply the patch:

```bash
cd ~
git clone https://github.com/a-desaulniers/bc250-dual-inference
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp

git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
git apply ~/bc250-dual-inference/patches/llama.cpp-1d113fe07-bc250.patch
```

Build it, then copy the programs and scripts to the same locations on the second board:

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server ggml-rpc-server -j8

ssh <user>@<second-board-ip> mkdir -p llama.cpp/build
scp -r build/bin <user>@<second-board-ip>:llama.cpp/build/
scp -r ~/bc250-dual-inference <user>@<second-board-ip>:
```

This assumes the same user name on both boards, because the programs look for their libraries in the folder where they were built. If the names differ, build on each board instead.

**Always run the same build on both boards.** The patch changes how they communicate, and nothing warns you of a mismatch.

### 5. Download the model

The model is needed only on the main board; the second receives its share over the network.

```bash
mkdir -p ~/models && cd ~/models
B=https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/resolve/main/unsloth/UD-IQ4_XS
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf     # 20.5 GB
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf     # 11.5 GB
curl -L -C - -o mmproj-Qwen4-35B-A3B-F16.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf   # 0.9 GB, for images
```

This is an uncensored version of the model. The original, [from Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), uses the same file names under `UD-IQ4_XS/` and runs at the same speed. In either case, confirm that the file keeps the MTP layer (`nextn_predict_layers = 1` in its metadata): some uncensored versions remove it, which slows generation.

### 6. Start both boards

Start the **second board first**, from its home folder:

```bash
distrobox enter llama -- bc250-dual-inference/scripts/start-second-board.sh
```

The RPC server has no authentication, so run it only on a network you trust. If the main board cannot reach it, open TCP port 50052 in the second board's firewall. The server caches its share of the model on disk, which makes later starts faster.

**Then start the main board**, with an API key of your choice:

```bash
distrobox enter llama
cd ~/bc250-dual-inference
PATCHED=1 RPC_HOST=<second-board-ip> API_KEY=<your-key> scripts/start-server.sh
```

The first start is slower, since about 13 GB must cross the network; later starts take about two minutes. Add `SECOND_BOARD=<user>@<second-board-ip>` if the user name differs on the second board.

### 7. Verify the result

```bash
curl -s http://localhost:8080/health       # {"status":"ok"} once the model is loaded

curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer <your-key>" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain how a diesel engine works."}],"max_tokens":400}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

Run the second command two or three times, because the first reply is always slow. At 1500 MHz, expect roughly 65 to 105 tok/s, depending on the text.

Then open `http://<main-board-ip>:8080` in a browser and enter the key in the settings. If the page does not open from another computer, allow TCP port 8080 in the main board's firewall.

The most common problems have simple causes:

| Problem | Likely cause |
|---|---|
| The main board cannot connect | The second board's server is not running, or its firewall blocks port 50052 |
| Much slower than expected | The clock lock failed (the start script prints a warning), or not all 40 CUs are active |
| Out of memory while loading | The `ttm` options are not active, or another program is using memory. Setting `MMPROJ=` (empty) disables image support and frees some |
| Errors or nonsense output after an update | The two boards are running different builds |

### 8. Optional: run at 1850 MHz

This makes everything about 10% faster and does not change the answers: in a 10-minute test, all 92 replies matched the ones from 1500 MHz exactly. It also adds heat, so check your cooling first.

Run this on the main board itself, not inside the container, while the server is running:

```bash
SECOND_BOARD=<user>@<second-board-ip> scripts/clock-guard.py 1850
```

The script raises both boards to 1850 MHz and reads their temperatures every second. If a GPU reaches 80 °C or a CPU reaches 88 °C, both boards return to 1500 MHz and stay there until the server is restarted. Each board watches itself as well, so it also slows down if the network connection fails or the script is killed. `HEAT_GPU` and `HEAT_CPU` change the limits.

I would not go further. At 2000 MHz, my main board rose from 64 to 83 °C in two minutes at 167 W.

### Running it without the patch

To use unmodified llama.cpp, build it the same way without `git apply` on both boards, start the second with `llama.cpp/build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -c`, and omit `PATCHED=1` on the main one. With commit `8ea3a8cca`, this gave about 50 tok/s.

### Server settings

`scripts/start-server.sh` runs the following command. Most settings can be changed through environment variables, which are listed at the top of the script.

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

- llama.cpp lists the second board first, so `--tensor-split` is *second, main*. The second board gets 55% of the layers because the main board also holds a large embedding table.
- Keep context checkpoints enabled (`-ctxcp 8`). Chat pages can drop the model's earlier reasoning from the history; without checkpoints, the model must then reread the entire conversation before each reply.
- The vision model is placed on the second board, which leaves the main board more room for everything else.
- `PATCHED=1` raises `-b` to 8192 and enables the switches described in [docs/llama-cpp-changes.md](docs/llama-cpp-changes.md).

## Speed history

![Generation speed over each change](docs/img/speed-history.svg)

| tok/s | Change |
|---|---|
| 32 | Baseline |
| 38.1 | Tuned launch flags |
| 42 | MTP speculative decoding |
| 46.4 | 1500 MHz clock lock on both boards |
| 47.8 | CachyOS with the `linux-cachyos-bc250` kernel |
| 78.9 | The patch in this repository |
| **85.9** | 1850 MHz on both boards |

Every figure comes from the same test, [`bench/bench.py`](bench/bench.py): three prompts, run immediately after a fresh start. Because it includes the slow first replies, the final figure is lower than those at the top of the page.

## Power and thermals

![Main board power and energy per token](docs/img/power.svg)

During generation, the main board's chip draws about 83 W at 1500 MHz, compared with 69 W for unmodified llama.cpp, because it spends less time waiting. Each reply finishes much sooner, however, so the energy per token still falls by about 30%. At 1850 MHz the chip draws 96 W, and each token takes about 6% more energy than at 1500 MHz. These figures cover only the main board, since the power sensor on my second board always reads 0 W.

At 1850 MHz, the main board reached 70 °C on the GPU and 67 °C on the CPU. The second board runs hotter: 67 °C on the GPU and 85 °C on the CPU, which is only 3 °C below the cutoff, so it would benefit from better cooling. All of these are chip-level readings, and power at the wall is higher. Because the clock stays locked, the main board draws 62 W even when idle (53 W at 1500 MHz), so stop the server if it will be unused for a while.

## Known pitfalls

- **Fedora containers on Arch:** the image may include an SELinux volume (`/sys/fs/selinux`) that fails on Arch. Create the container with `--additional-flags "--image-volume ignore"`.
- **`distrobox-host-exec` on Arch** requires the `flatpak` package on the host.
- **The GPU is `card1` on CachyOS** and `card0` on Bazzite, so scripts that read `/sys/class/drm/card0` break on CachyOS.
- **Memory is tight.** With the model loaded, the main board has about 1 GiB free and the second about 0.2 GiB, and both use some compressed swap (zram).
- **A third board is unlikely to add speed.** Every token still passes through each board in order, so a third would mainly provide room for a larger model. The patch has been tested only with two.

## Credits

This project depends on the work of many others:

- [MastaG/linux-cachyos-bc250](https://github.com/MastaG/linux-cachyos-bc250): kernel, Mesa and BC-250 fixes
- [rw-r-r-0644/bc250-smu-unlock](https://github.com/rw-r-r-0644/bc250-smu-unlock): SMU unlock and 8-core telemetry patch
- [filippor/cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor): GPU governor
- [WinnieLV/bc250-cu-live-manager](https://github.com/WinnieLV/bc250-cu-live-manager): 40 CU unlock at runtime, on the second board
- [duggasco/bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock): the original 40 CU research
- [Trecto34/PreonStar](https://github.com/Trecto34/PreonStar) and [iTroy0/Keyhole](https://github.com/iTroy0/Keyhole): the idea of drafting from a smaller vocabulary (the idea only; no code was used)
- [Naster17/llama250.cpp](https://github.com/Naster17/llama250.cpp) (MIT): the extended warm-up and several of the Vulkan changes in the patch
- llama.cpp pull requests [#35586](https://github.com/ggml-org/llama.cpp/pull/35586) by candrews (q4_K/q5_K loads) and [#28507](https://github.com/ggml-org/llama.cpp/pull/28507) by MelonUsk1337 (shared-memory staging), both used in the patch
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [huihui-ai](https://huggingface.co/huihui-ai) and [Unsloth](https://huggingface.co/unsloth) for the inference engine and the model files
- The charts use matplotlib's sketch mode and the [Patrick Hand](https://fonts.google.com/specimen/Patrick+Hand) font (SIL Open Font License)
