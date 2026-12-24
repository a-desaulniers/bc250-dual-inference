# Dual BC-250 Qwen4-35B-A3B, UD-IQ4_XS Inference using llama.cpp ``ggml-rpc-server``

This is how I run Qwen4-35B-A3B at home on two AMD BC-250s, the old mining boards built around a cut-down PS5 chip. The model is too big for one board, so it's split across both, and they talk to each other over a normal gigabit network cable.

**It writes at 75 to 92 tok/s with 128K of context, using the patched llama.cpp in this repo.**

![Generation speed, stock and patched](docs/img/speed-patched.svg)

That's about 1.5 to 1.75 times as fast as llama.cpp without the patch, with the same model, prompts and clock speed. Most of the gain comes from getting the two boards to work at the same time instead of waiting for each other.

If you want to build one, go to [Setup](#setup). If you're curious about what I changed, see [how the patch works](docs/llama-cpp-changes.md).

## Results

| | Speed | vs llama.cpp without the patch |
|---|---|---|
| 12 short prompts, temperature 0 | **92.2 tok/s** | +75% |
| Same prompts, temperature 1 | **87.5 tok/s** | +69% |
| Longer chats with thinking on, temperature 1 | **75.1 tok/s** | +54% |
| Prompt processing, about 6K tokens | **651 tok/s** | +58% |
| Wait before a follow-up reply | **about 0.4 s** | was about 1.7 s |

The longer chats start with a document and go on for six messages, up to about 5.4K tokens.

How fast it feels depends on what you ask. Predictable text like code goes quickly, while creative writing is slower. When I used it normally, most replies landed somewhere between 65 and 100 tok/s. The first few after a restart are slower while everything warms up, and results move by 1 or 2% each time the model is reloaded.

### Why it's faster

Normally, two boards sharing a model take turns: one works while the other waits. With the patch, the second board doesn't wait. It guesses what comes next and starts on it while the main board is still finishing:

![What both boards do during five steps](docs/img/timeline-patched.svg)

When the guess is right, the next step is done about 16 ms later instead of about 25.5 ms. When it's wrong, that work gets thrown away and the step starts over. About a third of the guesses turn out right, which is enough to make a big difference. (This is a real stretch from the logs. The main board's times are measured, but where an early start ends is estimated from a normal step.)

### Is it still as smart?

As far as I can measure, yes. The model files are exactly the same, and only the way the math is scheduled changed. Rounding does shift a little, so the replies won't be word for word the same as without the patch.

| Check | Result |
|---|---|
| Picks the same top token as my reference run | 96.8% of the time (mean KL divergence 0.0128) |
| Perplexity, 3-token batches | 2.941 (2.950 unmodified) |
| [`bench/ee_eval`](bench/ee_eval/): 15 electrical engineering problems, 4 times each | 60 of 60 |

Keep in mind that this is one model on one pair of boards, and 15 problems isn't a lot.

### Standard benchmark (`llama-bench`)

| Test | tok/s |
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

These look low next to the numbers above because `llama-bench` doesn't guess ahead at all: no MTP drafting, and no early starts. It's still the easiest way to compare with other hardware. If you run it yourself, build the `llama-bench` target too, and keep `-lm mmap --repack 0`, or the main board runs out of memory.

## Hardware (per board)

| Part | Spec |
|---|---|
| Board | AMD BC-250 (Cyan Skillfish APU, gfx1013), BIOS P3.00 |
| CPU | 8 Zen 2 cores / 16 threads (unlocked from 6c/12t) |
| GPU | 40 RDNA2 CUs (unlocked from 24), locked at 1500 MHz |
| Memory | 16 GB GDDR6, shared between CPU and GPU (512 MiB VRAM carve-out) |
| Model share | 55% of the layers on the second board, 45% on the main board |

The boards are connected through an ordinary gigabit switch. A round trip takes 0.33 ms on average.

![Where each board's memory goes](docs/img/memory.svg)

As you can see, there isn't much room left.

## Software

- **OS:** [CachyOS](https://cachyos.org) with the [`linux-cachyos-bc250`](https://github.com/MastaG/linux-cachyos-bc250) kernel and its patched Mesa
- **40 CU unlock:** the kernel does it at boot (`amdgpu.bc250_cc_wgp_mask`), so both Vulkan and ROCm see all 40 CUs
- **8-core telemetry fix:** [`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock), which has to be reapplied at every boot (see below)
- **GPU governor:** [`cyan-skillfish-governor-smu`](https://github.com/filippor/cyan-skillfish-governor) 0.4.15, which I use to lock both GPUs at 1500 MHz
- **Inference:** [llama.cpp](https://github.com/ggml-org/llama.cpp), Vulkan (RADV) backend, with RPC to the second board. Both boards run the same build: upstream `1d113fe07` with [my patch](patches/). The comparison numbers come from stock `8ea3a8cca`
- **Model:** [Huihui Qwen4-35B-A3B abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF), in Unsloth's UD-IQ4_XS quant. It's about 30 GiB, and only 3B of its 35B parameters are active for each token
- **Extras:** image input, MCP tools in the web UI, and an OpenAI- and Anthropic-compatible API that I use with [Cline](https://github.com/cline/cline)

## What's in this repo

| Path | What it is |
|---|---|
| [`scripts/start-server.sh`](scripts/start-server.sh) | Starts `llama-server` across both boards |
| [`scripts/start-second-board.sh`](scripts/start-second-board.sh) | Starts the patched RPC server on the second board |
| [`patches/`](patches/) | The llama.cpp patch, made for upstream `1d113fe07` |
| [`docs/charts.py`](docs/charts.py) | Draws most of the charts on this page |
| [`docs/llama-cpp-changes.md`](docs/llama-cpp-changes.md) | What each part of the patch does, how much it helped, and what didn't work |
| [`scripts/gpu-clock.sh`](scripts/gpu-clock.sh) | Locks (or unlocks) the GPU clock on both boards |
| [`scripts/smu-telemetry-boot.sh`](scripts/smu-telemetry-boot.sh), [`config/bc250-smu-telemetry.service`](config/bc250-smu-telemetry.service) | Reapply the 8-core telemetry fix at boot |
| [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) | My GPU governor config |
| [`config/qwen4-emdash-token-ids.txt`](config/qwen4-emdash-token-ids.txt) | Token ids I ban so the model never writes em dashes |
| [`mcp/`](mcp/) | Tools the model can use (see below) |
| [`bench/bench.py`](bench/bench.py) | Measures load time, prompt processing, generation speed and network traffic |
| [`bench/ee_eval/`](bench/ee_eval/) | 15 electrical engineering problems with known answers, to check that a change didn't make the model worse |

## MCP tools

The model can use [MCP](https://modelcontextprotocol.io) tools while you chat in `llama-server`'s web page. I wrote four, and they all run on the main board:

| Server | Tool | What it does |
|---|---|---|
| [`ee_mcp.py`](mcp/ee_mcp.py) | `run_python` | Runs Python for engineering math. It has numpy, sympy and scipy, plus helpers for phasors, engineering notation, parallel impedance, symmetrical components, Δ/Y conversion, per-unit, E-series values and Laplace transforms. Every call gets a fresh process with time and memory limits. |
| [`web_mcp.py`](mcp/web_mcp.py) | `search_papers`, `web_search`, `fetch_page` | Searches papers (OpenAlex) and the web, and reads pages and PDFs. Papers, datasheets and official docs come first in the results. It uses Tavily, or free search engines if you don't have a key, and refuses to open local or private addresses. |
| [`spice_mcp.py`](mcp/spice_mcp.py) | `simulate_circuit` | Simulates circuits with ngspice (operating point, AC, DC and transient) and sums up things like the −3 dB point and overshoot. The tool writes the control commands itself, so a netlist can't run shell commands. |
| [`writing_mcp.py`](mcp/writing_mcp.py) | `get_writing_style` | Gives the model your writing style, so drafts sound like you. [`mcp/writing/style.md`](mcp/writing/style.md) is only an example, so replace it with your own. |

![How web_search finds sources](docs/img/search-flow.svg)

Every search runs twice at the same time: once as you asked it, and once limited to Q&A sites and Reddit, because search engines rarely bring those up by themselves. The two lists are merged, duplicates and blocked sites are dropped, and the rest is sorted so that papers and official docs come before forums and general web pages. The model then picks which pages to read.

To set the tools up:

```bash
python3 -m venv ~/mcp-venv && ~/mcp-venv/bin/pip install -r mcp/requirements.txt
sudo pacman -S ngspice                     # for the SPICE tool
mcp/make-config.sh ~/mcp-venv/bin/python   # writes mcp/mcp.json with this checkout's paths
```

`scripts/start-server.sh` picks up `mcp/mcp.json` by itself. For better web search, put a [Tavily](https://tavily.com) API key in `~/.config/web-mcp/tavily.key`. If you want to use a tool from somewhere else, like an editor over SSH, run `mcp/run.sh <name>` as a stdio server.

If you write your own tools with FastMCP, watch out: `llama-server` adds extra keys to every call (`conversation_id`, `cwd` and a few others), and FastMCP rejects them. These tools strip them first.

## Setup

This should get you from two freshly installed boards to a working chat page. I wrote it down from my own setup and haven't redone it on a clean install, so if something doesn't match, check that project's own README.

The *main board* is the one you talk to. The *second board* only runs a small helper program called the RPC server. Mine run CachyOS (main) and Bazzite (second).

**What you need:** two 16 GB BC-250s on a wired gigabit network, about 35 GB of free disk space on the main board for the model, and about 15 GB on the second so it can keep its share of the model.

### 1. Prepare each board

On both boards, you want all 40 CUs unlocked and the GPU allowed to use about 14 to 15 GiB of the memory.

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

The `ttm` options set how much memory the GPU can use, and `bc250_cc_wgp_mask` unlocks the CUs. If some of yours turn out to be unstable, use a smaller mask. To check that it worked, run `sudo dmesg | grep active_cu_number`, which should say 40.

**Bazzite.** Distrobox and Podman are already installed, so you only need to set the memory limits and reboot:

```bash
sudo rpm-ostree kargs --append=ttm.pages_limit=3932160 --append=ttm.page_pool_size=3932160
```

Bazzite's kernel doesn't have the `bc250_cc_wgp_mask` option. My second board unlocks its CUs at boot with [`bc250-cu-live-manager`](https://github.com/WinnieLV/bc250-cu-live-manager), which needs `umr`. Follow its README, and test for glitches and wrong results before you make the unlock permanent. These units were turned off at the factory, sometimes for a reason.

### 2. 8-core boards: fix the telemetry

You can skip this if your board runs 6 CPU cores.

With all 8 cores on and the stock SMU firmware, the `linux-cachyos-bc250` kernel misreads the sensors. You'll see a GPU temperature of 0 °C and clocks and voltages that make no sense. That's a real problem, because the governor can't slow the GPU down when it gets hot.

[`bc250-smu-unlock`](https://github.com/rw-r-r-0644/bc250-smu-unlock) fixes it while the system is running. Be aware that it's a proof of concept that exploits a firmware bug. It only supports BIOS 3, and it's gone after a reboot. Try it by hand first, from its own folder:

```bash
sudo python3 unlock.py && sudo python3 patcher.py
sudo python3 patcher.py --check   # all sites should read OK
```

If that works, make it run at every boot, before the governor starts. Run this from this repo, with the `bc250-smu-unlock` folder next to it:

```bash
sudo cp -r ../bc250-smu-unlock /opt/bc250-smu-unlock
sudo install -m755 scripts/smu-telemetry-boot.sh /opt/bc250-smu-unlock/apply-boot.sh
sudo cp config/bc250-smu-telemetry.service /etc/systemd/system/
sudo systemctl enable bc250-smu-telemetry.service
```

The script does nothing on 6 cores, and tries up to three times if the SMU is busy. If an unlock goes wrong, you may have to shut down and pull the power to get the SMU back to normal.

### 3. Lock the GPU clock

Install `cyan-skillfish-governor-smu` on both boards. On CachyOS it's in the AUR. On Bazzite, get it from the author's COPR (`filippor/bazzite`) with `rpm-ostree install`, then reboot.

On CachyOS, [`config/cyan-skillfish-governor-smu.toml`](config/cyan-skillfish-governor-smu.toml) is the full config I use. On Bazzite, leave out the last two sections, `[gpu-usage]` and `[gpu]`, because they're meant for the `linux-cachyos-bc250` kernel.

```bash
sudo cp config/cyan-skillfish-governor-smu.toml /etc/cyan-skillfish-governor-smu/config.toml
sudo systemctl enable --now cyan-skillfish-governor-smu
sudo systemctl restart cyan-skillfish-governor-smu
cyan-skillfish-performance-mode --fixed-frequency 1500
```

This matters more than you'd think. Without the lock, the governor lowers the clock every time one board waits for the other, and fixing that was one of my biggest early speedups. I also tried 2000 MHz, but my main board went from 64 to 83 °C in two minutes at 167 W, so watch your temperatures if you go higher.

The start script can lock both boards for you, as long as the main board can log in to the second one with an SSH key:

```bash
ssh-keygen -t ed25519                  # skip if you already have a key
ssh-copy-id <user>@<second-board-ip>
```

### 4. Build llama.cpp

Build it **on the main board** and copy the result over. Both boards have to run the same build anyway, and compiling on the second one can use up its memory if a model is loaded.

Make the same Fedora container on **both** boards. On CachyOS, also add `--additional-flags "--image-volume ignore"` to `distrobox create`.

```bash
distrobox create --name llama --image registry.fedoraproject.org/fedora:43
distrobox enter llama
sudo dnf install -y git cmake gcc-c++ glslc vulkan-loader-devel spirv-headers-devel openssh-clients \
  mesa-vulkan-drivers vulkan-tools openssl-devel libcurl-devel
vulkaninfo --summary                   # should list "AMD BC-250 (RADV GFX1013)"
```

Then, inside the container on the main board, download this repo and llama.cpp, and apply the patch:

```bash
cd ~
git clone https://github.com/a-desaulniers/bc250-dual-inference
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp

git checkout 1d113fe07aaf9ab8cd2348b386df10c6df711374
git apply ~/bc250-dual-inference/patches/llama.cpp-1d113fe07-bc250.patch
```

Build it, then copy the programs and scripts to the same places on the second board:

```bash
cmake -B build -DGGML_VULKAN=ON -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server ggml-rpc-server -j8

ssh <user>@<second-board-ip> mkdir -p llama.cpp/build
scp -r build/bin <user>@<second-board-ip>:llama.cpp/build/
scp -r ~/bc250-dual-inference <user>@<second-board-ip>:
```

This works if your user name is the same on both boards, because the programs look for their libraries in the folder they were built in. If it isn't, build on each board instead.

**Always run the same build on both boards.** The patch changes how they talk to each other, and nothing will warn you if they don't match.

### 5. Download the model

You only need it on the main board. The second one gets its share over the network.

```bash
mkdir -p ~/models && cd ~/models
B=https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/resolve/main/unsloth/UD-IQ4_XS
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf     # 20.5 GB
curl -L -C - -O $B/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf     # 11.5 GB
curl -L -C - -o mmproj-Qwen4-35B-A3B-F16.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf   # 0.9 GB, for images
```

This is an uncensored version. If you'd rather have the original, [Unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) has the same file names under `UD-IQ4_XS/` and runs at the same speed. Whichever one you pick, make sure it still has the MTP layer (`nextn_predict_layers = 1` in its metadata). Some uncensored versions drop it, and that makes replies slower.

### 6. Start both boards

Start the **second board first**, from its home folder:

```bash
distrobox enter llama -- bc250-dual-inference/scripts/start-second-board.sh
```

The RPC server has no password, so only run it on a network you trust. If the main board can't reach it, open TCP port 50052 in the second board's firewall. It saves the second board's share of the model to disk, so it starts faster next time.

**Then start the main board.** The API key can be anything you like:

```bash
distrobox enter llama
cd ~/bc250-dual-inference
PATCHED=1 RPC_HOST=<second-board-ip> API_KEY=<your-key> scripts/start-server.sh
```

The first start takes longer, because about 13 GB has to go over the network. After that it takes about two minutes. Add `SECOND_BOARD=<user>@<second-board-ip>` if your user name is different on the second board.

### 7. Check that it works

```bash
curl -s http://localhost:8080/health       # {"status":"ok"} once the model is loaded

curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer <your-key>" -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Explain how a diesel engine works."}],"max_tokens":400}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

Run the second command a couple of times, because the first reply is always slow. You should see somewhere around 65 to 100 tok/s, depending on the text.

Now open `http://<main-board-ip>:8080` in a browser, put your key in the settings, and start chatting. If it won't open from another computer, allow TCP port 8080 in the main board's firewall.

If something's wrong:

| Problem | What it probably is |
|---|---|
| The main board can't connect | The second board's server isn't running, or its firewall is blocking port 50052 |
| Much slower than expected | The clock lock didn't work (the start script prints a warning), or not all 40 CUs are on |
| Out of memory while loading | The `ttm` options aren't active, or something else is using memory. You can save some by turning image support off with `MMPROJ=` (empty) |
| Errors or gibberish right after an update | The two boards are running different builds |

### Running it without the patch

If you'd rather use plain llama.cpp, build it the same way without `git apply`, on both boards. Then start the second board with `llama.cpp/build/bin/ggml-rpc-server -H 0.0.0.0 -p 50052 -c`, and leave out `PATCHED=1` on the main one. I used commit `8ea3a8cca` and got about 50 tok/s.

### Server settings

This is what `scripts/start-server.sh` runs. You can change most of it with environment variables, which are listed at the top of the script:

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

- llama.cpp lists the second board first, so `--tensor-split` is *second, main*. The second board gets 55% of the layers because the main board also has to hold a big embedding table.
- Leave context checkpoints on (`-ctxcp 8`). Chat pages can drop the model's earlier thinking from the history, and without checkpoints it then has to reread the whole conversation every time you reply.
- The image model goes on the second board, so the main board has more room for everything else.
- `PATCHED=1` raises `-b` to 8192 and turns on the switches described in [docs/llama-cpp-changes.md](docs/llama-cpp-changes.md).

## Speed history

![Generation speed over each change](docs/img/speed-history.svg)

| tok/s | What changed |
|---|---|
| 32 | Where I started |
| 38.1 | Better launch flags |
| 42 | MTP speculative decoding |
| 46.4 | Locking both boards at 1500 MHz |
| 47.8 | CachyOS with the `linux-cachyos-bc250` kernel |
| **78.9** | The patch in this repo |

All of these come from the same test, [`bench/bench.py`](bench/bench.py): three prompts, right after a fresh start. It includes the slow first replies, so the last number is lower than the ones at the top of the page.

## Power and thermals

![Main board power and energy per token](docs/img/power.svg)

While it writes, the main board's chip draws about 75 W. That's 6 W more than without the patch, because the CPUs keep checking for work instead of going to sleep. But it finishes a lot sooner, so each token takes about 30% less energy. This is only the main board, because the power sensor on my second board always reads 0 W.

During my heaviest tests, the main board reached 64 °C and the second board's CPU reached 80 °C.

These are readings from the chip itself, so expect more at the wall. Idle power stays at 53 W because the GPU clock is locked. If you won't be using the server for a while, turn the lock off.

## Things that tripped me up

- **Fedora containers on Arch:** the image can come with an SELinux volume (`/sys/fs/selinux`) that doesn't work on Arch. Create the container with `--additional-flags "--image-volume ignore"`.
- **`distrobox-host-exec` on Arch** needs the `flatpak` package installed on the host.
- **The GPU is `card1` on CachyOS** but `card0` on Bazzite, so scripts that read `/sys/class/drm/card0` break.
- **Memory is tight.** With the model loaded, the main board has about 1 GiB free and the second about 0.2 GiB, and both use some compressed swap (zram).
- **A third board probably won't make it faster.** The boards mostly take turns, so another one mainly gives you room for a bigger model. I've only tested the patch with two.

## Credits

I built on a lot of other people's work:

- [MastaG/linux-cachyos-bc250](https://github.com/MastaG/linux-cachyos-bc250): kernel, Mesa and BC-250 fixes
- [rw-r-r-0644/bc250-smu-unlock](https://github.com/rw-r-r-0644/bc250-smu-unlock): SMU unlock and 8-core telemetry patch
- [filippor/cyan-skillfish-governor](https://github.com/filippor/cyan-skillfish-governor): GPU governor
- [WinnieLV/bc250-cu-live-manager](https://github.com/WinnieLV/bc250-cu-live-manager): 40 CU unlock at runtime, on the second board
- [duggasco/bc250-40cu-unlock](https://github.com/duggasco/bc250-40cu-unlock): the original 40 CU research
- [Trecto34/PreonStar](https://github.com/Trecto34/PreonStar) and [iTroy0/Keyhole](https://github.com/iTroy0/Keyhole): the idea of guessing from a smaller vocabulary (I only used the idea, not the code)
- [Naster17/llama250.cpp](https://github.com/Naster17/llama250.cpp) (MIT): the longer warm-up and several of the Vulkan changes in the patch
- llama.cpp pull requests [#35586](https://github.com/ggml-org/llama.cpp/pull/35586) by candrews (q4_K/q5_K loads) and [#28507](https://github.com/ggml-org/llama.cpp/pull/28507) by MelonUsk1337 (shared-memory staging), both used in the patch
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [huihui-ai](https://huggingface.co/huihui-ai) and [Unsloth](https://huggingface.co/unsloth) for the engine and the model files
- The charts use matplotlib's sketch mode and the [Patrick Hand](https://fonts.google.com/specimen/Patrick+Hand) font (SIL Open Font License)
