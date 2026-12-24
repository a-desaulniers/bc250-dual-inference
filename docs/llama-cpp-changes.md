# Changes to llama.cpp

[`patches/llama.cpp-1d113fe07-bc250.patch`](../patches/llama.cpp-1d113fe07-bc250.patch) is made for two BC-250 boards running Qwen4-35B-A3B over `ggml-rpc-server`. It is an experiment that works on this setup, not a general-purpose fork. It was written with AI assistance (Claude Code).

The boards must run the same patched build. Most parts can be switched off separately, so each one can be measured.

## Where the time goes

With MTP drafting, one step checks up to three tokens and yields about 2.1. In the patched build a step takes about 25.5 ms, or about 16 ms when an early start turned out right, which happens for about a third of them. Per step, the second board works about 13 ms and the main board about 9 ms; drafting and sampling take the rest.

For comparison, this is a stock build on a short prompt, at about 52 tok/s. The boards take turns, so the parts add up. GPU times come from llama.cpp's Vulkan profiler (`GGML_VK_PERF_LOGGER=1`), network time from the interface byte counters, and the last part is what remains.

![Where the time goes per generated token, stock build](img/token-time.svg)

## Replies

| Change | Switch | Measured |
|---|---|---|
| **Early start.** While the main board finishes a step, the second board already begins the next one with the most likely tokens. If the guess was wrong, its state is rolled back. | `LLAMA_AHEAD=1` | One of the largest gains |
| **Chained early start.** A step that began early can itself start the next one early. Two probability gates keep it from guessing when it is unlikely to pay off. | `LLAMA_AHEAD_CHAIN_MIN_P=0.85`, `LLAMA_AHEAD_CHAIN_DRAFT_P=0.7` | Edits 141 → 152 tok/s, typo fixing 135 → 157, ordinary replies unchanged |
| **Active waiting.** Both boards poll for up to N ms before they sleep on the network or a GPU fence. Uses more CPU power. | `GGML_SPIN_MS=40` | 4–5% |
| **Node order for the second board.** The RPC backend has no `graph_optimize`, so the second board ran the graph in its raw order. The main board now plans it. Assumes both boards have the same kind of GPU. | `GGML_SCHED_OPTIMIZE_RPC=1` | 2–4%, together with the next one |
| **Delta net state written in place.** The recurrent state goes straight to the state cache instead of through an extra copy. | `GGML_VK_GDN_STATE_CPY=1` | see above |
| **MTP catch-up folded into the first draft.** | on; `LLAMA_MTP_DEFER=0` turns it off | about 5% |
| **Smaller vocabulary for drafts.** Drafts only score the first N token ids. The main model still uses the full vocabulary, so this limits which guesses can be made, not which tokens can be written. | `LLAMA_MTP_HEAD_VOCAB=98304` | Covers 99.7% of reply tokens in the test |
| **Kernel tuning for this GPU**, and 32-wide subgroups for the expert layers. | `GGML_VK_RDNA1_TUNE=1`, `GGML_VK_MOE_SG=32` | The second one is a tiny gain |

Upstream's Vulkan graph replay costs about 5% here, so the scripts turn it off with `GGML_VK_DISABLE_GRAPH_REPLAY=1`.

## Prompts and follow-ups

| Change | Switch | Measured |
|---|---|---|
| **Overlap.** On long prompts, both boards work at the same time on different batches. | on; `GGML_SCHED_OVERLAP=0` turns it off; needs a large `-b` | about 30% faster |
| **Checkpoints on the boards.** The model's state is saved in GPU memory on each board instead of being copied over the network. | `LLAMA_CKPT_DEVICE=4` | Follow-ups start after 0.3 s instead of 1.5 s |

## Bug fixes

**Images no longer slow down everything after them.** When an image arrives, llama.cpp switches to a compute graph that takes the image data directly on the first GPU, and it never switches back. With the layers split over RPC, all later text then ran on that graph: prompts fell from 656 to 377 tok/s and replies from 103 to 89, until the server was restarted. The patch returns to the normal graph with the next text batch (`src/llama-context.cpp`). After images, speeds now stay at about 660 and 103 tok/s.

**The second board survives a killed server.** Stock `ggml-rpc-server` dies without a message if the main board's `llama-server` is killed while the second board is sending it data (an unhandled `SIGPIPE`). The patch fixes that, so the second board stays up and takes the next connection.

## Accuracy

The changes alter rounding, not weights. The results are in the [README](../README.md#does-the-patch-affect-accuracy). Two further checks:

- **Early starts don't disturb the model's state.** Next-token log-probabilities after a generated reply, against a full reread of the same tokens, differ by 0.219 on average with early starts and by 0.220 without. Reading the same text in two pieces, with nothing generated, gives 0.211. That is the rounding from batch sizes.
- **Checkpoints on the boards restore exactly.** 8 of 8 resumed chats gave the same numbers as with checkpoints in host memory.

After a stopped reply, a later greedy reply can be worded differently with early starts on than with them off. The measurements above point to rounding, not to a wrong state.

`GGML_VK_RDNA1_WG_LARGE=2` is in the patch but **should stay off**: it was about 1–2% faster, but the top token agreed with the reference in 95.0% of cases instead of 96.8%.

## What didn't help

- Moving a layer from one board to the other, in either direction
- Smaller or usage-ranked draft vocabularies, and a q4_K draft head
- `--spec-draft-sampling probabilistic`
- Starting early with the second most likely token (right in only 32% of the cases where the first was wrong)
- Skipping the indexer's scoring on short contexts
- A ready-made tuned MTP layer
- DFlash2 drafting instead of MTP: 45.5 tok/s against 48.0 on a stock build
- Wider fused expert kernels, and three attempts at a faster q5_K kernel, which is limited by calculation rather than memory
- 2000 MHz on the main board: too hot with this cooling (1850 MHz is fine, see the [README](../README.md#8-optional-run-at-1850-mhz))
- Reserving the 512 MiB of dedicated memory for the text model

## Origins

Parts of the patch come from [Naster17/llama250.cpp](https://github.com/Naster17/llama250.cpp) (MIT), llama.cpp pull request [#35586](https://github.com/ggml-org/llama.cpp/pull/35586) by candrews, and [#28507](https://github.com/ggml-org/llama.cpp/pull/28507) by MelonUsk1337. The code comments mark most of these places. Drafting from a smaller vocabulary was done before in [PreonStar](https://github.com/Trecto34/PreonStar) and [Keyhole](https://github.com/iTroy0/Keyhole); the idea came from there, the code did not. llama.cpp itself is MIT licensed.
