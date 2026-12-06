# nibarcan

A faster fork of [nib](https://github.com/Chromadera/nib) for running the Inkling 2 Mini language model on your own AMD GPU. Chat in the browser, or connect any OpenAI-compatible app.

## Requirements

- Linux with [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/) installed (`setup.sh` tells you what to install if it is missing)
- AMD Radeon RX 7900 XTX (other RDNA3 or RDNA4 cards with 20 GB or more may work, but are untested)
- 19 GB of free disk space

## Install and run

```bash
git clone https://github.com/krvpt/nibarcan.git
cd nibarcan
./setup.sh   # builds nib and downloads the model
./run.sh     # starts the server
```

Then open http://127.0.0.1:4444, or point an OpenAI-compatible app at `http://127.0.0.1:4444/v1` with the model name `inkling-2-mini`.

## Options

- `NIB_CTX=131072 ./run.sh` uses a shorter context to save VRAM
- `NIB_PORT=8080 ./run.sh` changes the port
- `NIB_SPARSE=0 ./run.sh` uses exact dense attention instead of the default sparse attention, which approximates after about 14,000 tokens of chat but stays fast on long chats

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.png">
  <img alt="Prefill and decode speed from 4k to 256k context, measured December 5, 2026. nibarcan is faster than nib 0.5.1 at every length; at 256k, prefill is 4,758 vs 3,511 tok/s and decode is 135 vs 111 tok/s." src="assets/ladder-light.png">
</picture>

Decode speed depends on what the model writes: code that repeats text already in the chat decodes faster than new reasoning.

<details>
<summary>Numbers and method</summary>

Compared with upstream nib v0.5.1 using its recommended settings, on one RX 7900 XTX at a 310 W power limit. Each row starts with an empty cache, reads that much of a real coding session, then writes a 2,048-token reply at temperature 1 (682 tokens at 256k, where the context runs out). Median of 3 runs.

| Context | nib prefill | nibarcan prefill | nib decode | nibarcan decode |
|---|---|---|---|---|
| 4k | 4,383 tok/s | 5,066 tok/s | 136 tok/s | 173 tok/s |
| 16k | 4,314 tok/s | 5,137 tok/s | 132 tok/s | 148 tok/s |
| 32k | 4,110 tok/s | 4,949 tok/s | 147 tok/s | 170 tok/s |
| 64k | 3,725 tok/s | 4,482 tok/s | 134 tok/s | 154 tok/s |
| 96k | 3,667 tok/s | 4,639 tok/s | 147 tok/s | 153 tok/s |
| 128k | 3,626 tok/s | 4,707 tok/s | 153 tok/s | 160 tok/s |
| 192k | 3,564 tok/s | 4,754 tok/s | 137 tok/s | 207 tok/s |
| 256k | 3,511 tok/s | 4,758 tok/s | 111 tok/s | 135 tok/s |

Prefill speed is steady from run to run. Decode speed varies with the text each run happens to write.

</details>

## Credits

Based on [nib](https://github.com/Chromadera/nib) (Apache 2.0), with ideas from [Arcan](https://github.com/Azcar15/Arcan) (MIT). Licensed under Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
