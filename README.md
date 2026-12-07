# Unlimited-SVG

Nix packaging for **Baidu Unlimited-SVG**, an image-to-SVG model that redraws a
raster image as editable SVG vector graphics.

* Model: <https://huggingface.co/baidu/Unlimited-SVG>
* Code: <https://github.com/baidu/Unlimited-SVG>
* Quantized GGUF build: <https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF>

The model weights and remote code are **downloaded while the Nix packages are
built**, never when the programs run. The Python packages use the original
safetensors weights, the Rust package uses community GGUF quantizations. Both
run fully offline afterwards.

## Packages

The flake exposes three ways to run the model, from closest to upstream to the
smallest and most portable:

### 1. `original` — upstream Python script

The upstream `infer_hf.py` from
<https://github.com/baidu/Unlimited-SVG>, unmodified. A wrapper creates a small
writable Hugging Face cache whose snapshot entries are symlinks into the Nix
store, so the upstream `snapshot_download()` call succeeds with
`HF_HUB_OFFLINE=1`.

```console
nix build .#original
./result/bin/unlimited-svg-original input.png
# writes output.svg and output.txt in the current directory
```

The script requires CUDA and uses the full BF16 model (about 6.7 GB of weights).
Its 2048×2048 input is hard-coded and needs roughly 16 GB of VRAM; on an 8 GB
GPU it runs out of memory while encoding the image. Use the `cli` package at
`--base-size 1024` or the `rust` package on smaller cards.
Use `UNLIMITED_SVG_CACHE=/path` if you want the cache somewhere other than
`$XDG_CACHE_HOME/unlimited-svg`.

### 2. `cli` — improved Python command line (default)

Point directly at the model in the Nix store, adds a normal argument parser,
validates the generated SVG, and gives clearer errors.

```console
nix run . -- input.png -o output.svg
# or
nix build .#cli
./result/bin/unlimited-svg input.png -o output.svg
```

Useful options:

```console
unlimited-svg --help
unlimited-svg input.png -o out.svg --base-size 1024      # fits in 8 GB VRAM
unlimited-svg input.png -o out.svg --temperature 0.6 --seed 42
unlimited-svg input.png -o - --raw-output out.txt         # SVG on stdout
```

The default 2048×2048 input needs more than 8 GB of VRAM; on an 8 GB card use
`--base-size 1024 --image-size 1024` as shown above.

Generation stops as soon as the root `</svg>` is complete, and the default
repetition penalty (`--repetition-penalty 1.1`) prevents the greedy decoder from
falling into token loops on dense images. Pass `--repetition-penalty 1.0
--no-repeat-ngram-size 0` to disable those safeguards.

Documentation and links in the program are the same as the upstream model:
<https://huggingface.co/baidu/Unlimited-SVG>.

### 3. `rust` — quantized GGUF / llama.cpp

A small Rust CLI that runs the Q5_K_M GGUF quantization with llama.cpp's
multimodal (`mtmd`) support on the GPU. This is the best option when VRAM is
tight: the quantized text model is about 2.2 GB instead of 6.7 GB. In total it
needs roughly 7 GB of VRAM at the default 2048×2048 input (text model plus
BF16 projector plus the 32k-token KV cache), so it works on an 8 GB card.

```console
nix run .#rust -- input.png -o output.svg
# or
nix build .#rust
./result/bin/unlimited-svg-rs input.png -o output.svg
```

It uses the same `<image> SVG:` prompt and the `deepseek-ocr` chat template as
the GGUF model card. Unlike the Python packages, there is no smaller-view
option: this projector is converted for a single fixed 2048×2048 view and its
position tables are stored at that size, so the image is always padded to 2048
and lowering the input size would not save VRAM. Useful options:

```console
unlimited-svg-rs --help
unlimited-svg-rs input.png -o out.svg --max-new-tokens 8000
unlimited-svg-rs input.png -o out.svg --raw-output out.txt
unlimited-svg-rs input.png -o out.svg --temperature 0.6 --seed 42
unlimited-svg-rs input.png -o out.svg --threads 8
```

Like the Python CLI, it stops at the complete root `</svg>` and applies a
repetition penalty of `1.1` by default. Greedy decoding on dense schematics and
posters can otherwise end in a loop such as `H5V173H5V173...` until the token
limit. Use `--repetition-penalty 1.0 --no-repeat-ngram-size 0` to restore raw
greedy decoding.

The Rust CLI additionally constrains generation with a built-in GBNF grammar
for well-formed SVG. The grammar requires matching open and close tags, and it
cannot terminate early: the end-of-generation token is only available after the
outer `<svg>` element has been closed. Pass `--no-grammar` to disable this and
sample raw model text. The raw model output is not written unless
`--raw-output` is given.

The package pins:

* llama.cpp `ce94c097bc2e6d8023728ce9f85de8247264d8b7` plus the
  `llama.cpp-unlimited-svg.patch` projector patch from the GGUF repository;
* `Unlimited-SVG-Q5_K_M.gguf` and `mmproj-Unlimited-SVG-BF16.gguf`,
  fetched at build time;
* CUDA architecture `sm_120` (Blackwell). Change `CMAKE_CUDA_ARCHITECTURES`
  in `nix/rust.nix` for a different GPU.

The binary defaults to the model files embedded in its wrapper. Override them
with `--model`/`--mmproj` or `UNLIMITED_SVG_GGUF_MODEL` /
`UNLIMITED_SVG_GGUF_MMPROJ`.

## Requirements

* `x86_64-linux`;
* an NVIDIA GPU and driver for CUDA inference (both implementations use CUDA);
* VRAM: the Python packages use the full BF16 weights and need roughly 16 GB
  at the default 2048×2048 input (8 GB works with `cli --base-size 1024`); the
  quantized Rust package needs about 7 GB and works on an 8 GB card;
* `allowUnfree = true` is already set by the flake for the CUDA-enabled
  PyTorch wheels and CUDA toolchain.

CPU-only inference is not supported by the upstream Python code and is not
enabled in the Rust package.

## How the model is fetched

`nix/model.nix` pins the Hugging Face revision
`b639846504cd82058351bd2db65da17c4a848b6c` and downloads every file with a
fixed SHA-256 hash. `nix/gguf.nix` does the same for revision
`5456e4ab01c7bec56a28f9dd7d6097adfde5d811` of the GGUF repository. Nix stores
the files read-only in `/nix/store`; nothing is downloaded when the resulting
programs execute.

## License

The model, the upstream inference code, and this packaging are distributed
under the MIT license. The original copyright notice is reproduced below.

```
MIT License

Copyright (c) 2026 Baidu
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The GGUF conversion and its projector patch are published by Xylolabs at
<https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF>.
