#!/usr/bin/env python3
"""Convert a raster image to an editable SVG with Baidu Unlimited-SVG.

This is a friendlier command line wrapper around the upstream inference
script.  The model itself is unchanged: it is the remote code and weights
from https://huggingface.co/baidu/Unlimited-SVG (MIT licensed).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree

__version__ = "1.0.0"

DEFAULT_MODEL = "baidu/Unlimited-SVG"
DEFAULT_PROMPT = "<image> SVG:"
DEFAULT_SIZE = 2048


def log(message: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(f"unlimited-svg: {message}", file=sys.stderr, flush=True)


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image(source: Path, destination: Path, size: int, pad_color: tuple[int, int, int]) -> None:
    from PIL import Image, ImageOps

    with Image.open(source) as image:
        prepared = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)),
            (size, size),
            method=Image.Resampling.BICUBIC,
            color=pad_color,
        )
        prepared.save(destination)


def load_model(model_path: str, device: str, dtype: str, quiet: bool):
    import torch
    from pathlib import Path as _Path
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. The upstream model hard-codes CUDA inference; "
                "use the SVG/GGUF Rust package on machines without an NVIDIA GPU."
            )
        device = "cuda"

    if device != "cuda":
        raise RuntimeError(
            "The upstream Unlimited-SVG inference code only supports CUDA. "
            "Use --device cuda (or --device auto)."
        )

    if dtype == "auto":
        dtype = "bfloat16"

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype)
    if torch_dtype is None:
        raise RuntimeError(f"Unsupported dtype: {dtype}")

    log(f"loading tokenizer from {model_path}", quiet=quiet)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    options = {"low_cpu_mem_usage": True}
    weights = list(_Path(model_path).glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

    log(f"loading model from {model_path} ({dtype})", quiet=quiet)
    model = (
        AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch_dtype,
            attn_implementation="eager",
            **options,
        )
        .eval()
        .to(device)
    )
    return model, tokenizer


def make_svg_stop_criteria(tokenizer):
    """Stop once the root ``<svg>`` element has been closed.

    The model occasionally emits nested ``<svg>`` elements, so a plain search
    for the first ``</svg>`` would truncate valid output.  This keeps a small
    tag-depth counter and only stops when the outermost element is complete.
    """
    from transformers import StoppingCriteria

    class StopOnSvg(StoppingCriteria):
        def __init__(self):
            super().__init__()
            self.processed = 0
            self.pending = ""
            self.depth = 0
            self.seen_open = False

        def __call__(self, input_ids, scores, **kwargs):
            length = input_ids.shape[-1]
            if length <= self.processed:
                return False

            new_ids = input_ids[0, self.processed :].tolist()
            self.processed = length
            text = self.pending + tokenizer.decode(new_ids, skip_special_tokens=True)

            for tag in SVG_TAG_RE.findall(text):
                if tag.startswith("</"):
                    if self.depth:
                        self.depth -= 1
                elif not tag.rstrip().endswith("/>"):
                    self.depth += 1
                    self.seen_open = True

            # Keep a possibly incomplete trailing tag for the next step.
            last_bracket = text.rfind("<")
            if last_bracket >= 0 and text.find(">", last_bracket) < 0:
                self.pending = text[last_bracket:]
            else:
                self.pending = ""

            return self.seen_open and self.depth == 0

    return StopOnSvg()


def install_generate_override(model, tokenizer, args) -> None:
    from transformers import StoppingCriteriaList

    original_generate = model.generate
    stop_on_svg = StoppingCriteriaList([make_svg_stop_criteria(tokenizer)])

    def generate(*call_args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        kwargs.pop("top_k", None)
        kwargs.update(
            max_new_tokens=args.max_new_tokens,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            repetition_penalty=args.repetition_penalty,
            stopping_criteria=stop_on_svg,
        )
        if args.temperature > 0:
            kwargs.update(
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        else:
            kwargs.update(do_sample=False)
        return original_generate(*call_args, **kwargs)

    model.generate = generate


SVG_TAG_RE = re.compile(r"<svg\b[^>]*>|</svg\s*>")


def extract_svg(raw: str) -> Optional[str]:
    """Extract the root SVG, accounting for nested <svg> elements."""
    start = raw.find("<svg")
    if start < 0:
        return None

    depth = 0
    position = start
    while True:
        open_bracket = raw.find("<", position)
        if open_bracket < 0:
            return None

        if raw.startswith("</svg", open_bracket):
            close_bracket = raw.find(">", open_bracket)
            if close_bracket < 0 or depth == 0:
                return None
            depth -= 1
            if depth == 0:
                return raw[start : close_bracket + 1]
            position = close_bracket + 1
        elif raw.startswith("<svg", open_bracket):
            following = raw[open_bracket + 4 : open_bracket + 5]
            if following in ("", " ", "\t", "\n", "\r", ">", "/"):
                close_bracket = raw.find(">", open_bracket)
                if close_bracket < 0:
                    return None
                if raw[open_bracket:close_bracket].rstrip().endswith("/"):
                    if depth == 0:
                        return raw[start : close_bracket + 1]
                else:
                    depth += 1
                position = close_bracket + 1
            else:
                position = open_bracket + 4
        else:
            position = open_bracket + 1


def write_text(path: Optional[str], text: str, *, force: bool) -> None:
    if path is None or path == "-":
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        return
    target = Path(path)
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists (use --force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unlimited-svg",
        description=(
            "Redraw a raster image as an editable SVG with Baidu Unlimited-SVG. "
            "By default the model is loaded from the local Nix store and no "
            "network access is performed."
        ),
        epilog=(
            "Examples:\n"
            "  unlimited-svg logo.png\n"
            "  unlimited-svg photo.jpg -o photo.svg --temperature 0.6\n"
            "  unlimited-svg diagram.png --base-size 1024 --max-new-tokens 8000\n"
            "\n"
            "The upstream model is MIT licensed. Model: "
            "https://huggingface.co/baidu/Unlimited-SVG"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("image", type=Path, help="input image (PNG, JPEG, WebP, ...)")

    output = parser.add_argument_group("output")
    output.add_argument(
        "-o",
        "--output",
        default=None,
        help="SVG output path, or '-' for stdout (default: <image stem>.svg)",
    )
    output.add_argument(
        "--raw-output",
        default=None,
        help="raw model output path, or '-' for stdout (default: <output stem>.txt)",
    )
    output.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing output files",
    )
    output.add_argument(
        "--allow-invalid",
        action="store_true",
        help="write the SVG even if it is not well-formed XML",
    )

    model = parser.add_argument_group("model")
    model.add_argument(
        "--model-path",
        default=os.environ.get("UNLIMITED_SVG_MODEL"),
        help=(
            "local model directory (default: $UNLIMITED_SVG_MODEL, otherwise "
            "the Hugging Face cache for baidu/Unlimited-SVG)"
        ),
    )
    model.add_argument(
        "--device",
        choices=("auto", "cuda"),
        default="auto",
        help="inference device (the upstream code requires CUDA)",
    )
    model.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"),
        default="auto",
        help="model dtype",
    )
    model.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="prompt passed to the model",
    )
    model.add_argument(
        "--base-size",
        type=int,
        default=DEFAULT_SIZE,
        help="global view size in pixels",
    )
    model.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="local/global image size in pixels (default: --base-size)",
    )
    model.add_argument(
        "--crop",
        action="store_true",
        help="enable dynamic tiling (upstream default is disabled)",
    )

    sampling = parser.add_argument_group("generation")
    sampling.add_argument(
        "--max-new-tokens",
        type=int,
        default=30000,
        help="maximum number of generated tokens",
    )
    sampling.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; 0 means greedy decoding",
    )
    sampling.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="nucleus sampling probability (only used when temperature > 0)",
    )
    sampling.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="repetition penalty (1.0 disables it)",
    )
    sampling.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="block repeated n-grams of this many tokens (0 disables the block list)",
    )
    sampling.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for sampling",
    )

    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="suppress progress messages",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.image.is_file():
        parser.error(f"input image not found: {args.image}")

    if args.image_size is None:
        args.image_size = args.base_size

    if "<image>" not in args.prompt:
        parser.error("--prompt must contain the <image> placeholder")

    if args.output is None:
        args.output = f"{args.image.stem}.svg"
    if args.raw_output is None:
        args.raw_output = (
            f"{args.image.stem}.txt" if args.output == "-" else f"{Path(args.output).with_suffix('.txt')}"
        )
    if args.output == "-" and args.raw_output == "-":
        parser.error("--output and --raw-output cannot both be '-'")

    for path in (args.output, args.raw_output):
        if path not in (None, "-") and Path(path).exists() and not args.force:
            parser.error(f"{path} already exists (use --force to overwrite)")

    try:
        import torch
    except ImportError as error:
        log(f"PyTorch is not available: {error}", quiet=args.quiet)
        return 1

    try:
        if args.seed is not None:
            torch.manual_seed(args.seed)

        model_path = args.model_path
        if not model_path:
            from huggingface_hub import snapshot_download

            log(f"resolving {DEFAULT_MODEL} from the Hugging Face cache", quiet=args.quiet)
            model_path = snapshot_download(DEFAULT_MODEL)

        model, tokenizer = load_model(model_path, args.device, args.dtype, args.quiet)
        install_generate_override(model, tokenizer, args)

        with tempfile.TemporaryDirectory(prefix="unlimited-svg-") as temporary:
            directory = Path(temporary)
            prepared = directory / "input.png"
            canvas = max(args.base_size, args.image_size)
            log(
                f"preparing {args.image} at {canvas}x{canvas}",
                quiet=args.quiet,
            )
            prepare_image(args.image, prepared, canvas, (127, 127, 127))

            log("generating SVG (this can take a while)", quiet=args.quiet)
            with torch.inference_mode():
                raw = model.infer(
                    tokenizer,
                    prompt=args.prompt,
                    image_file=str(prepared),
                    output_path=str(directory),
                    base_size=args.base_size,
                    image_size=args.image_size,
                    crop_mode=args.crop,
                    eval_mode=True,
                )

    except torch.cuda.OutOfMemoryError:
        log(
            "CUDA out of memory. Try --base-size 1024 (and --image-size 1024), "
            "a smaller --max-new-tokens, or the quantized Rust/GGUF package.",
            quiet=args.quiet,
        )
        return 1
    except (RuntimeError, OSError, ValueError) as error:
        log(str(error), quiet=args.quiet)
        return 1

    if not isinstance(raw, str) or not raw.strip():
        log("the model returned no output", quiet=args.quiet)
        return 1

    raw = raw.strip()
    svg = extract_svg(raw)

    try:
        write_text(args.raw_output, raw, force=args.force)
    except FileExistsError as error:
        log(str(error), quiet=args.quiet)
        return 1

    if svg is None:
        log(
            "the model output does not contain a complete <svg>...</svg> element; "
            f"raw output saved to {args.raw_output}",
            quiet=args.quiet,
        )
        return 3

    try:
        ElementTree.fromstring(svg)
    except ElementTree.ParseError as error:
        if not args.allow_invalid:
            log(
                f"generated SVG is not well-formed XML: {error}; "
                f"raw output saved to {args.raw_output} (use --allow-invalid to keep it)",
                quiet=args.quiet,
            )
            return 3
        log(f"warning: generated SVG is not well-formed: {error}", quiet=args.quiet)

    try:
        write_text(args.output, svg, force=args.force)
    except FileExistsError as error:
        log(str(error), quiet=args.quiet)
        return 1

    if args.output != "-":
        log(f"wrote {args.output}", quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
