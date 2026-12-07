//! Convert a raster image to an editable SVG with Baidu Unlimited-SVG.
//!
//! This is the Rust/GGUF build.  It runs the quantized model published at
//! <https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF> through llama.cpp's
//! multimodal (`mtmd`) interface.  The weights and the patched llama.cpp are
//! fetched at build time, so no network access happens when the binary runs.

use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use encoding_rs::UTF_8;
use image::{imageops, ImageReader, Rgb, RgbImage};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::mtmd::{self, MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText};
use llama_cpp_2::sampling::LlamaSampler;

const MODEL_IMAGE_SIZE: u32 = 2048;
const DEFAULT_MARKER_PROMPT: &str = " SVG:";
const CHAT_TEMPLATE: &str = "deepseek-ocr";

#[derive(Debug, Parser)]
#[command(
    name = "unlimited-svg-rs",
    version,
    about = "Convert a raster image to an editable SVG with Baidu Unlimited-SVG (GGUF)",
    long_about = None,
)]
struct Args {
    /// Input image (PNG, JPEG, WebP, ...)
    image: PathBuf,

    /// SVG output path (default: <image stem>.svg)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Raw model output path (default: <output stem>.txt), or '-' for stdout
    #[arg(long)]
    raw_output: Option<PathBuf>,

    /// Overwrite existing output files
    #[arg(long)]
    force: bool,

    /// GGUF text model (default: $UNLIMITED_SVG_GGUF_MODEL)
    #[arg(long, env = "UNLIMITED_SVG_GGUF_MODEL")]
    model: PathBuf,

    /// GGUF multimodal projector (default: $UNLIMITED_SVG_GGUF_MMPROJ)
    #[arg(long, env = "UNLIMITED_SVG_GGUF_MMPROJ")]
    mmproj: PathBuf,

    /// Maximum number of generated tokens
    #[arg(long, default_value_t = 30000)]
    max_new_tokens: i32,

    /// Sampling temperature; 0 means greedy decoding
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,

    /// Random seed for sampling
    #[arg(long)]
    seed: Option<u32>,

    /// Number of CPU threads
    #[arg(short = 't', long, default_value_t = 8)]
    threads: i32,

    /// Suppress progress messages
    #[arg(short, long)]
    quiet: bool,
}

/// Resize and pad an image to `size`x`size` on a gray canvas.  Transparent
/// pixels are composited onto white first, matching Baidu's preprocessing.
fn prepare_image(source: &Path, destination: &Path, size: u32) -> Result<()> {
    let decoded = ImageReader::open(source)
        .with_context(|| format!("opening {}", source.display()))?
        .with_guessed_format()?
        .decode()
        .with_context(|| format!("decoding {}", source.display()))?;

    let rgba = decoded.to_rgba8();
    let (width, height) = rgba.dimensions();

    let mut flattened = RgbImage::new(width, height);
    for (x, y, pixel) in rgba.enumerate_pixels() {
        let alpha = u32::from(pixel[3]);
        let inverse = 255 - alpha;
        let blend = |channel: u8| -> u8 {
            ((u32::from(channel) * alpha + 255 * inverse) / 255) as u8
        };
        flattened.put_pixel(
            x,
            y,
            Rgb([
                blend(pixel[0]),
                blend(pixel[1]),
                blend(pixel[2]),
            ]),
        );
    }

    let scale = size as f64 / f64::from(width.max(height));
    let target_width = ((f64::from(width) * scale).round() as u32).max(1);
    let target_height = ((f64::from(height) * scale).round() as u32).max(1);
    let resized = imageops::resize(
        &flattened,
        target_width.min(size),
        target_height.min(size),
        imageops::FilterType::Lanczos3,
    );

    let mut canvas = RgbImage::from_pixel(size, size, Rgb([127, 127, 127]));
    let offset_x = i64::from((size - resized.width()) / 2);
    let offset_y = i64::from((size - resized.height()) / 2);
    imageops::overlay(&mut canvas, &resized, offset_x, offset_y);
    canvas
        .save(destination)
        .with_context(|| format!("writing {}", destination.display()))?;
    Ok(())
}

/// Extract the first well-formed-looking `<svg>...</svg>` element.
fn extract_svg(raw: &str) -> Option<&str> {
    let start = raw.find("<svg")?;
    let end = raw[start..].find("</svg>")? + start + "</svg>".len();
    Some(&raw[start..end])
}

fn write_output(path: &Path, text: &str, force: bool) -> Result<()> {
    if path == Path::new("-") {
        println!("{text}");
        return Ok(());
    }
    if path.exists() && !force {
        bail!("{} already exists (use --force to overwrite)", path.display());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn run(args: &Args) -> Result<()> {
    if !args.image.is_file() {
        bail!("input image not found: {}", args.image.display());
    }
    for path in [&args.model, &args.mmproj] {
        if !path.is_file() {
            bail!(
                "model file not found: {} (set --model/--mmproj or $UNLIMITED_SVG_GGUF_MODEL/$UNLIMITED_SVG_GGUF_MMPROJ)",
                path.display()
            );
        }
    }

    let output = args
        .output
        .clone()
        .unwrap_or_else(|| args.image.with_extension("svg"));
    let raw_output = args
        .raw_output
        .clone()
        .unwrap_or_else(|| output.with_extension("txt"));

    for path in [&output, &raw_output] {
        if path.exists() && !args.force {
            bail!("{} already exists (use --force to overwrite)", path.display());
        }
    }
    if output == Path::new("-") && raw_output == Path::new("-") {
        bail!("--output and --raw-output cannot both be '-'");
    }

    let temp = std::env::temp_dir().join(format!(
        "unlimited-svg-rs-{}-{}.png",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    ));
    let guard = TempFile(temp.clone());

    if !args.quiet {
        eprintln!(
            "unlimited-svg-rs: preparing {} at {}x{}",
            args.image.display(),
            MODEL_IMAGE_SIZE,
            MODEL_IMAGE_SIZE
        );
    }
    prepare_image(&args.image, &temp, MODEL_IMAGE_SIZE)?;

    let backend = LlamaBackend::init()?;

    let model_params = LlamaModelParams::default().with_n_gpu_layers(1_000_000);
    if !args.quiet {
        eprintln!(
            "unlimited-svg-rs: loading {} and {}",
            args.model.display(),
            args.mmproj.display()
        );
    }
    let model = LlamaModel::load_from_file(&backend, &args.model, &model_params)
        .with_context(|| format!("loading {}", args.model.display()))?;

    let context_params = LlamaContextParams::default()
        .with_n_threads(args.threads)
        .with_n_batch(2048)
        .with_n_ctx(NonZeroU32::new(32768));
    let mut context = model
        .new_context(&backend, context_params)
        .context("creating llama context")?;

    let mtmd_params = MtmdContextParams {
        use_gpu: true,
        print_timings: !args.quiet,
        n_threads: args.threads,
        media_marker: CString::new(mtmd::mtmd_default_marker())?,
        image_min_tokens: -1,
        image_max_tokens: -1,
    };
    let mmproj = args.mmproj.to_str().context("projector path is not UTF-8")?;
    let mut mtmd_context = MtmdContext::init_from_file(mmproj, &model, &mtmd_params)
        .with_context(|| format!("loading projector {}", args.mmproj.display()))?;

    let bitmap = MtmdBitmap::from_file(
        &mtmd_context,
        temp.to_str().context("temporary image path is not UTF-8")?,
        false,
    )
    .context("loading prepared image")?;

    let prompt = format!("{}{}", mtmd::mtmd_default_marker(), DEFAULT_MARKER_PROMPT);
    // The GGUF does not embed its chat template; use llama.cpp's built-in
    // `deepseek-ocr` template, as the GGUF card instructs.
    let template = LlamaChatTemplate::new(CHAT_TEMPLATE)
        .context("building the deepseek-ocr chat template")?;
    let message = LlamaChatMessage::new("user".to_string(), prompt)?;
    let formatted = model
        .apply_chat_template(&template, &[message], true)
        .context("applying the chat template")?;

    let debug = std::env::var_os("UNLIMITED_SVG_DEBUG").is_some();
    if debug {
        eprintln!("unlimited-svg-rs: formatted prompt = {formatted:?}");
    }

    let input = MtmdInputText {
        text: formatted,
        add_special: true,
        parse_special: true,
    };
    let chunks = mtmd_context
        .tokenize(input, &[&bitmap])
        .context("tokenizing the image prompt")?;

    if !args.quiet {
        eprintln!("unlimited-svg-rs: generating SVG (this can take a while)");
    }
    let mut n_past = chunks.eval_chunks(&mut mtmd_context, &mut context, 0, 0, 2048, true)?;
    if debug {
        eprintln!("unlimited-svg-rs: prompt tokens = {n_past}");
    }

    let mut sampler = if args.temperature > 0.0 {
        LlamaSampler::chain_simple([
            LlamaSampler::temp(args.temperature),
            LlamaSampler::dist(args.seed.unwrap_or(0)),
        ])
    } else {
        LlamaSampler::greedy()
    };

    let mut raw_bytes: Vec<u8> = Vec::new();
    let mut batch = LlamaBatch::new(2048, 1);
    let mut piece_buffer = Vec::new();

    for step in 0..args.max_new_tokens {
        let token = sampler.sample(&context, -1);
        sampler.accept(token);

        if debug && step < 24 {
            let mut dbg = Vec::new();
            model
                .vocab()
                .token_to_piece_into(token, &mut dbg, true, None);
            eprintln!(
                "unlimited-svg-rs: token {step} id={} eog={} piece={:?}",
                token.0,
                model.vocab().is_eog(token),
                String::from_utf8_lossy(&dbg)
            );
        }

        if model.vocab().is_eog(token) {
            break;
        }

        piece_buffer.clear();
        model
            .vocab()
            .token_to_piece_into(token, &mut piece_buffer, false, None);
        raw_bytes.extend_from_slice(&piece_buffer);

        batch.clear();
        batch.add(token, n_past, &[0], true)?;
        n_past += 1;
        context.decode(&mut batch).context("decoding token")?;
    }

    // Token pieces may split a UTF-8 code point, so concatenate the bytes
    // first and decode once at the end.
    let raw: String = UTF_8.decode(&raw_bytes).0.into_owned();
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("the model returned no output");
    }

    write_output(&raw_output, raw, args.force)?;

    let svg = extract_svg(raw).with_context(|| {
        format!(
            "the model output does not contain a complete <svg>...</svg> element; raw output saved to {}",
            raw_output.display()
        )
    })?;

    write_output(&output, svg, args.force)?;
    if !args.quiet {
        eprintln!("unlimited-svg-rs: wrote {}", output.display());
    }

    drop(guard);
    Ok(())
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = std::io::stdout().flush();
    }
}

fn main() {
    let args = Args::parse();
    if let Err(error) = run(&args) {
        eprintln!("unlimited-svg-rs: {error:#}");
        std::process::exit(1);
    }
}
