//! Convert a raster image to an editable SVG with Baidu Unlimited-SVG.
//!
//! This is the Rust/GGUF build.  It runs the quantized model published at
//! <https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF> through llama.cpp's
//! multimodal (`mtmd`) interface.  The weights and the patched llama.cpp are
//! fetched at build time, so no network access happens when the binary runs.

use std::collections::HashSet;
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
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use llama_cpp_2::token::LlamaToken;

const MODEL_IMAGE_SIZE: u32 = 2048;
const DEFAULT_MARKER_PROMPT: &str = " SVG:";
const CHAT_TEMPLATE: &str = "deepseek-ocr";
const SVG_GRAMMAR: &str = include_str!("svg.gbnf");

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

    /// Raw model output path, or '-' for stdout (default: not written)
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

    /// Do not constrain generation with the built-in SVG grammar
    #[arg(long)]
    no_grammar: bool,

    /// Block repeated n-grams of this many tokens (0 disables the block list)
    #[arg(long, default_value_t = 0)]
    no_repeat_ngram_size: usize,

    /// Penalize tokens that appeared in the last N tokens (1.0 disables)
    #[arg(long, default_value_t = 1.1)]
    repetition_penalty: f32,

    /// Number of recent tokens considered by --repetition-penalty
    #[arg(long, default_value_t = 256)]
    repeat_last_n: usize,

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

/// Find the end of the root `<svg>...</svg>` element, accounting for nested
/// `<svg>` elements that the model sometimes emits inside groups.
fn root_svg_end(raw: &[u8]) -> Option<usize> {
    let start = find_bytes(raw, b"<svg")?;
    let mut depth = 0usize;
    let mut cursor = start;

    while cursor < raw.len() {
        let lt = cursor + find_bytes(&raw[cursor..], b"<")?;
        let rest = &raw[lt..];

        if rest.starts_with(b"</svg") {
            let gt = lt + find_bytes(rest, b">")?;
            if depth <= 1 {
                return Some(gt + 1);
            }
            depth -= 1;
            cursor = gt + 1;
        } else if rest.starts_with(b"<svg") {
            // Reject identifiers such as `<svgfoo` and count real tags.
            let is_tag = matches!(
                rest.get(4).copied(),
                Some(b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')
            );
            if !is_tag {
                cursor = lt + 4;
                continue;
            }
            let gt = lt + find_bytes(rest, b">")?;
            let before = &raw[lt..gt];
            let last = before.iter().rev().find(|byte| !byte.is_ascii_whitespace());
            if last == Some(&b'/') {
                if depth == 0 {
                    return Some(gt + 1);
                }
            } else {
                depth += 1;
            }
            cursor = gt + 1;
        } else {
            cursor = lt + 1;
        }
    }

    None
}

/// Extract the first complete root `<svg>...</svg>` element.
fn extract_svg(raw: &str) -> Option<&str> {
    let start = raw.find("<svg")?;
    let end = root_svg_end(&raw.as_bytes()[start..])? + start;
    Some(&raw[start..end])
}

/// Find the first occurrence of `needle` in `haystack`.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

/// Ban tokens that would complete an n-gram already present in the generated
/// text.  This mirrors transformers' `no_repeat_ngram_size` and keeps the model
/// from falling into short output loops such as `H5V173H5V173...`.
fn ban_repeated_ngrams(
    data: &mut LlamaTokenDataArray,
    generated: &[LlamaToken],
    ngram_size: usize,
) {
    if ngram_size < 2 || generated.len() < ngram_size {
        return;
    }

    let prefix_len = ngram_size - 1;
    let prefix = &generated[generated.len() - prefix_len..];
    let mut banned = HashSet::new();
    for start in 0..=generated.len() - ngram_size {
        if generated[start..start + prefix_len]
            .iter()
            .eq(prefix.iter())
        {
            banned.insert(generated[start + prefix_len]);
        }
    }
    if banned.is_empty() {
        return;
    }

    for token in &mut data.data {
        if banned.contains(&token.id()) {
            token.set_logit(f32::NEG_INFINITY);
        }
    }
}

/// Down-weight logits of tokens that occur in the recent history.  This is the
/// usual repetition penalty; unlike an n-gram block list it also discourages
/// slow, near-repetitive degeneration where the exact n-gram keeps changing.
fn apply_repetition_penalty(
    data: &mut LlamaTokenDataArray,
    generated: &[LlamaToken],
    last_n: usize,
    penalty: f32,
) {
    if penalty <= 1.0 || last_n == 0 {
        return;
    }

    let start = generated.len().saturating_sub(last_n);
    let mut penalized = HashSet::new();
    for token in &generated[start..] {
        if !penalized.insert(*token) {
            continue;
        }
        let Some(entry) = data.data.get_mut(token.0 as usize) else {
            continue;
        };
        let logit = entry.logit();
        entry.set_logit(if logit > 0.0 {
            logit / penalty
        } else {
            logit * penalty
        });
    }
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
    let raw_output = args.raw_output.clone();

    if output.exists() && !args.force {
        bail!("{} already exists (use --force to overwrite)", output.display());
    }
    if let Some(path) = &raw_output {
        if path.exists() && !args.force {
            bail!("{} already exists (use --force to overwrite)", path.display());
        }
    }
    if output == Path::new("-") && raw_output.as_deref() == Some(Path::new("-")) {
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

    let mut samplers = Vec::new();
    if !args.no_grammar {
        samplers.push(
            LlamaSampler::grammar(&model, SVG_GRAMMAR, "root")
                .context("building the SVG grammar")?,
        );
    }
    if args.temperature > 0.0 {
        samplers.push(LlamaSampler::temp(args.temperature));
        samplers.push(LlamaSampler::dist(args.seed.unwrap_or(0)));
    } else {
        samplers.push(LlamaSampler::greedy());
    }
    let mut sampler = LlamaSampler::chain_simple(samplers);

    let mut raw_bytes: Vec<u8> = Vec::new();
    let mut generated: Vec<LlamaToken> = Vec::new();
    let mut batch = LlamaBatch::new(2048, 1);
    let mut piece_buffer = Vec::new();

    for step in 0..args.max_new_tokens {
        let mut data = context.token_data_array();
        apply_repetition_penalty(
            &mut data,
            &generated,
            args.repeat_last_n,
            args.repetition_penalty,
        );
        ban_repeated_ngrams(&mut data, &generated, args.no_repeat_ngram_size);
        data.apply_sampler(&mut sampler);
        let token = data
            .selected_token()
            .expect("the sampler did not select a token");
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

        // A complete root SVG is the intended answer; anything the model emits
        // afterwards is either chat-template noise or a repetition loop.
        if find_bytes(&raw_bytes, b"</svg").is_some() {
            if let Some(end) = root_svg_end(&raw_bytes) {
                raw_bytes.truncate(end);
                break;
            }
        }

        generated.push(token);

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

    if let Some(path) = &raw_output {
        write_output(path, raw, args.force)?;
    }

    let svg = extract_svg(raw).with_context(|| match &raw_output {
        Some(path) => format!(
            "the model output does not contain a complete <svg>...</svg> element; raw output saved to {}",
            path.display()
        ),
        None => "the model output does not contain a complete <svg>...</svg> element; use --raw-output to save the model output".to_string(),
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
