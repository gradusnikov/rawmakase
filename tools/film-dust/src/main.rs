//! `film-dust`: the native side of RAWmakase's experimental monochrome film dust
//! detection (docs/film-dust.md). Everything a scan passes through at inference
//! time is here, in Rust, with no Python: reading the scanner's samples, scanner
//! intensity, the tiled ONNX model and healing. The offline Python tools
//! (`tools/film-dust/`) call the development commands (`canonical`,
//! `ir-analysis`, `grain`, `run-tensor`) so they never decode a scan or tile a
//! frame themselves.
mod npy;
mod region;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use rawmakase_cancel::Cancel;
use rawmakase_decode::raster::scanner;
use rawmakase_dust::{DustModel, Pack, intensity, tiler};
use rawmakase_engine::develop::effects::{GrainSettings, add_grain_encoded};
use rawmakase_engine::develop::retouch::infrared::offline;
use rawmakase_inference::runtime::{self, LoadOptions};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The version of this tool's preprocessing and tiling, recorded in provenance:
/// changed whenever either changes what a model is given.
const TOOL_CONTRACT: &str = "film-dust-native 1";
/// The long edge of the overlay image, in pixels.
const OVERLAY_EDGE: u32 = 2048;

#[derive(Parser)]
#[command(
    name = "film-dust",
    version,
    about = "Experimental monochrome film dust detection (native)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prints what a scan holds as JSON: size, channels, polarity, infrared.
    Inspect { inputs: Vec<PathBuf> },
    /// Writes the canonical model input (scanner intensity, float32 H×W), the
    /// visible samples and the infrared plane as .npy files, with meta.json.
    Canonical {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Also write the visible samples (uint16 H×W×C).
        #[arg(long)]
        visible: bool,
        #[command(flatten)]
        camera: CameraArgs,
    },
    /// Writes the infrared analysis before repair morphology: the attenuation
    /// score, the film region, raw support at the strict and candidate
    /// thresholds, and Infrared Dust Removal's repair mask.
    IrAnalysis {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Score below which a sample is a confident defect.
        #[arg(long, default_value_t = 0.6)]
        strict: f32,
        /// Score below which a sample is a candidate (never a clean negative).
        #[arg(long, default_value_t = 0.85)]
        candidate: f32,
        /// The threshold the repair mask is made at.
        #[arg(long, default_value_t = 0.7)]
        repair: f32,
    },
    /// Detects dust in a scan from its visible samples alone: a full-resolution
    /// uint16 confidence TIFF, an overlay and provenance.
    Predict {
        input: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// The confidence the overlay marks from.
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
        /// Also write the confidence as float32 .npy.
        #[arg(long)]
        float: bool,
        #[command(flatten)]
        camera: CameraArgs,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    /// Heals a scan's defects from an explicit mask within an explicit film
    /// region, and writes the result in the scanner's linear values.
    Heal {
        input: PathBuf,
        /// A confidence TIFF from `predict` (uint16), or a .npy mask (uint8 or
        /// float32), the scan's size.
        #[arg(long)]
        mask: PathBuf,
        /// JSON film region: {"rect": [x0, y0, x1, y1]} or {"polygon": [[x, y], ...]}.
        #[arg(long)]
        film_region: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// The confidence (0 to 1) a pixel is a defect from.
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
        /// Steps of cross-shaped dilation around the thresholded mask.
        #[arg(long, default_value_t = 2)]
        dilation: u32,
        /// The most of the film the mask may cover before nothing is healed.
        #[arg(long, default_value_t = offline::MAX_COVERAGE)]
        max_coverage: f32,
        #[command(flatten)]
        camera: CameraArgs,
    },
    /// Heals a float32 tensor (H×W or H×W×3 scanner-linear transmission) through the
    /// same path as `heal`: for repair benchmarks on synthetic pairs.
    HealTensor {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        mask: PathBuf,
        #[arg(long)]
        film_region: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
        #[arg(long, default_value_t = 2)]
        dilation: u32,
        #[arg(long, default_value_t = offline::MAX_COVERAGE)]
        max_coverage: f32,
    },
    /// Runs a pack's network on one float32 tensor (H×W or H×W×3) for parity checks.
    RunTensor {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Run the whole-frame tiler instead of one tensor.
        #[arg(long)]
        tiled: bool,
        #[command(flatten)]
        runtime: RuntimeArgs,
    },
    /// Develops a camera RAW into a clean linear source for synthetic film: camera
    /// RGB at half size (each pixel a 2 × 2 block of the mosaic, which averages
    /// sensor noise and leaves no demosaic artifacts), white balance divided out,
    /// as float32 H×W×3, with the clipped pixels as uint8 H×W.
    DevelopSource {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Adds the renderer's grain to a float32 H×W or H×W×3 image in the sRGB-curve encoding.
    Grain {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        amount: f32,
        #[arg(long)]
        size: f32,
        #[arg(long)]
        roughness: f32,
        #[arg(long)]
        seed: u32,
        /// The full-resolution long edge grain sizes are relative to; the image's
        /// own long edge when not given.
        #[arg(long)]
        edge: Option<f32>,
    },
}

/// Experimental: a negative digitized with a camera instead of a film scanner. Its
/// RAW is developed at full size (camera RGB, white balance divided out) and scaled
/// by one gain for the whole frame so that its 99.5th percentile of intensity lands
/// at `--camera-level`, where a scanner's clear film sits; then it is read as 16-bit
/// scanner samples. This is outside the model's contract (version 1 is a film
/// scanner's own samples) and is recorded as such in provenance.
#[derive(clap::Args, Clone, Copy)]
struct CameraArgs {
    /// Read the input as a camera RAW of a negative.
    #[arg(long)]
    camera: bool,
    #[arg(long, default_value_t = 0.85)]
    camera_level: f32,
}

#[derive(clap::Args)]
struct RuntimeArgs {
    /// The ONNX Runtime library; else RAWMAKASE_ORT_LIB, else beside this program.
    #[arg(long)]
    runtime: Option<PathBuf>,
    /// Intra-op threads.
    #[arg(long)]
    threads: Option<usize>,
}

impl RuntimeArgs {
    fn options(&self) -> LoadOptions {
        let mut candidates: Vec<PathBuf> = self.runtime.iter().cloned().collect();
        let dirs = std::env::current_exe()
            .map(|exe| runtime::dirs_beside(&exe))
            .unwrap_or_default();
        candidates.extend(runtime::runtime_candidates(
            std::env::var_os(runtime::RUNTIME_ENV),
            &dirs,
        ));
        LoadOptions {
            runtime: candidates,
            threads: self.threads,
            provider: None,
        }
    }
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("film-dust: {error:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Inspect { inputs } => {
            for input in inputs {
                println!("{}", inspect(&input));
            }
            Ok(())
        }
        Command::Canonical {
            input,
            out,
            visible,
            camera,
        } => canonical(&input, &out, visible, camera),
        Command::IrAnalysis {
            input,
            out,
            strict,
            candidate,
            repair,
        } => ir_analysis(&input, &out, strict, candidate, repair),
        Command::Predict {
            input,
            model,
            out,
            threshold,
            float,
            camera,
            runtime,
        } => predict(&input, &model, &out, threshold, float, camera, &runtime),
        Command::Heal {
            input,
            mask,
            film_region,
            out,
            threshold,
            dilation,
            max_coverage,
            camera,
        } => heal(
            &input,
            &mask,
            &film_region,
            &out,
            Repair {
                threshold,
                dilation,
                max_coverage,
            },
            camera,
        ),
        Command::HealTensor {
            input,
            mask,
            film_region,
            out,
            threshold,
            dilation,
            max_coverage,
        } => heal_tensor(
            &input,
            &mask,
            &film_region,
            &out,
            Repair {
                threshold,
                dilation,
                max_coverage,
            },
        ),
        Command::RunTensor {
            model,
            input,
            out,
            tiled,
            runtime,
        } => run_tensor(&model, &input, &out, tiled, &runtime),
        Command::DevelopSource { input, out } => develop_source(&input, &out),
        Command::Grain {
            input,
            out,
            amount,
            size,
            roughness,
            seed,
            edge,
        } => grain(&input, &out, amount, size, roughness, seed, edge),
    }
}

/// The scan at `path`, refused unless it is a negative as the contract wants it.
fn read_negative(path: &Path) -> Result<scanner::ScannerSamples> {
    let scan = scanner::read(path, Cancel::NEVER)?;
    if scan.negative != Some(true) {
        bail!(
            "{} is not declared a negative (SilverFast Negative=\"Yes\"): the model's contract is a negative's transmission",
            path.display()
        );
    }
    Ok(scan)
}

/// The input as scanner samples: a scan read as the contract says ([`read_negative`]),
/// or with `camera` a camera RAW of a negative ([`CameraArgs`]), and the gain applied.
fn read_input(path: &Path, camera: CameraArgs) -> Result<(scanner::ScannerSamples, Option<f32>)> {
    if !camera.camera {
        return Ok((read_negative(path)?, None));
    }
    let level = camera.camera_level;
    if !(level > 0. && level <= 1.) {
        bail!("--camera-level must be in (0, 1], not {level}");
    }
    let lenses = rawmakase_decode::photo::LensProfiles::in_dirs(Vec::new());
    let raw = rawmakase_decode::photo::open(path, &lenses)?;
    let frame = raw.develop_frame(
        rawmakase_model::camera_data::Demosaic::Rawmakase,
        Cancel::NEVER,
    )?;
    let mut means: Vec<f32> = frame
        .pixels
        .iter()
        .step_by(7)
        .map(|p| (p[0] + p[1] + p[2]) / 3.)
        .collect();
    means.sort_by(f32::total_cmp);
    let high = means
        .get(means.len() * 995 / 1000)
        .copied()
        .filter(|v| *v > 0.)
        .context("the RAW is black")?;
    let gain = level / high;
    let samples = frame
        .pixels
        .iter()
        .flat_map(|p| p.map(|v| ((v * gain).clamp(0., 1.) * 65535.).round() as u16))
        .collect();
    let scan = scanner::ScannerSamples {
        width: frame.width,
        height: frame.height,
        channels: 3,
        samples,
        infrared: None,
        infrared_unsupported: None,
        negative: Some(true),
        software: "camera RAW of a negative (experimental, outside contract v1)".into(),
    };
    Ok((scan, Some(gain)))
}

fn inspect(path: &Path) -> serde_json::Value {
    match scanner::read(path, Cancel::NEVER) {
        Ok(scan) => json!({
            "path": path,
            "ok": true,
            "width": scan.width,
            "height": scan.height,
            "channels": scan.channels,
            "negative": scan.negative,
            "software": scan.software,
            "infrared": scan.infrared.is_some(),
            "infrared_unsupported": scan.infrared_unsupported,
        }),
        Err(error) => json!({ "path": path, "ok": false, "error": format!("{error:#}") }),
    }
}

fn meta(scan: &scanner::ScannerSamples, input: &Path) -> serde_json::Value {
    json!({
        "input": input,
        "width": scan.width,
        "height": scan.height,
        "channels": scan.channels,
        "negative": scan.negative,
        "software": scan.software,
        "infrared": scan.infrared.is_some(),
        "infrared_unsupported": scan.infrared_unsupported,
        "tool_contract": TOOL_CONTRACT,
        "preprocessing": {
            "name": rawmakase_dust::contract::PREPROCESSING,
            "version": rawmakase_dust::contract::PREPROCESSING_VERSION,
        },
    })
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    npy::write_atomic(
        path,
        (serde_json::to_string_pretty(value)? + "\n").as_bytes(),
    )
}

fn canonical(input: &Path, out: &Path, visible: bool, camera: CameraArgs) -> Result<()> {
    let (scan, gain) = read_input(input, camera)?;
    std::fs::create_dir_all(out)?;
    let (w, h) = (scan.width as usize, scan.height as usize);
    let values = intensity::from_samples(&scan.samples, scan.channels)
        .context("the scan's samples are not whole pixels")?;
    npy::write(&out.join("intensity.npy"), &[h, w], &values)?;
    if visible {
        npy::write(
            &out.join("visible.npy"),
            &[h, w, scan.channels],
            &scan.samples,
        )?;
    }
    if let Some(plane) = &scan.infrared {
        npy::write(&out.join("infrared.npy"), &[h, w], plane.samples())?;
    }
    let mut info = meta(&scan, input);
    info["camera_gain"] = json!(gain);
    info["within_contract"] = json!(gain.is_none());
    write_json(&out.join("meta.json"), &info)
}

fn ir_analysis(input: &Path, out: &Path, strict: f32, candidate: f32, repair: f32) -> Result<()> {
    let ordered = strict.is_finite() && candidate.is_finite() && strict <= candidate;
    if !ordered {
        bail!("the strict threshold {strict} must not be above the candidate {candidate}");
    }
    let scan = read_negative(input)?;
    let Some(plane) = &scan.infrared else {
        bail!(
            "{} has no usable infrared plane{}",
            input.display(),
            scan.infrared_unsupported
                .as_deref()
                .map(|w| format!(": {w}"))
                .unwrap_or_default()
        );
    };
    std::fs::create_dir_all(out)?;
    let started = Instant::now();
    let analysis = offline::analyse(plane, Cancel::NEVER)?;
    let (w, h) = (analysis.width, analysis.height);
    let bytes = |m: &[bool]| m.iter().map(|b| u8::from(*b)).collect::<Vec<u8>>();
    npy::write(&out.join("score.npy"), &[h, w], &analysis.score)?;
    let refusal = match &analysis.film {
        Ok(film) => {
            npy::write(&out.join("film.npy"), &[h, w], &bytes(film))?;
            None
        }
        Err(refusal) => Some(format!("{refusal:?}")),
    };
    let strict_support = offline::support(&analysis, strict);
    let candidate_support = offline::support(&analysis, candidate);
    let repair_mask = offline::repair_mask(&analysis, repair);
    npy::write(
        &out.join("support_strict.npy"),
        &[h, w],
        &bytes(&strict_support),
    )?;
    npy::write(
        &out.join("support_candidate.npy"),
        &[h, w],
        &bytes(&candidate_support),
    )?;
    npy::write(&out.join("repair_mask.npy"), &[h, w], &bytes(&repair_mask))?;
    let count = |m: &[bool]| m.iter().filter(|b| **b).count();
    let mut info = meta(&scan, input);
    info["ir_analysis"] = json!({
        "refusal": refusal,
        "thresholds": { "strict": strict, "candidate": candidate, "repair": repair },
        "film_pixels": analysis.film.as_ref().map(|f| count(f)).unwrap_or(0),
        "strict_pixels": count(&strict_support),
        "candidate_pixels": count(&candidate_support),
        "repair_pixels": count(&repair_mask),
        "seconds": started.elapsed().as_secs_f32(),
        "method": rawmakase_engine::develop::retouch::infrared::rendered(),
    });
    write_json(&out.join("meta.json"), &info)
}

fn load_model(pack_dir: &Path, args: &RuntimeArgs) -> Result<DustModel> {
    let pack = Pack::open(pack_dir)?;
    let options = args.options();
    Ok(DustModel::load(pack, &options)?)
}

fn predict(
    input: &Path,
    pack_dir: &Path,
    out: &Path,
    threshold: f32,
    float: bool,
    camera: CameraArgs,
    args: &RuntimeArgs,
) -> Result<()> {
    let started = Instant::now();
    let mut model = load_model(pack_dir, args)?;
    let (scan, gain) = read_input(input, camera)?;
    std::fs::create_dir_all(out)?;
    let (w, h) = (scan.width as usize, scan.height as usize);
    let input_channels = model.pack().contract.input.channels;
    let values = match input_channels {
        1 => intensity::from_samples(&scan.samples, scan.channels),
        3 => intensity::rgb_from_samples(&scan.samples, scan.channels),
        other => bail!("unsupported model input channel count {other}"),
    }
    .context("the scan's samples are not whole pixels")?;
    let tiling = model.pack().contract.tiling;
    let mut confidence = vec![0u16; w * h];
    let mut floats = if float { vec![0f32; w * h] } else { Vec::new() };
    let inference = Instant::now();
    let mut last = 0;
    tiler::run(
        &mut model,
        tiler::Frame {
            values: &values,
            width: w,
            height: h,
            channels: input_channels,
        },
        tiling,
        Cancel::NEVER,
        &mut |done, total| {
            let percent = done * 100 / total.max(1);
            if percent / 10 != last {
                last = percent / 10;
                eprintln!("film-dust: {done}/{total} tiles");
            }
        },
        |y, row| {
            for (x, v) in row.iter().enumerate() {
                confidence[y * w + x] = (v * 65535.).round() as u16;
            }
            if float {
                floats[y * w..(y + 1) * w].copy_from_slice(row);
            }
        },
    )?;
    let inference_seconds = inference.elapsed().as_secs_f32();
    let buffer =
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(scan.width, scan.height, confidence)
            .context("the confidence map's size")?;
    save_atomic(&buffer, &out.join("confidence.tif"))?;
    if float {
        npy::write(&out.join("confidence.npy"), &[h, w], &floats)?;
    }
    let overlay_grey;
    let overlay_values: &[f32] = if input_channels == 1 {
        &values
    } else {
        overlay_grey = intensity::from_samples(&scan.samples, scan.channels)
            .context("the scan's samples are not whole pixels")?;
        &overlay_grey
    };
    save_atomic(
        &overlay(overlay_values, buffer.as_raw(), w, h, threshold)?,
        &out.join("overlay.png"),
    )?;
    let pack = model.pack();
    let mut info = meta(&scan, input);
    info["preprocessing"] = json!({
        "name": pack.contract.preprocessing.name,
        "version": pack.contract.preprocessing.version,
        "input_channels": input_channels,
    });
    info["prediction"] = json!({
        "model": {
            "id": pack.contract.id,
            "version": pack.contract.version,
            "manifest_sha256": pack.digest,
            "model_sha256": pack.contract.model.sha256,
            "training": pack.contract.training,
        },
        "tiling": { "tile": tiling.tile, "overlap": tiling.overlap },
        "provider": model.provider().name(),
        "runtime": runtime::loaded_runtime(),
        "overlay_threshold": threshold,
        "confidence_encoding": "uint16, confidence × 65535, rounded",
        "infrared_used": false,
        "inference_seconds": inference_seconds,
        "total_seconds": started.elapsed().as_secs_f32(),
        "tool_version": env!("CARGO_PKG_VERSION"),
        "camera_gain": gain,
        "within_contract": gain.is_none(),
    });
    write_json(&out.join("provenance.json"), &info)
}

/// A positive rendering of the negative's intensity with predicted defects in red,
/// reduced to [`OVERLAY_EDGE`]: each output pixel takes the darkest-scaled average
/// of its block and is marked when any pixel of the block is.
fn overlay(
    values: &[f32],
    confidence: &[u16],
    w: usize,
    h: usize,
    threshold: f32,
) -> Result<image::RgbImage> {
    let factor = (w.max(h) as f32 / OVERLAY_EDGE as f32).ceil().max(1.) as usize;
    let (ow, oh) = (w.div_ceil(factor), h.div_ceil(factor));
    let mut sorted: Vec<f32> = values.iter().step_by(97).copied().collect();
    sorted.sort_by(f32::total_cmp);
    let high = sorted
        .get(sorted.len() * 99 / 100)
        .copied()
        .unwrap_or(1.)
        .max(1e-6);
    let cut = (threshold.clamp(0., 1.) * 65535.).round() as u16;
    let mut img = image::RgbImage::new(ow as u32, oh as u32);
    for oy in 0..oh {
        for ox in 0..ow {
            let (mut sum, mut n, mut marked) = (0f32, 0f32, false);
            for y in oy * factor..((oy + 1) * factor).min(h) {
                for x in ox * factor..((ox + 1) * factor).min(w) {
                    sum += values[y * w + x];
                    n += 1.;
                    marked |= confidence[y * w + x] >= cut;
                }
            }
            let t = (sum / n.max(1.) / high).clamp(0., 1.);
            let grey = ((1. - t.powf(1. / 2.2)) * 255.).round() as u8;
            let pixel = match marked {
                true => [255, 0, 0],
                false => [grey; 3],
            };
            img.put_pixel(ox as u32, oy as u32, image::Rgb(pixel));
        }
    }
    Ok(img)
}

/// The mask at `path`, `w` × `h`, as confidence in 0 to 1.
/// Saves `image` to `path` whole or not at all ([`npy::write_atomic`]'s partial file and
/// rename), in the format `path`'s extension names.
fn save_atomic<I: SaveTo>(image: &I, path: &Path) -> Result<()> {
    let partial = npy::partial_path(path);
    image.save_to(&partial)?;
    // Synced through a writable handle: Windows flushes only a file opened for writing.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&partial)?
        .sync_all()?;
    std::fs::rename(&partial, path).with_context(|| format!("{}", path.display()))
}

/// What [`save_atomic`] can save.
trait SaveTo {
    fn save_to(&self, path: &Path) -> Result<()>;
}

impl<P, C> SaveTo for image::ImageBuffer<P, C>
where
    P: image::PixelWithColorType,
    [P::Subpixel]: image::EncodableLayout,
    C: std::ops::Deref<Target = [P::Subpixel]>,
{
    fn save_to(&self, path: &Path) -> Result<()> {
        Ok(self.save(path)?)
    }
}

fn read_mask(path: &Path, w: usize, h: usize) -> Result<Vec<f32>> {
    let values: Vec<f32> = match path.extension().and_then(|e| e.to_str()) {
        Some("npy") => match npy::read::<u8>(path) {
            Ok((shape, data)) => {
                check_shape(&shape, w, h)?;
                data.iter().map(|v| f32::from(u8::from(*v != 0))).collect()
            }
            Err(_) => {
                let (shape, data) = npy::read::<f32>(path)?;
                check_shape(&shape, w, h)?;
                data
            }
        },
        _ => {
            let img = image::open(path).with_context(|| format!("{}", path.display()))?;
            let grey = img.into_luma16();
            check_shape(&[grey.height() as usize, grey.width() as usize], w, h)?;
            grey.into_raw().iter().map(|v| *v as f32 / 65535.).collect()
        }
    };
    Ok(values)
}

fn check_shape(shape: &[usize], w: usize, h: usize) -> Result<()> {
    if shape != [h, w] {
        bail!("the mask is {shape:?}, the scan [{h}, {w}]");
    }
    Ok(())
}

/// The one repair path every input takes: `confidence` cut at the threshold, dilated,
/// clipped to `film` and healed in `pixels` (or refused); the mask actually used (clipped)
/// comes back with the result.
fn repair_pixels(
    pixels: &mut [[f32; 3]],
    w: usize,
    h: usize,
    confidence: &[f32],
    film: &[bool],
    repair: Repair,
) -> Result<(offline::Healed, Vec<bool>)> {
    let thresholded: Vec<bool> = confidence.iter().map(|c| *c >= repair.threshold).collect();
    let mask = offline::dilate(&thresholded, w, h, repair.dilation);
    let healed = offline::heal(
        pixels,
        w,
        h,
        &mask,
        film,
        repair.max_coverage,
        Cancel::NEVER,
    )?;
    let clipped = mask.iter().zip(film).map(|(m, f)| *m && *f).collect();
    Ok((healed, clipped))
}

/// [`offline::Healed`] as JSON fields, for tools that aggregate repairs.
fn outcome(healed: &offline::Healed) -> serde_json::Value {
    match *healed {
        offline::Healed::Done {
            regions,
            from_donor,
            diffused,
            pixels,
            unhealed,
            at_film_edge,
            at_film_edge_pixels,
        } => json!({
            "refused": false, "regions": regions, "from_donor": from_donor, "diffused": diffused,
            "pixels": pixels, "unhealed_pixels": unhealed, "at_film_edge": at_film_edge,
            "at_film_edge_pixels": at_film_edge_pixels,
        }),
        offline::Healed::Refused { coverage } => json!({ "refused": true, "coverage": coverage }),
    }
}

/// Heals a float tensor through the same path as [`heal`]: for benchmarks on synthetic
/// pairs, whose values are already scanner-linear transmission (a negative, 0 to 1), as
/// H×W grey (repeated to three channels for healing) or H×W×3 RGB.
fn heal_tensor(
    input: &Path,
    mask_path: &Path,
    region_path: &Path,
    out: &Path,
    repair: Repair,
) -> Result<()> {
    let (shape, data) = npy::read::<f32>(input)?;
    let (h, w, channels) = match shape[..] {
        [h, w] => (h, w, 1),
        [h, w, c @ (1 | 3)] => (h, w, c),
        _ => bail!("the tensor must be H×W or H×W×1 or H×W×3, not {shape:?}"),
    };
    if let Some(bad) = data.iter().find(|v| !v.is_finite() || **v < 0. || **v > 1.) {
        bail!(
            "the tensor holds {bad}: values must be finite, from 0 to 1 (scanner-linear transmission)"
        );
    }
    let confidence = read_mask(mask_path, w, h)?;
    let region = region::FilmRegion::read(region_path)?;
    let film = region.raster(w, h)?;
    let mut pixels: Vec<[f32; 3]> = match channels {
        3 => data.as_chunks::<3>().0.to_vec(),
        _ => data.iter().map(|v| [*v; 3]).collect(),
    };
    let (healed, mask) = repair_pixels(&mut pixels, w, h, &confidence, &film, repair)?;
    std::fs::create_dir_all(out)?;
    let flat: Vec<f32> = match channels {
        3 => pixels.iter().flatten().copied().collect(),
        _ => pixels.iter().map(|p| p[0]).collect(),
    };
    npy::write(&out.join("healed.npy"), &shape, &flat)?;
    let bytes: Vec<u8> = mask.iter().map(|m| u8::from(*m)).collect();
    npy::write(&out.join("repair_mask.npy"), &[h, w], &bytes)?;
    write_json(
        &out.join("heal.json"),
        &json!({
            "input": input, "mask": mask_path, "film_region": region,
            "threshold": repair.threshold, "dilation": repair.dilation, "max_coverage": repair.max_coverage,
            "outcome": outcome(&healed),
            "space": "the input's own values (scanner-linear transmission), same shape",
            "method": rawmakase_engine::develop::retouch::infrared::rendered(),
        }),
    )
}

/// How a mask becomes a repair: the confidence it is cut at, the dilation around it
/// and the most of the film it may cover.
#[derive(Clone, Copy)]
struct Repair {
    threshold: f32,
    dilation: u32,
    max_coverage: f32,
}

fn heal(
    input: &Path,
    mask_path: &Path,
    region_path: &Path,
    out: &Path,
    repair: Repair,
    camera: CameraArgs,
) -> Result<()> {
    let Repair {
        threshold,
        dilation,
        max_coverage,
    } = repair;
    let (scan, gain) = read_input(input, camera)?;
    let (w, h) = (scan.width as usize, scan.height as usize);
    let confidence = read_mask(mask_path, w, h)?;
    let region = region::FilmRegion::read(region_path)?;
    let film = region.raster(w, h)?;
    let mut pixels: Vec<[f32; 3]> = match scan.channels {
        3 => scan
            .samples
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(|v| v as f32 / 65535.))
            .collect(),
        _ => scan
            .samples
            .iter()
            .map(|v| [*v as f32 / 65535.; 3])
            .collect(),
    };
    let started = Instant::now();
    let (healed, mask) = repair_pixels(&mut pixels, w, h, &confidence, &film, repair)?;
    std::fs::create_dir_all(out)?;
    let channels = scan.channels;
    let flat: Vec<f32> = match channels {
        3 => pixels.iter().flatten().copied().collect(),
        _ => pixels.iter().map(|p| p[0]).collect(),
    };
    npy::write(&out.join("healed.npy"), &[h, w, channels], &flat)?;
    let samples: Vec<u16> = flat
        .iter()
        .map(|v| (v.clamp(0., 1.) * 65535.).round() as u16)
        .collect();
    match channels {
        3 => save_atomic(
            &image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(scan.width, scan.height, samples)
                .context("size")?,
            &out.join("healed.tif"),
        )?,
        _ => save_atomic(
            &image::ImageBuffer::<image::Luma<u16>, _>::from_raw(scan.width, scan.height, samples)
                .context("size")?,
            &out.join("healed.tif"),
        )?,
    }
    let bytes: Vec<u8> = mask.iter().map(|m| u8::from(*m)).collect();
    npy::write(&out.join("repair_mask.npy"), &[h, w], &bytes)?;
    let mut info = meta(&scan, input);
    info["heal"] = json!({
        "mask": mask_path,
        "film_region": region,
        "threshold": threshold,
        "dilation": dilation,
        "max_coverage": max_coverage,
        "result": format!("{healed:?}"),
        "outcome": outcome(&healed),
        "refused": matches!(healed, offline::Healed::Refused { .. }),
        "space": match gain {
            None => "scanner linear samples / 65535, same orientation and grid as the input",
            Some(_) => "camera RGB, white balance divided out, times camera_gain, clipped to 1; same grid as the developed RAW",
        },
        "camera_gain": gain,
        "within_contract": gain.is_none(),
        "method": rawmakase_engine::develop::retouch::infrared::rendered(),
        "seconds": started.elapsed().as_secs_f32(),
    });
    write_json(&out.join("heal.json"), &info)?;
    if let offline::Healed::Done {
        at_film_edge: regions @ 1..,
        at_film_edge_pixels,
        ..
    } = healed
    {
        eprintln!(
            "film-dust: {regions} region(s), {at_film_edge_pixels} pixels, touch the film region's edge and were left as scanned"
        );
    }
    if let offline::Healed::Refused { coverage } = healed {
        eprintln!(
            "film-dust: nothing healed: the mask covers {:.2}% of the film, more than {:.2}%",
            coverage * 100.,
            max_coverage * 100.
        );
    }
    Ok(())
}

fn run_tensor(
    pack_dir: &Path,
    input: &Path,
    out: &Path,
    tiled: bool,
    args: &RuntimeArgs,
) -> Result<()> {
    let mut model = load_model(pack_dir, args)?;
    let (shape, data) = npy::read::<f32>(input)?;
    let (h, w, channels) = match shape[..] {
        [h, w] => (h, w, 1),
        [h, w, 3] => (h, w, 3),
        _ => bail!("the tensor must be H×W or H×W×3, not {shape:?}"),
    };
    let expected = model.pack().contract.input.channels;
    if channels != expected {
        bail!("the tensor has {channels} channel(s), but the model expects {expected}");
    }
    let planar: Vec<f32> = if channels == 3 {
        let plane = w * h;
        let mut buf = vec![0f32; 3 * plane];
        let (r, gb) = buf.split_at_mut(plane);
        let (g, b) = gb.split_at_mut(plane);
        for (i, p) in data.as_chunks::<3>().0.iter().enumerate() {
            r[i] = p[0];
            g[i] = p[1];
            b[i] = p[2];
        }
        buf
    } else {
        data
    };
    let output = match tiled {
        true => {
            let tiling = model.pack().contract.tiling;
            tiler::run_frame_channels(
                &mut model,
                &planar,
                channels,
                w,
                h,
                tiling,
                Cancel::NEVER,
                &mut |_, _| {},
            )?
        }
        false => model.run_tensor(&planar, w, h, Cancel::NEVER)?,
    };
    npy::write(out, &[h, w], &output)
}

fn grain(
    input: &Path,
    out: &Path,
    amount: f32,
    size: f32,
    roughness: f32,
    seed: u32,
    edge: Option<f32>,
) -> Result<()> {
    let (shape, mut data) = npy::read::<f32>(input)?;
    match shape[..] {
        [h, w] => {
            let edge = edge.unwrap_or(w.max(h) as f32);
            add_grain_encoded(
                &mut data,
                w as u32,
                h as u32,
                edge,
                GrainSettings {
                    amount,
                    size,
                    roughness,
                    seed,
                },
            );
            npy::write(out, &[h, w], &data)
        }
        [h, w, 3] => {
            let edge = edge.unwrap_or(w.max(h) as f32);
            let plane_len = w * h;
            let mut planes = [
                vec![0f32; plane_len],
                vec![0f32; plane_len],
                vec![0f32; plane_len],
            ];
            for (i, p) in data.as_chunks::<3>().0.iter().enumerate() {
                planes[0][i] = p[0];
                planes[1][i] = p[1];
                planes[2][i] = p[2];
            }
            for (c, plane) in planes.iter_mut().enumerate() {
                add_grain_encoded(
                    plane,
                    w as u32,
                    h as u32,
                    edge,
                    GrainSettings {
                        amount,
                        size,
                        roughness,
                        seed: seed.wrapping_add(c as u32),
                    },
                );
            }
            for (i, p) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                p[0] = planes[0][i];
                p[1] = planes[1][i];
                p[2] = planes[2][i];
            }
            npy::write(out, &[h, w, 3], &data)
        }
        _ => bail!("the image must be H×W or H×W×3, not {shape:?}"),
    }
}

fn develop_source(input: &Path, out: &Path) -> Result<()> {
    let lenses = rawmakase_decode::photo::LensProfiles::in_dirs(Vec::new());
    let raw = rawmakase_decode::photo::open(input, &lenses)?;
    let frame = raw.develop_frame_half(Cancel::NEVER)?;
    std::fs::create_dir_all(out)?;
    let (w, h) = (frame.width as usize, frame.height as usize);
    let flat: Vec<f32> = frame.pixels.iter().flatten().copied().collect();
    npy::write(&out.join("linear.npy"), &[h, w, 3], &flat)?;
    let clipped: Vec<u8> = frame.clipped.iter().map(|c| u8::from(*c)).collect();
    npy::write(&out.join("clipped.npy"), &[h, w], &clipped)?;
    write_json(
        &out.join("meta.json"),
        &json!({
            "input": input,
            "width": w,
            "height": h,
            "saturation": frame.saturation,
            "space": "camera RGB, black-subtracted, white balance divided out, 1 = sensor white level, half size",
            "clipped_pixels": clipped.iter().filter(|c| **c != 0).count(),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_supports_three_channel_rgb_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.npy");
        let dst = dir.path().join("out.npy");
        let (h, w) = (32, 24);
        let input = vec![0.5f32; h * w * 3];
        npy::write(&src, &[h, w, 3], &input).unwrap();
        grain(&src, &dst, 0.5, 0.3, 0.5, 7, Some(512.)).unwrap();
        let (shape, out) = npy::read::<f32>(&dst).unwrap();
        assert_eq!(shape, [h, w, 3]);
        assert!(out.iter().all(|v| (0. ..=1.).contains(v)));
        // Independent seeds per channel produce distinct R, G, B grain planes.
        let r: Vec<f32> = out.as_chunks::<3>().0.iter().map(|p| p[0]).collect();
        let g: Vec<f32> = out.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
        let b: Vec<f32> = out.as_chunks::<3>().0.iter().map(|p| p[2]).collect();
        assert_ne!(r, g);
        assert_ne!(g, b);
    }
}
