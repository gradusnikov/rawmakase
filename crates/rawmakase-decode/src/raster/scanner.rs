//! A film scan's samples as the scanner wrote them, for tools that work in the
//! scanner's own terms (monochrome dust detection's model contract, docs/film-dust.md)
//! rather than in the edit's colour space: the first page's 16-bit samples, turned by
//! the file's orientation and otherwise untouched, and the infrared plane beside them
//! when SilverFast's HDRi convention gives one ([`super::infrared`]).
//!
//! Only what the contract can stand on is read: 16-bit integer RGB or grayscale,
//! with no ICC profile, whose file SilverFast wrote and declared linear
//! ([`super::linear_scan`]). Anything else is refused with the reason, never read
//! as if it were linear.
use super::{infrared, linear_scan};
use anyhow::{Result, bail};
use image::{DynamicImage, ImageDecoder};
use rawmakase_cancel::Cancel;
use rawmakase_model::camera_data::InfraredPlane;
use std::path::Path;

/// A scan's own samples, turned upright by the file's orientation.
#[derive(Debug)]
pub struct ScannerSamples {
    pub width: u32,
    pub height: u32,
    /// 3 for RGB, 1 for grayscale.
    pub channels: usize,
    /// `width` × `height` × `channels` samples, row by row, channels interleaved,
    /// in the scanner's linear 16-bit code values.
    pub samples: Vec<u16>,
    /// The infrared plane on the same grid, when the file has one that reads.
    pub infrared: Option<InfraredPlane>,
    /// Why a plane the file seems to have couldn't be read, when it couldn't.
    pub infrared_unsupported: Option<String>,
    /// SilverFast's own `Negative` fact: `Some(true)` for a negative scanned as
    /// such (the samples are then the film's transmission, not inverted).
    pub negative: Option<bool>,
    /// The file's `Software`.
    pub software: String,
}

/// The scanner samples of the TIFF at `path` ([module docs](self)). Stops with an
/// error once `cancel` is set.
pub fn read(path: &Path, cancel: Cancel<'_>) -> Result<ScannerSamples> {
    let Some(facts) = linear_scan::scan_facts(path) else {
        bail!(
            "{} is not a SilverFast TIFF without an ICC profile: its samples' encoding is unknown",
            path.display()
        );
    };
    if !facts.linear {
        bail!(
            "{} is not declared linear (SilverFast HDR scan at gamma 1): its transfer curve is unknown",
            path.display()
        );
    }
    let decoder = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let (file_width, file_height) = decoder.dimensions();
    anyhow::ensure!(
        (file_width as u64) * (file_height as u64) <= 150_000_000,
        "{} is too large",
        path.display()
    );
    let color = decoder.color_type();
    let channels = match color {
        image::ColorType::Rgb16 => 3,
        image::ColorType::L16 => 1,
        other => bail!(
            "{} holds {other:?} samples; only 16-bit integer RGB or grayscale scans are read",
            path.display()
        ),
    };
    let mut decoder = decoder;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let (infrared, infrared_unsupported) = match infrared::may_have(color, false) {
        true => match infrared::read(path, file_width, file_height) {
            infrared::Infrared::Available(plane) => match infrared::oriented(plane, orientation) {
                Some(plane) => (Some(plane), None),
                None => (None, Some("the infrared page could not be turned".into())),
            },
            infrared::Infrared::Absent => (None, None),
            infrared::Infrared::Unsupported(why) => (None, Some(why)),
        },
        false => (None, None),
    };
    cancel.check("Reading cancelled")?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let (width, height) = (image.width(), image.height());
    let samples = match image {
        DynamicImage::ImageRgb16(buffer) => buffer.into_raw(),
        DynamicImage::ImageLuma16(buffer) => buffer.into_raw(),
        _ => bail!("{} decoded to unexpected samples", path.display()),
    };
    Ok(ScannerSamples {
        width,
        height,
        channels,
        samples,
        infrared,
        infrared_unsupported,
        negative: facts.negative,
        software: facts.software,
    })
}
