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
//!
//! SilverFast's DNGs (its "RAW" scans) hold the same samples in their raw
//! directory, a SubIFD of `LinearRaw` photometry: 16 bits, one or three samples,
//! uncompressed. They are read there, and only when nothing rescales them (no
//! black or white level, linearization table, active area or crop tags), so the
//! samples are the scanner's own code values as a TIFF's are. Such a file has no
//! infrared plane.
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
    if let Some(raw) = dng::locate(path)? {
        return dng::read(path, raw, cancel);
    }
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

/// SilverFast's DNG scans ([module docs](self)).
mod dng {
    use super::{ScannerSamples, linear_scan};
    use anyhow::{Context, Result, bail};
    use rawmakase_cancel::Cancel;
    use rawmakase_tiff::{Entry, Tiff};
    use std::collections::BTreeMap;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;

    const DNG_VERSION: u16 = 50706;
    const SUB_IFDS: u16 = 330;
    const NEW_SUBFILE_TYPE: u16 = 254;
    const WIDTH: u16 = 256;
    const HEIGHT: u16 = 257;
    const BITS: u16 = 258;
    const COMPRESSION: u16 = 259;
    const PHOTOMETRIC: u16 = 262;
    const ORIENTATION: u16 = 274;
    const SAMPLES: u16 = 277;
    const STRIP_OFFSETS: u16 = 273;
    const STRIP_BYTES: u16 = 279;
    const PLANAR: u16 = 284;
    const TILE_WIDTH: u16 = 322;
    const SAMPLE_FORMAT: u16 = 339;
    const LINEAR_RAW: f32 = 34892.;
    /// Tags that would rescale or crop the samples: `LinearizationTable`,
    /// `BlackLevel`, `BlackLevelDeltaH`, `BlackLevelDeltaV`, `WhiteLevel`,
    /// `DefaultCropOrigin`, `DefaultCropSize`, `ActiveArea`.
    const RESCALING: [u16; 8] = [50712, 50714, 50715, 50716, 50717, 50719, 50720, 50829];

    /// A DNG's raw directory, and its byte order.
    pub(super) struct Raw {
        entries: BTreeMap<u16, Entry>,
        little: bool,
        orientation: u16,
    }

    /// The raw directory of the DNG at `path`; `None` for a file that isn't a DNG.
    pub(super) fn locate(path: &Path) -> Result<Option<Raw>> {
        let file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
        let Some(mut tiff) = Tiff::open(file, 0) else {
            return Ok(None);
        };
        let first = tiff.first;
        let Some(ifd0) = tiff.ifd(first) else {
            return Ok(None);
        };
        if !ifd0.contains_key(&DNG_VERSION) {
            return Ok(None);
        }
        let number = |tiff: &mut Tiff, ifd: &BTreeMap<u16, Entry>, tag| {
            ifd.get(&tag)
                .and_then(|e| tiff.numbers(e))
                .and_then(|v| v.first().copied())
        };
        let orientation = number(&mut tiff, &ifd0, ORIENTATION).unwrap_or(1.) as u16;
        let subs = ifd0
            .get(&SUB_IFDS)
            .and_then(|e| tiff.offsets(e))
            .unwrap_or_default();
        let mut candidates = vec![first];
        candidates.extend(subs.into_iter().take(8));
        for offset in candidates {
            let Some(ifd) = tiff.ifd(offset) else {
                continue;
            };
            let kind = number(&mut tiff, &ifd, NEW_SUBFILE_TYPE).unwrap_or(0.);
            if kind == 0. && number(&mut tiff, &ifd, PHOTOMETRIC) == Some(LINEAR_RAW) {
                return Ok(Some(Raw {
                    entries: ifd,
                    little: tiff.little,
                    orientation,
                }));
            }
        }
        bail!("{} is a DNG without a linear raw image", path.display())
    }

    pub(super) fn read(path: &Path, raw: Raw, cancel: Cancel<'_>) -> Result<ScannerSamples> {
        let Some(facts) = linear_scan::scan_facts(path) else {
            bail!(
                "{} is not a DNG SilverFast wrote: its samples' encoding is unknown",
                path.display()
            );
        };
        if !facts.linear {
            bail!(
                "{} is not declared linear (SilverFast HDR scan at gamma 1)",
                path.display()
            );
        }
        let file = std::fs::File::open(path)?;
        let mut tiff = Tiff::open(file, 0).context("the DNG's header")?;
        let ifd = &raw.entries;
        let number = |tiff: &mut Tiff, tag| {
            ifd.get(&tag)
                .and_then(|e| tiff.numbers(e))
                .and_then(|v| v.first().copied())
        };
        if let Some(tag) = RESCALING.iter().find(|t| ifd.contains_key(t)) {
            bail!(
                "{}'s raw image has tag {tag}, which rescales or crops its samples",
                path.display()
            );
        }
        if ifd.contains_key(&TILE_WIDTH) {
            bail!("{}'s raw image is tiled, which isn't read", path.display());
        }
        let width = number(&mut tiff, WIDTH).context("no width")? as usize;
        let height = number(&mut tiff, HEIGHT).context("no height")? as usize;
        let channels = number(&mut tiff, SAMPLES).unwrap_or(1.) as usize;
        let bits = ifd
            .get(&BITS)
            .and_then(|e| tiff.numbers(e))
            .unwrap_or_default();
        let compression = number(&mut tiff, COMPRESSION).unwrap_or(1.);
        // Unsigned integers, TIFF's default when the tag is absent; never floats.
        let unsigned = ifd
            .get(&SAMPLE_FORMAT)
            .map(|e| tiff.numbers(e).is_some_and(|v| v.iter().all(|f| *f == 1.)))
            .unwrap_or(true);
        let planar = number(&mut tiff, PLANAR).unwrap_or(1.);
        if !matches!(channels, 1 | 3)
            || bits.len() != channels
            || bits.iter().any(|b| *b != 16.)
            || compression != 1.
            || planar != 1.
            || !unsigned
        {
            bail!(
                "{}'s raw image is {channels} sample(s) of {bits:?} bits, compression {compression}: only uncompressed, interleaved 16-bit unsigned grey or RGB is read",
                path.display()
            );
        }
        anyhow::ensure!(
            width > 0 && height > 0 && (width as u64) * (height as u64) <= 150_000_000,
            "{}'s raw image is {width} × {height}",
            path.display()
        );
        let offsets = ifd
            .get(&STRIP_OFFSETS)
            .and_then(|e| strip_values(&mut tiff, e))
            .context("no strip offsets")?;
        let counts = ifd
            .get(&STRIP_BYTES)
            .and_then(|e| strip_values(&mut tiff, e))
            .context("no strip byte counts")?;
        anyhow::ensure!(
            offsets.len() == counts.len(),
            "the strips don't match their sizes"
        );
        // Within usize after the size check above, but computed so it can't wrap if
        // that check ever changes.
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(channels))
            .and_then(|n| n.checked_mul(2))
            .context("the raw image's size overflows")?;
        anyhow::ensure!(
            counts.iter().sum::<u64>() == expected as u64,
            "the strips hold {} bytes, the image {expected}",
            counts.iter().sum::<u64>()
        );
        let mut bytes = Vec::with_capacity(expected);
        let mut file = std::fs::File::open(path)?;
        for (offset, count) in offsets.iter().zip(&counts) {
            if bytes.len() % (1 << 24) == 0 {
                cancel.check("Reading cancelled")?;
            }
            file.seek(SeekFrom::Start(*offset))?;
            let start = bytes.len();
            bytes.resize(start + *count as usize, 0);
            file.read_exact(&mut bytes[start..])
                .context("the raw image is cut off")?;
        }
        let samples: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| match raw.little {
                true => u16::from_le_bytes(*b),
                false => u16::from_be_bytes(*b),
            })
            .collect();
        let (width, height, samples) =
            oriented(width, height, channels, samples, raw.orientation, path)?;
        Ok(ScannerSamples {
            width: width as u32,
            height: height as u32,
            channels,
            samples,
            infrared: None,
            infrared_unsupported: None,
            negative: facts.negative,
            software: facts.software,
        })
    }

    /// All values of a SHORT or LONG entry, as strip offsets and sizes are.
    fn strip_values(tiff: &mut Tiff, e: &Entry) -> Option<Vec<u64>> {
        match e.kind {
            rawmakase_tiff::kind::SHORT => {
                let b = read_all(tiff, e, 2)?;
                Some(
                    b.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| tiff.u16(c) as u64)
                        .collect(),
                )
            }
            rawmakase_tiff::kind::LONG => tiff.offsets(e),
            _ => None,
        }
    }

    /// An entry's value bytes, through [`Tiff::bytes`]' 1 MiB reads.
    fn read_all(tiff: &mut Tiff, e: &Entry, size: usize) -> Option<Vec<u8>> {
        let len = (e.count as usize).checked_mul(size)?;
        if len <= 4 {
            return Some(e.value[..len].to_vec());
        }
        tiff.bytes(tiff.u32(&e.value) as u64, len)
    }

    /// The samples turned upright by TIFF orientation `orientation`.
    fn oriented(
        width: usize,
        height: usize,
        channels: usize,
        samples: Vec<u16>,
        orientation: u16,
        path: &Path,
    ) -> Result<(usize, usize, Vec<u16>)> {
        if orientation == 1 {
            return Ok((width, height, samples));
        }
        let Some(turn) = image::metadata::Orientation::from_exif(orientation as u8) else {
            bail!("{} has orientation {orientation}", path.display());
        };
        let mut image = match channels {
            1 => image::DynamicImage::ImageLuma16(
                image::ImageBuffer::from_raw(width as u32, height as u32, samples)
                    .context("size")?,
            ),
            _ => image::DynamicImage::ImageRgb16(
                image::ImageBuffer::from_raw(width as u32, height as u32, samples)
                    .context("size")?,
            ),
        };
        image.apply_orientation(turn);
        let (w, h) = (image.width() as usize, image.height() as usize);
        let samples = match image {
            image::DynamicImage::ImageLuma16(b) => b.into_raw(),
            image::DynamicImage::ImageRgb16(b) => b.into_raw(),
            _ => unreachable!("turned images keep their sample type"),
        };
        Ok((w, h, samples))
    }
}
