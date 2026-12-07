//! Scanner intensity, the model's one input channel: for RGB the arithmetic mean
//! of the three channels each normalized by 65535, for grayscale the normalized
//! value. It is the scanner's own linear measure of transmitted light, not a
//! calibrated luminance, and it is never stretched per tile or per frame (no
//! auto-levels): the same sample always gives the same input.
//!
//! The samples must be what the scanner wrote, linear and upright, before any
//! crop, inversion or edit (`rawmakase_decode::raster::scanner` reads them).

/// The scanner intensity of `samples`, `channels` (1 or 3) interleaved per pixel:
/// `(r + g + b) / (3 × 65535)`, or `v / 65535`, computed in `f32` in that order.
/// `None` for another channel count or a length that isn't whole pixels.
pub fn from_samples(samples: &[u16], channels: usize) -> Option<Vec<f32>> {
    if !matches!(channels, 1 | 3) || !samples.len().is_multiple_of(channels) {
        return None;
    }
    Some(match channels {
        1 => samples.iter().map(|v| *v as f32 / 65535.).collect(),
        _ => samples
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / (3. * 65535.))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_is_the_mean_and_grey_the_value() {
        let rgb = from_samples(&[0, 65535, 32768, 65535, 65535, 65535], 3).unwrap();
        assert_eq!(rgb.len(), 2);
        assert!((rgb[0] - (65535. + 32768.) / (3. * 65535.)).abs() < 1e-7);
        assert_eq!(rgb[1], 1.);
        assert_eq!(from_samples(&[0, 65535], 1).unwrap(), [0., 1.]);
    }

    #[test]
    fn other_layouts_are_refused() {
        assert!(from_samples(&[1, 2, 3, 4], 3).is_none());
        assert!(from_samples(&[1, 2, 3, 4], 4).is_none());
    }
}
