//! Scanner intensity and RGB transmission, the model's inputs:
//!
//! - [`from_samples`] (contract `scanner-intensity-transmission` v1): one channel,
//!   `(r + g + b) / (3 × 65535)` for RGB and `v / 65535` for grayscale.
//! - [`rgb_from_samples`] (contract `scanner-rgb-transmission` v1): three planar
//!   channels `[3, H, W]`, each sample normalized by `65535`; grayscale scans are
//!   replicated to `[v, v, v]` so monochrome sits cleanly on the neutral axis.
//!
//! Values are the scanner's own linear measure of transmitted light, never
//! stretched per tile or per frame (no auto-levels): the same sample always gives
//! the same input.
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

/// Three planar channels (`[R, G, B]`, each `width × height` in row-major order)
/// normalized by `65535` in `f32`. For 1-channel grayscale scans, the single
/// plane is replicated across all three channels (`[I, I, I]`).
/// `None` for another channel count or a length that isn't whole pixels.
pub fn rgb_from_samples(samples: &[u16], channels: usize) -> Option<Vec<f32>> {
    if !matches!(channels, 1 | 3) || !samples.len().is_multiple_of(channels) {
        return None;
    }
    let pixels = samples.len() / channels;
    let mut out = vec![0f32; pixels * 3];
    let (r, gb) = out.split_at_mut(pixels);
    let (g, b) = gb.split_at_mut(pixels);
    match channels {
        1 => {
            for (i, v) in samples.iter().enumerate() {
                let f = *v as f32 / 65535.;
                r[i] = f;
                g[i] = f;
                b[i] = f;
            }
        }
        _ => {
            for (i, p) in samples.as_chunks::<3>().0.iter().enumerate() {
                r[i] = p[0] as f32 / 65535.;
                g[i] = p[1] as f32 / 65535.;
                b[i] = p[2] as f32 / 65535.;
            }
        }
    }
    Some(out)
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
    fn planar_rgb_splits_channels_and_replicates_grey() {
        let rgb = rgb_from_samples(&[0, 65535, 32768, 65535, 0, 65535], 3).unwrap();
        assert_eq!(rgb.len(), 6);
        assert_eq!(rgb[0], 0.);
        assert_eq!(rgb[1], 1.);
        assert_eq!(rgb[2], 1.);
        assert_eq!(rgb[3], 0.);
        assert!((rgb[4] - 32768. / 65535.).abs() < 1e-7);
        assert_eq!(rgb[5], 1.);

        let grey = rgb_from_samples(&[0, 65535], 1).unwrap();
        assert_eq!(grey, [0., 1., 0., 1., 0., 1.]);
    }

    #[test]
    fn other_layouts_are_refused() {
        assert!(from_samples(&[1, 2, 3, 4], 3).is_none());
        assert!(from_samples(&[1, 2, 3, 4], 4).is_none());
        assert!(rgb_from_samples(&[1, 2, 3, 4], 3).is_none());
        assert!(rgb_from_samples(&[1, 2, 3, 4], 4).is_none());
    }
}
