//! Infrared analysis and region healing as plain buffers, for offline tools that
//! label and repair film dust outside a render (docs/film-dust.md): the same
//! analysis and healing Infrared Dust Removal renders with, without its caching,
//! recipe or image types.
//!
//! [`analyse`] exposes what the healing mask is made from before the mask's
//! opening and dilation: each sample's infrared as a share of its local level (the
//! attenuation score), the samples below a threshold of it (raw support), and the
//! film's area. [`heal`] heals the regions of a caller's mask within a caller's
//! film region, on linear RGB in the scanner's own values, with the refusal on
//! excessive coverage the render applies.
use super::{Refusal, mask, repair};
use anyhow::Result;
use rawmakase_cancel::Cancel;
use rawmakase_model::camera_data::InfraredPlane;
use rayon::prelude::*;

/// The most of the film a repair mask may cover before [`heal`] refuses it: the
/// same conservative guard Infrared Dust Removal applies (2%).
pub const MAX_COVERAGE: f32 = mask::MAX_MASK;

/// What an infrared plane shows before any threshold is chosen.
pub struct Analysis {
    pub width: usize,
    pub height: usize,
    /// Inside the film, away from its edge, where defects are looked for; or why the
    /// plane doesn't look like a scan's.
    pub film: Result<Vec<bool>, Refusal>,
    /// Each sample's infrared over its local level (31-sample separable median),
    /// 1 on clean film and lower where something blocks the light; 1 outside the
    /// film and everywhere when the film is refused.
    pub score: Vec<f32>,
}

/// The [`Analysis`] of `plane`. Stops with an error once `cancel` is set.
pub fn analyse(plane: &InfraredPlane, cancel: Cancel<'_>) -> Result<Analysis> {
    let analysis = mask::analyse(plane, cancel)?;
    let (width, height) = (analysis.width, analysis.height);
    match analysis.film {
        Ok(film) => {
            let score = plane
                .samples()
                .par_iter()
                .zip(&film.level)
                .zip(&film.inside)
                .map(|((ir, level), inside)| match inside {
                    true => *ir as f32 / (*level).max(1) as f32,
                    false => 1.,
                })
                .collect();
            Ok(Analysis {
                width,
                height,
                film: Ok(film.inside),
                score,
            })
        }
        Err(refusal) => Ok(Analysis {
            width,
            height,
            film: Err(refusal),
            score: vec![1.; width * height],
        }),
    }
}

/// The samples inside the film whose score is below `threshold`: the raw support,
/// before the healing mask's opening and dilation. Empty when the film is refused.
pub fn support(analysis: &Analysis, threshold: f32) -> Vec<bool> {
    match &analysis.film {
        Ok(film) => analysis
            .score
            .par_iter()
            .zip(film)
            .map(|(s, inside)| *inside && *s < threshold)
            .collect(),
        Err(_) => vec![false; analysis.width * analysis.height],
    }
}

/// The mask Infrared Dust Removal heals at `threshold`: [`support`] opened once
/// and dilated twice within the film. Empty when the film is refused.
pub fn repair_mask(analysis: &Analysis, threshold: f32) -> Vec<bool> {
    let (width, height) = (analysis.width, analysis.height);
    match &analysis.film {
        Ok(film) => mask::open_and_dilate(&support(analysis, threshold), film, width, height),
        Err(_) => vec![false; width * height],
    }
}

/// `mask` grown by `steps` steps of a cross-shaped dilation, for a caller that
/// dilates a predicted mask the way the infrared mask is.
pub fn dilate(mask: &[bool], width: usize, height: usize, steps: u32) -> Vec<bool> {
    let mut grown = mask.to_vec();
    for _ in 0..steps {
        grown = mask::dilate_once(&grown, width, height);
    }
    grown
}

/// What [`heal`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Healed {
    /// Every region of the mask that lies inside the film was healed.
    Done {
        /// Regions healed: those inside the film, not touching its edge (those are
        /// `at_film_edge`, apart).
        regions: usize,
        /// Of `regions`, those that took a donor's texture, and those the membrane
        /// alone filled.
        from_donor: usize,
        diffused: usize,
        /// Pixels the mask covered within the film, those of regions at its edge
        /// included (`at_film_edge_pixels` of them); and of the healed regions' pixels,
        /// those left as they were because no clean film was in reach.
        pixels: usize,
        unhealed: usize,
        /// Regions, and their pixels, left as they were because they touch the
        /// film region's edge: the membrane would meet the pixels outside it.
        at_film_edge: usize,
        at_film_edge_pixels: usize,
    },
    /// Nothing was healed: the mask, clipped to the film, covered this share of
    /// the film, more than `max_coverage` allows.
    Refused { coverage: f32 },
}

/// Why [`heal`] could not run on its inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealError {
    /// The buffers' lengths don't match `width` × `height`.
    Size(String),
    /// The film region is empty.
    NoFilm,
}

impl std::fmt::Display for HealError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Size(why) => write!(f, "{why}"),
            Self::NoFilm => write!(f, "the film region is empty"),
        }
    }
}

impl std::error::Error for HealError {}

/// Heals, in place, the regions `mask` covers in `pixels` (`width` × `height`
/// linear RGB in the scanner's own values), taking donors only from `film` and
/// never from the mask. The mask is clipped to `film` first; when what remains
/// covers more than `max_coverage` of the film nothing is healed
/// ([`Healed::Refused`]). Only pixels of the clipped mask change. Stops with an
/// error once `cancel` is set, leaving `pixels` as they were.
pub fn heal(
    pixels: &mut [[f32; 3]],
    width: usize,
    height: usize,
    mask: &[bool],
    film: &[bool],
    max_coverage: f32,
    cancel: Cancel<'_>,
) -> Result<Healed> {
    let count = width.saturating_mul(height);
    for (name, len) in [
        ("pixels", pixels.len()),
        ("mask", mask.len()),
        ("film", film.len()),
    ] {
        if len != count {
            return Err(HealError::Size(format!(
                "{name} holds {len} values, expected {width} × {height}"
            ))
            .into());
        }
    }
    let area = film.iter().filter(|f| **f).count();
    if area == 0 {
        return Err(HealError::NoFilm.into());
    }
    let clipped: Vec<bool> = mask.par_iter().zip(film).map(|(m, f)| *m && *f).collect();
    let covered = clipped.iter().filter(|m| **m).count();
    let coverage = covered as f32 / area as f32;
    if coverage > max_coverage {
        return Ok(Healed::Refused { coverage });
    }
    // A region is healed only when every pixel beside it is film: the membrane meets
    // the region's surroundings, which must not be the holder or another frame.
    let (regions, edge): (Vec<_>, Vec<_>) = mask::components(&clipped, width, height)
        .into_iter()
        .partition(|r| surrounded_by_film(r, film, width, height));
    let counts = repair::heal(
        pixels,
        width,
        &clipped,
        film,
        &regions,
        repair::Space::Own,
        cancel,
    )?;
    Ok(Healed::Done {
        regions: regions.len(),
        from_donor: counts.donor,
        diffused: counts.diffused,
        pixels: covered,
        unhealed: counts.unhealed,
        at_film_edge: edge.len(),
        at_film_edge_pixels: edge.iter().map(|r| r.pixels.len()).sum(),
    })
}

/// Whether every 4-neighbour of `region` within the image is film. The image's own
/// edge counts as film's: the healing mirrors the image there.
fn surrounded_by_film(
    region: &mask::Component,
    film: &[bool],
    width: usize,
    height: usize,
) -> bool {
    region.pixels.iter().all(|&i| {
        let (x, y) = (i % width, i / width);
        (x == 0 || film[i - 1])
            && (x + 1 == width || film[i + 1])
            && (y == 0 || film[i - width])
            && (y + 1 == height || film[i + width])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 200;
    const H: usize = 160;

    /// A clean plane of film with a holder border, a speck at (100, 80) and a
    /// one-sample-wide hair along row 40.
    fn plane() -> InfraredPlane {
        let mut samples = vec![0u16; W * H];
        for y in 0..H {
            for x in 0..W {
                let film = (6..W - 6).contains(&x) && (6..H - 6).contains(&y);
                let mut v = if film { 40_000 } else { 500 };
                if film && (x as i32 - 100).pow(2) + (y as i32 - 80).pow(2) <= 9 {
                    v = 10_000;
                }
                if film && y == 40 && (60..140).contains(&x) {
                    v = 15_000;
                }
                samples[y * W + x] = v;
            }
        }
        InfraredPlane::new(W as u32, H as u32, samples).unwrap()
    }

    /// The score is 1 on clean film and low on a defect, and the raw support keeps
    /// the one-sample hair that the repair mask's opening drops.
    #[test]
    fn support_keeps_what_the_opening_drops() {
        let analysis = analyse(&plane(), Cancel::NEVER).unwrap();
        let film = analysis.film.as_ref().unwrap();
        assert!(film[80 * W + 100]);
        assert!((analysis.score[80 * W + 150] - 1.).abs() < 1e-3);
        assert!(analysis.score[80 * W + 100] < 0.5);
        let support = support(&analysis, 0.7);
        assert!(support[80 * W + 100]);
        assert!(support[40 * W + 100], "the hair is in the raw support");
        let repair = repair_mask(&analysis, 0.7);
        assert!(repair[80 * W + 100]);
        assert!(!repair[40 * W + 100], "the opening drops a one-sample hair");
        assert!(!support[2 * W + 2], "nothing outside the film");
    }

    #[test]
    fn a_refused_plane_supports_nothing() {
        let plane = InfraredPlane::new(W as u32, H as u32, vec![300; W * H]).unwrap();
        let analysis = analyse(&plane, Cancel::NEVER).unwrap();
        // A uniform plane is all film by the rules; a dark one with no bright film
        // at all is refused.
        let dark: Vec<u16> = (0..W * H)
            .map(|i| if i % W < 10 { 50_000 } else { 10 })
            .collect();
        let refused = analyse(
            &InfraredPlane::new(W as u32, H as u32, dark).unwrap(),
            Cancel::NEVER,
        )
        .unwrap();
        assert!(refused.film.is_err());
        assert!(support(&refused, 0.9).iter().all(|s| !s));
        assert_eq!(analysis.score.len(), W * H);
    }

    fn grey_image(value: f32) -> Vec<[f32; 3]> {
        (0..W * H)
            .map(|i| {
                let ripple = 0.01 * ((i % 7) as f32 - 3.);
                [value + ripple; 3]
            })
            .collect()
    }

    /// Only the clipped mask's pixels change, and a speck is brought to its
    /// surroundings.
    #[test]
    fn heal_changes_only_the_clipped_mask() {
        let mut pixels = grey_image(0.5);
        let mut mask = vec![false; W * H];
        for y in 70..80 {
            for x in 90..100 {
                pixels[y * W + x] = [0.05; 3];
                mask[y * W + x] = true;
            }
        }
        // A masked pixel outside the film is never touched.
        mask[0] = true;
        pixels[0] = [0.9; 3];
        let film: Vec<bool> = (0..W * H)
            .map(|i| (4..W - 4).contains(&(i % W)) && (4..H - 4).contains(&(i / W)))
            .collect();
        let before = pixels.clone();
        let healed = heal(&mut pixels, W, H, &mask, &film, 0.02, Cancel::NEVER).unwrap();
        let Healed::Done {
            regions, pixels: n, ..
        } = healed
        else {
            panic!("{healed:?}")
        };
        assert_eq!((regions, n), (1, 100));
        for i in 0..W * H {
            if !(mask[i] && film[i]) {
                assert_eq!(pixels[i], before[i], "pixel {i} changed");
            }
        }
        let centre = pixels[75 * W + 95][0];
        assert!((centre - 0.5).abs() < 0.05, "{centre}");
    }

    /// A defect on the film region's edge, beside the holder, is left as it is and
    /// reported, never filled with the holder's values.
    #[test]
    fn a_region_on_the_film_edge_is_left_and_reported() {
        let mut pixels = grey_image(0.5);
        let film: Vec<bool> = (0..W * H).map(|i| i % W >= 20).collect();
        for p in pixels.iter_mut().enumerate().filter(|(i, _)| i % W < 20) {
            *p.1 = [0.; 3];
        }
        let mut mask = vec![false; W * H];
        for y in 50..53 {
            for x in 20..23 {
                mask[y * W + x] = true;
                pixels[y * W + x] = [0.05; 3];
            }
        }
        let before = pixels.clone();
        let healed = heal(&mut pixels, W, H, &mask, &film, 0.02, Cancel::NEVER).unwrap();
        let Healed::Done {
            regions,
            at_film_edge,
            at_film_edge_pixels,
            ..
        } = healed
        else {
            panic!("{healed:?}")
        };
        assert_eq!((regions, at_film_edge, at_film_edge_pixels), (0, 1, 9));
        assert_eq!(pixels, before);
    }

    #[test]
    fn heal_refuses_excessive_coverage_and_bad_sizes() {
        let mut pixels = grey_image(0.5);
        let film = vec![true; W * H];
        let mask: Vec<bool> = (0..W * H).map(|i| i % 10 == 0).collect();
        let before = pixels.clone();
        let healed = heal(&mut pixels, W, H, &mask, &film, 0.02, Cancel::NEVER).unwrap();
        assert!(matches!(healed, Healed::Refused { coverage } if coverage > 0.09));
        assert_eq!(pixels, before);
        let short = vec![true; W * H - 1];
        assert!(heal(&mut pixels, W, H, &mask, &short, 0.02, Cancel::NEVER).is_err());
        let none = vec![false; W * H];
        assert!(heal(&mut pixels, W, H, &mask, &none, 0.02, Cancel::NEVER).is_err());
    }
}
