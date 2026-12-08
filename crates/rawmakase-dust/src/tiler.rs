//! A frame cut into overlapping square tiles, each answered by the model, and the
//! answers blended into one full-resolution map. The frame is never resized.
//!
//! Along each axis of `n` pixels, tiles of side `T` start every `T − overlap`
//! pixels from 0, and a last one starts at `n − T` so that it ends on the edge;
//! an axis shorter than a tile has one tile at 0. A tile reaching past the frame
//! reads the frame mirrored about its edge pixels ([`mirror`]), so a frame smaller
//! than a tile, or of odd size, needs no special case. Each tile's answer is
//! weighted by a ramp `min(1, (d + 1) / (overlap + 1))` of its distance `d` from
//! each side a neighbouring tile shares, and 1 toward the frame's own edges, and
//! the map is the weighted mean: every pixel has a weight of at least
//! `1 / (overlap + 1)²`.
//!
//! The answers are accumulated one row of tiles at a time, and each image row is
//! handed to the caller once no later tile can reach it, so the accumulator holds
//! at most one tile's height of rows whatever the frame's size. Python's mirror of
//! this tiler (`tools/film-dust/film_dust/tiling.py`) follows the same rules, for
//! parity checks.
use crate::InferenceError;
use crate::contract::Tiling;
use crate::model::TileModel;
use rawmakase_cancel::Cancel;

/// The starting positions of the tiles along an axis of `n` pixels. `tile` must
/// be larger than `overlap` (a contract's tiling always is, see
/// [`Contract::check`](crate::contract::Contract::check)); otherwise the stride
/// would be zero or negative, so this panics instead of never returning.
pub fn positions(n: usize, tile: usize, overlap: usize) -> Vec<usize> {
    assert!(
        tile > overlap,
        "tiles of {tile} pixels can't overlap by {overlap}"
    );
    if n <= tile {
        return vec![0];
    }
    let stride = tile - overlap;
    let mut out = Vec::new();
    let mut x = 0;
    while x + tile < n {
        out.push(x);
        x += stride;
    }
    out.push(n - tile);
    out.dedup();
    out
}

/// The pixel of an axis of `n` pixels that position `i` (at or past 0) reads:
/// mirrored about the edge pixels, which are not repeated (`n − 1` is followed by
/// `n − 2`), and periodic for positions further out than one mirror.
pub fn mirror(i: usize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i % period;
    if m >= n { period - m } else { m }
}

/// The weight of offset `t` in a tile at `index` of `count` along an axis, with
/// ramps of `overlap` pixels toward the sides it shares with a neighbour.
fn weight(t: usize, tile: usize, index: usize, count: usize, overlap: usize) -> f32 {
    let ramp = |d: usize| ((d + 1) as f32 / (overlap + 1) as f32).min(1.);
    let mut w = 1f32;
    if index > 0 {
        w = w.min(ramp(t));
    }
    if index + 1 < count {
        w = w.min(ramp(tile - 1 - t));
    }
    w
}

/// The tile at `x0`, `y0` of side `tile` from `image` (`width` × `height`), read
/// mirrored past its edges.
pub fn tile_input(
    image: &[f32],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    tile: usize,
) -> Vec<f32> {
    tile_input_channels(image, 1, width, height, x0, y0, tile)
}

/// The tile at `x0`, `y0` of side `tile` from planar `image` (`channels` × `height` × `width`),
/// returned planar (`channels` × `tile` × `tile`), mirrored past its edges.
pub fn tile_input_channels(
    image: &[f32],
    channels: usize,
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    tile: usize,
) -> Vec<f32> {
    let columns: Vec<usize> = (0..tile).map(|t| mirror(x0 + t, width)).collect();
    let plane = width * height;
    let mut out = Vec::with_capacity(channels * tile * tile);
    for c in 0..channels {
        let base = c * plane;
        for ty in 0..tile {
            let row = base + mirror(y0 + ty, height) * width;
            out.extend(columns.iter().map(|x| image[row + x]));
        }
    }
    out
}

/// Progress through a frame: tiles answered and the tiles there are.
pub type Progress<'a> = &'a mut dyn FnMut(usize, usize);

/// A planar frame (`channels` × `height` × `width` values, each plane row by row).
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    pub values: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
}

/// Runs `model` over `frame` in the tiles
/// `tiling` says, and hands each finished row of the blended map to `row`, in
/// order from the top, with its index. Stops with [`InferenceError::Cancelled`]
/// once `cancel` is set; rows already handed on stay so.
pub fn run(
    model: &mut dyn TileModel,
    frame: Frame<'_>,
    tiling: Tiling,
    cancel: Cancel<'_>,
    progress: Progress<'_>,
    mut row: impl FnMut(usize, &[f32]),
) -> Result<(), InferenceError> {
    let Tiling { tile, overlap } = tiling;
    // The contract's rule, checked here too: this is public, and a tiling that breaks
    // it would never finish (a zero stride) or blend wrongly.
    if tile == 0 || overlap * 2 >= tile {
        return Err(InferenceError::Failed(format!(
            "tiles of {tile} pixels overlapping by {overlap}: the overlap must be under half a tile"
        )));
    }
    let Frame {
        values: image,
        width,
        height,
        channels,
    } = frame;
    if channels == 0 || width == 0 || height == 0 || image.len() != channels * width * height {
        return Err(InferenceError::Failed(format!(
            "an image of {} values is not {channels} × {width} × {height}",
            image.len()
        )));
    }
    let xs = positions(width, tile, overlap);
    let ys = positions(height, tile, overlap);
    let total = xs.len() * ys.len();
    let wx: Vec<Vec<f32>> = (0..xs.len())
        .map(|i| {
            (0..tile)
                .map(|t| weight(t, tile, i, xs.len(), overlap))
                .collect()
        })
        .collect();
    // Rows `low..low + held` of the frame, accumulated: the weighted answers and
    // the weights.
    let mut low = 0usize;
    let mut sum: Vec<f32> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    let mut done = 0;
    let flush = |until: usize,
                 low: &mut usize,
                 sum: &mut Vec<f32>,
                 weights: &mut Vec<f32>,
                 row: &mut dyn FnMut(usize, &[f32])| {
        let rows = until.saturating_sub(*low).min(sum.len() / width);
        for r in 0..rows {
            let s = &sum[r * width..(r + 1) * width];
            let w = &weights[r * width..(r + 1) * width];
            let values: Vec<f32> = s.iter().zip(w).map(|(s, w)| s / w).collect();
            row(*low + r, &values);
        }
        sum.drain(..rows * width);
        weights.drain(..rows * width);
        *low += rows;
    };
    for (yi, y0) in ys.iter().copied().enumerate() {
        // Rows above this tile row are reached by no later tile.
        flush(y0, &mut low, &mut sum, &mut weights, &mut row);
        let reach = (y0 + tile).min(height);
        let need = (reach - low) * width;
        if sum.len() < need {
            sum.resize(need, 0.);
            weights.resize(need, 0.);
        }
        let wy: Vec<f32> = (0..tile)
            .map(|t| weight(t, tile, yi, ys.len(), overlap))
            .collect();
        for (xi, x0) in xs.iter().copied().enumerate() {
            rawmakase_inference::runtime::cancelled(cancel)?;
            let input = tile_input_channels(image, channels, width, height, x0, y0, tile);
            let output = model.run(&input, tile, cancel)?;
            if output.len() != tile * tile {
                return Err(InferenceError::OutputInvalid(format!(
                    "a tile answered {} values, expected {}",
                    output.len(),
                    tile * tile
                )));
            }
            if let Some(bad) = output.iter().find(|v| !(0. ..=1.).contains(*v)) {
                return Err(InferenceError::OutputInvalid(format!(
                    "a tile answered {bad}, outside 0 to 1"
                )));
            }
            let columns = tile.min(width - x0);
            for ty in 0..(reach - y0) {
                let base = (y0 + ty - low) * width + x0;
                let out_row = &output[ty * tile..ty * tile + columns];
                for (tx, v) in out_row.iter().enumerate() {
                    let w = wy[ty] * wx[xi][tx];
                    sum[base + tx] += w * v;
                    weights[base + tx] += w;
                }
            }
            done += 1;
            progress(done, total);
        }
    }
    flush(height, &mut low, &mut sum, &mut weights, &mut row);
    debug_assert_eq!(low, height);
    Ok(())
}

/// [`run`] into a full-frame map of `width` × `height` values for a 1-channel frame.
pub fn run_frame(
    model: &mut dyn TileModel,
    image: &[f32],
    width: usize,
    height: usize,
    tiling: Tiling,
    cancel: Cancel<'_>,
    progress: Progress<'_>,
) -> Result<Vec<f32>, InferenceError> {
    run_frame_channels(model, image, 1, width, height, tiling, cancel, progress)
}

/// [`run`] into a full-frame map of `width` × `height` values for a planar
/// `channels` × `height` × `width` frame.
#[allow(clippy::too_many_arguments)]
pub fn run_frame_channels(
    model: &mut dyn TileModel,
    image: &[f32],
    channels: usize,
    width: usize,
    height: usize,
    tiling: Tiling,
    cancel: Cancel<'_>,
    progress: Progress<'_>,
) -> Result<Vec<f32>, InferenceError> {
    let mut out = vec![0f32; width * height];
    let frame = Frame {
        values: image,
        width,
        height,
        channels,
    };
    run(model, frame, tiling, cancel, progress, |y, values| {
        out[y * width..(y + 1) * width].copy_from_slice(values)
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model that answers its input: blending identical answers must give the
    /// image back exactly where tiles agree, which every pixel's do.
    struct Identity;
    impl TileModel for Identity {
        fn run(
            &mut self,
            input: &[f32],
            _side: usize,
            _cancel: Cancel<'_>,
        ) -> Result<Vec<f32>, InferenceError> {
            Ok(input.to_vec())
        }
    }

    /// A model that answers each tile's own mean everywhere: tiles disagree, so the
    /// blend shows whether seams are smooth.
    struct TileMean;
    impl TileModel for TileMean {
        fn run(
            &mut self,
            input: &[f32],
            _side: usize,
            _cancel: Cancel<'_>,
        ) -> Result<Vec<f32>, InferenceError> {
            let mean = input.iter().sum::<f32>() / input.len() as f32;
            Ok(vec![mean; input.len()])
        }
    }

    fn image(w: usize, h: usize) -> Vec<f32> {
        (0..w * h)
            .map(|i| ((i % w) as f32 * 0.37 + (i / w) as f32 * 0.11).sin() * 0.5 + 0.5)
            .collect()
    }

    const TILING: Tiling = Tiling {
        tile: 64,
        overlap: 16,
    };

    #[test]
    fn positions_cover_the_axis_and_end_on_its_edge() {
        assert_eq!(positions(10, 64, 16), [0]);
        assert_eq!(positions(64, 64, 16), [0]);
        assert_eq!(positions(65, 64, 16), [0, 1]);
        assert_eq!(positions(200, 64, 16), [0, 48, 96, 136]);
        for n in [65, 97, 131, 200, 513] {
            let p = positions(n, 64, 16);
            assert_eq!(*p.last().unwrap() + 64, n);
            assert!(p.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] <= 48));
        }
    }

    #[test]
    #[should_panic(expected = "can't overlap")]
    fn positions_refuse_a_stride_of_zero() {
        positions(100, 16, 16);
    }

    #[test]
    fn a_tiling_against_the_contract_is_refused_not_run() {
        let img = image(40, 40);
        for (tile, overlap) in [(0, 0), (16, 8), (16, 16), (16, 20)] {
            let r = run(
                &mut Identity,
                Frame {
                    values: &img,
                    width: 40,
                    height: 40,
                    channels: 1,
                },
                Tiling { tile, overlap },
                Cancel::NEVER,
                &mut |_, _| {},
                |_, _| {},
            );
            assert!(
                matches!(r, Err(InferenceError::Failed(_))),
                "{tile}/{overlap}"
            );
        }
    }

    #[test]
    fn mirror_reflects_about_edge_pixels() {
        let read: Vec<usize> = (0..9).map(|i| mirror(i, 4)).collect();
        assert_eq!(read, [0, 1, 2, 3, 2, 1, 0, 1, 2]);
        assert_eq!(mirror(5, 1), 0);
    }

    /// Odd sizes, a frame smaller than a tile and one a row high all come back
    /// exactly through identical answers.
    #[test]
    fn identical_answers_blend_to_the_image_at_any_size() {
        for (w, h) in [(131, 97), (17, 9), (1, 1), (200, 1), (64, 64), (65, 129)] {
            let img = image(w, h);
            let out = run_frame(
                &mut Identity,
                &img,
                w,
                h,
                TILING,
                Cancel::NEVER,
                &mut |_, _| {},
            )
            .unwrap();
            for (a, b) in out.iter().zip(&img) {
                assert!((a - b).abs() < 1e-6, "{w}×{h}: {a} against {b}");
            }
        }
    }

    /// Rows come in order, each once, and the accumulator never holds more than a
    /// tile's height of rows.
    #[test]
    fn rows_come_once_in_order() {
        let (w, h) = (150, 333);
        let mut seen = Vec::new();
        let mut calls = 0;
        run(
            &mut Identity,
            Frame {
                values: &image(w, h),
                width: w,
                height: h,
                channels: 1,
            },
            TILING,
            Cancel::NEVER,
            &mut |done, total| {
                calls += 1;
                assert!(done <= total);
            },
            |y, values| {
                assert_eq!(values.len(), w);
                seen.push(y);
            },
        )
        .unwrap();
        assert_eq!(seen, (0..h).collect::<Vec<_>>());
        assert_eq!(
            calls,
            positions(w, 64, 16).len() * positions(h, 64, 16).len()
        );
    }

    /// Where tiles disagree the map moves between them over the overlap without a
    /// jump larger than the step between neighbouring answers allows.
    #[test]
    fn disagreeing_tiles_meet_without_a_hard_seam() {
        let (w, h) = (200, 64);
        let img: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        let out = run_frame(
            &mut TileMean,
            &img,
            w,
            h,
            TILING,
            Cancel::NEVER,
            &mut |_, _| {},
        )
        .unwrap();
        let row = &out[..w];
        let steps: Vec<f32> = row.windows(2).map(|p| (p[1] - p[0]).abs()).collect();
        let largest = steps.iter().cloned().fold(0., f32::max);
        // Tile means differ by about 0.24 between neighbours; spread over the
        // 16-pixel ramp no step is more than a fraction of it.
        assert!(largest < 0.06, "{largest}");
    }

    #[test]
    fn answers_outside_zero_to_one_are_refused() {
        struct Bad;
        impl TileModel for Bad {
            fn run(
                &mut self,
                input: &[f32],
                _side: usize,
                _cancel: Cancel<'_>,
            ) -> Result<Vec<f32>, InferenceError> {
                Ok(vec![f32::NAN; input.len()])
            }
        }
        let err = run_frame(
            &mut Bad,
            &image(10, 10),
            10,
            10,
            TILING,
            Cancel::NEVER,
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(matches!(err, InferenceError::OutputInvalid(_)), "{err:?}");
    }

    #[test]
    fn multichannel_tiling_matches_each_plane() {
        struct ChannelMean;
        impl TileModel for ChannelMean {
            fn run(
                &mut self,
                input: &[f32],
                side: usize,
                _cancel: Cancel<'_>,
            ) -> Result<Vec<f32>, InferenceError> {
                let plane = side * side;
                assert_eq!(input.len(), 3 * plane);
                Ok((0..plane)
                    .map(|i| (input[i] + input[plane + i] + input[2 * plane + i]) / 3.)
                    .collect())
            }
        }
        let (w, h) = (97, 73);
        let plane = w * h;
        let r: Vec<f32> = (0..plane).map(|i| (i % 97) as f32 / 97.).collect();
        let g: Vec<f32> = (0..plane).map(|i| (i / 97) as f32 / 73.).collect();
        let b: Vec<f32> = vec![0.25; plane];
        let mut rgb = Vec::with_capacity(3 * plane);
        rgb.extend_from_slice(&r);
        rgb.extend_from_slice(&g);
        rgb.extend_from_slice(&b);
        let out = run_frame_channels(
            &mut ChannelMean,
            &rgb,
            3,
            w,
            h,
            TILING,
            Cancel::NEVER,
            &mut |_, _| {},
        )
        .unwrap();
        for i in 0..plane {
            let expected = (r[i] + g[i] + b[i]) / 3.;
            assert!((out[i] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn a_cancelled_run_stops() {
        let flag = std::sync::atomic::AtomicBool::new(true);
        let err = run_frame(
            &mut Identity,
            &image(100, 100),
            100,
            100,
            TILING,
            Cancel::new(&flag),
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(matches!(err, InferenceError::Cancelled), "{err:?}");
    }
}
