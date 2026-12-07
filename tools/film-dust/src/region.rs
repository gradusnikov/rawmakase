//! The film region healing may take donors from and write into: a rectangle or a
//! polygon in the scan's upright pixel coordinates, given explicitly. It is never
//! inferred from the infrared plane or from the predicted mask.
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// A verified film region.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FilmRegion {
    /// `[x0, y0, x1, y1)` in pixels.
    Rect([f64; 4]),
    /// Vertices in pixels; a pixel is inside when its centre is (even-odd rule).
    Polygon(Vec<[f64; 2]>),
}

impl serde::Serialize for FilmRegion {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_json().serialize(s)
    }
}

impl FilmRegion {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
        Self::parse(&text).with_context(|| format!("the film region in {}", path.display()))
    }

    pub(crate) fn parse(text: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(text)?;
        let number = |v: &Value| v.as_f64().filter(|n| n.is_finite()).context("not a number");
        if let Some(rect) = value.get("rect") {
            let items = rect.as_array().context("rect is not a list")?;
            if items.len() != 4 {
                bail!("rect must be [x0, y0, x1, y1]");
            }
            let r = [
                number(&items[0])?,
                number(&items[1])?,
                number(&items[2])?,
                number(&items[3])?,
            ];
            if r[2] <= r[0] || r[3] <= r[1] {
                bail!("rect {r:?} is empty");
            }
            return Ok(Self::Rect(r));
        }
        if let Some(polygon) = value.get("polygon") {
            let points = polygon
                .as_array()
                .context("polygon is not a list")?
                .iter()
                .map(|p| {
                    let xy = p
                        .as_array()
                        .filter(|a| a.len() == 2)
                        .context("a vertex is not [x, y]")?;
                    Ok([number(&xy[0])?, number(&xy[1])?])
                })
                .collect::<Result<Vec<_>>>()?;
            if points.len() < 3 {
                bail!("a polygon needs at least three vertices");
            }
            return Ok(Self::Polygon(points));
        }
        bail!("expected {{\"rect\": [...]}} or {{\"polygon\": [...]}}")
    }

    fn to_json(&self) -> Value {
        match self {
            Self::Rect(r) => serde_json::json!({ "rect": r }),
            Self::Polygon(p) => serde_json::json!({ "polygon": p }),
        }
    }

    /// The region as a `width` × `height` raster; an error when it holds no pixel.
    pub(crate) fn raster(&self, width: usize, height: usize) -> Result<Vec<bool>> {
        let mut out = vec![false; width * height];
        for y in 0..height {
            for x in 0..width {
                let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
                out[y * width + x] = match self {
                    Self::Rect([x0, y0, x1, y1]) => cx >= *x0 && cx < *x1 && cy >= *y0 && cy < *y1,
                    Self::Polygon(p) => inside(p, cx, cy),
                };
            }
        }
        if !out.iter().any(|f| *f) {
            bail!("the film region holds no pixel of the {width} × {height} scan");
        }
        Ok(out)
    }
}

/// Whether `(x, y)` is inside `polygon` by the even-odd rule.
fn inside(polygon: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut odd = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let ([xi, yi], [xj, yj]) = (polygon[i], polygon[j]);
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            odd = !odd;
        }
        j = i;
    }
    odd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rects_and_polygons_rasterize_by_pixel_centres() {
        let rect = FilmRegion::parse(r#"{"rect": [1, 1, 3, 2]}"#).unwrap();
        let r = rect.raster(4, 3).unwrap();
        assert_eq!(r.iter().filter(|v| **v).count(), 2);
        assert!(r[5] && r[6]);
        let tri = FilmRegion::parse(r#"{"polygon": [[0,0],[4,0],[0,4]]}"#).unwrap();
        let t = tri.raster(4, 4).unwrap();
        assert!(t[0] && !t[15]);
    }

    #[test]
    fn bad_regions_are_refused() {
        for text in [
            r#"{"rect": [3, 1, 1, 2]}"#,
            r#"{"rect": [1, 2]}"#,
            r#"{"polygon": [[0,0],[1,1]]}"#,
            r#"{}"#,
        ] {
            assert!(FilmRegion::parse(text).is_err(), "{text}");
        }
        let outside = FilmRegion::parse(r#"{"rect": [10, 10, 20, 20]}"#).unwrap();
        assert!(outside.raster(4, 4).is_err());
    }
}
