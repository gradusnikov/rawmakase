//! NumPy `.npy` files (format 1.0, little-endian, C order) of `f32`, `u16` and
//! `u8`: how the native tool hands canonical tensors and masks to the offline
//! Python tools and reads theirs back, so Python never decodes a scan itself.
use anyhow::{Context, Result, bail};
use std::io::{Read, Write};
use std::path::Path;

/// An element type a file may hold.
pub(crate) trait Element: Copy {
    const DESCR: &'static str;
    fn put(self, out: &mut Vec<u8>);
    fn take(bytes: &[u8]) -> Self;
    const SIZE: usize;
}

impl Element for f32 {
    const DESCR: &'static str = "<f4";
    const SIZE: usize = 4;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn take(b: &[u8]) -> Self {
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

impl Element for u16 {
    const DESCR: &'static str = "<u2";
    const SIZE: usize = 2;
    fn put(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn take(b: &[u8]) -> Self {
        u16::from_le_bytes([b[0], b[1]])
    }
}

impl Element for u8 {
    const DESCR: &'static str = "|u1";
    const SIZE: usize = 1;
    fn put(self, out: &mut Vec<u8>) {
        out.push(self);
    }
    fn take(b: &[u8]) -> Self {
        b[0]
    }
}

/// Writes `data` of `shape` to `path`.
pub(crate) fn write<T: Element>(path: &Path, shape: &[usize], data: &[T]) -> Result<()> {
    let count: usize = shape.iter().product();
    if count != data.len() {
        bail!("{} values are not of shape {shape:?}", data.len());
    }
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape_text = match dims.len() {
        1 => format!("({},)", dims[0]),
        _ => format!("({})", dims.join(", ")),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {shape_text}, }}",
        T::DESCR
    );
    // The magic, version, header length and header end on a 64-byte boundary.
    let unpadded = 10 + header.len() + 1;
    header.push_str(&" ".repeat(unpadded.next_multiple_of(64) - unpadded));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * T::SIZE);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in data {
        v.put(&mut out);
    }
    write_atomic(path, &out)
}

/// Writes `bytes` to `path` whole or not at all: into a partial file beside it, synced,
/// then renamed over `path`. A run stopped mid-write leaves no truncated file under
/// the final name.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let partial = partial_path(path);
    let mut file =
        std::fs::File::create(&partial).with_context(|| format!("{}", partial.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&partial, path).with_context(|| format!("{}", path.display()))
}

/// `path` with `.partial` before its extension (`a.tif` → `a.partial.tif`), so a
/// writer that picks its format by the extension still does.
pub(crate) fn partial_path(path: &Path) -> std::path::PathBuf {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = match path.extension() {
        Some(ext) => format!("{stem}.partial.{}", ext.to_string_lossy()),
        None => format!("{stem}.partial"),
    };
    path.with_file_name(name)
}

/// Reads an array of `T` from `path`, with its shape.
pub(crate) fn read<T: Element>(path: &Path) -> Result<(Vec<usize>, Vec<T>)> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("{}", path.display()))?
        .read_to_end(&mut bytes)?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("{} is not a .npy file", path.display());
    }
    let (header_len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => bail!("{}: .npy version {v} is not read", path.display()),
    };
    let header = std::str::from_utf8(bytes.get(start..start + header_len).unwrap_or_default())
        .context("the .npy header is not text")?;
    let field = |key: &str| -> Option<&str> {
        let at = header.find(&format!("'{key}':"))? + key.len() + 3;
        Some(header[at..].trim_start())
    };
    let descr = field("descr").context("no descr")?;
    if !descr.starts_with(&format!("'{}'", T::DESCR)) {
        bail!("{} holds {descr:.6}, expected {}", path.display(), T::DESCR);
    }
    if !field("fortran_order")
        .context("no fortran_order")?
        .starts_with("False")
    {
        bail!("{} is in Fortran order", path.display());
    }
    let shape_text = field("shape").context("no shape")?;
    let close = shape_text.find(')').context("bad shape")?;
    let shape: Vec<usize> = shape_text[1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<Result<_, _>>()
        .context("bad shape")?;
    let count: usize = shape.iter().product();
    let body = &bytes[start + header_len..];
    if body.len() != count * T::SIZE {
        bail!(
            "{} holds {} bytes for shape {shape:?}",
            path.display(),
            body.len()
        );
    }
    let data = body.chunks_exact(T::SIZE).map(T::take).collect();
    Ok((shape, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_file_keeps_the_extension() {
        assert_eq!(
            partial_path(Path::new("/x/confidence.tif")),
            Path::new("/x/confidence.partial.tif")
        );
    }

    #[test]
    fn arrays_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.npy");
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        write(&path, &[3, 4], &data).unwrap();
        let (shape, back) = read::<f32>(&path).unwrap();
        assert_eq!((shape, back), (vec![3, 4], data));
        let bytes = std::fs::read(&path).unwrap();
        let header_end = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!(header_end % 64, 0);
        write(&path, &[5], &[1u16, 2, 3, 4, 5]).unwrap();
        assert_eq!(read::<u16>(&path).unwrap().0, [5]);
        assert!(read::<f32>(&path).is_err(), "the element type is checked");
    }
}
