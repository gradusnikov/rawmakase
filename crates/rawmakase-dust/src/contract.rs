//! A dust model pack: a folder with the ONNX model and `dust-model.json`, its
//! manifest. The manifest pins the model file by size and SHA-256 and says what
//! the network takes and answers, so a pack trained on another contract is refused
//! rather than run on inputs it never saw.
//!
//! The contracts this crate implements:
//!
//! - [`PREPROCESSING`] version 1 (`scanner-intensity-transmission`): one-channel
//!   scanner intensity ([`crate::intensity::from_samples`]), `[N, 1, H, W]`.
//! - [`PREPROCESSING_RGB`] version 1 (`scanner-rgb-transmission`): three-channel
//!   linear RGB transmission ([`crate::intensity::rgb_from_samples`]), `[N, 3, H, W]`
//!   (monochrome scans replicated to `[I, I, I]`).
//!
//! Both take a negative's linear transmission, upright, full resolution, before
//! any crop, inversion or edit; the network ends in a sigmoid, so its output is
//! `[N, 1, H, W]` confidence in 0 to 1 per pixel. Tiles are [`Tiling::tile`]
//! square, mirrored past the image's edges, overlapping by [`Tiling::overlap`].
use crate::InferenceError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The manifest's file name in a pack.
pub const MANIFEST: &str = "dust-model.json";
/// The manifest format this crate reads.
pub const FORMAT: &str = "rawmakase-film-dust-pack";
pub const FORMAT_VERSION: u32 = 1;
/// The 1-channel preprocessing contract.
pub const PREPROCESSING: &str = "scanner-intensity-transmission";
pub const PREPROCESSING_VERSION: u32 = 1;
/// The 3-channel RGB preprocessing contract (monochrome scans replicated to `[I, I, I]`).
pub const PREPROCESSING_RGB: &str = "scanner-rgb-transmission";
pub const PREPROCESSING_RGB_VERSION: u32 = 1;
/// The largest tile side accepted from a manifest, and the smallest.
const MAX_TILE: usize = 2048;
const MIN_TILE: usize = 32;

/// A pack's manifest, as written by `film-dust-export`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub format: String,
    pub format_version: u32,
    /// The model's name and version, for provenance.
    pub id: String,
    pub version: String,
    pub model: ModelFile,
    pub input: Tensor,
    pub output: Tensor,
    pub preprocessing: Preprocessing,
    pub tiling: Tiling,
    /// The ONNX opset the model was exported with.
    pub opset: u32,
    /// Free-form facts about training (split, seeds, checkpoint), carried into
    /// provenance unread.
    #[serde(default)]
    pub training: serde_json::Value,
}

/// The ONNX file and its pins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    pub file: String,
    pub size_bytes: u64,
    /// Lowercase hexadecimal SHA-256 of the file.
    pub sha256: String,
}

/// A named tensor of `[N, channels, H, W]` floats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub name: String,
    pub channels: usize,
}

/// What the input is made from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preprocessing {
    /// [`PREPROCESSING`].
    pub name: String,
    pub version: u32,
}

/// How a frame is cut into tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tiling {
    /// The square tile's side, in pixels.
    pub tile: usize,
    /// How far neighbouring tiles overlap, in pixels; their answers are blended
    /// across it.
    pub overlap: usize,
}

impl Contract {
    /// Parses and checks a manifest's text.
    pub fn parse(text: &str) -> Result<Self, InferenceError> {
        let contract: Self = serde_json::from_str(text)
            .map_err(|e| InferenceError::ModelInvalid(format!("{MANIFEST} doesn't read: {e}")))?;
        contract.check()?;
        Ok(contract)
    }

    /// Refuses a contract this crate doesn't implement.
    pub fn check(&self) -> Result<(), InferenceError> {
        let invalid = |why: String| Err(InferenceError::ModelInvalid(why));
        if self.format != FORMAT || self.format_version != FORMAT_VERSION {
            return invalid(format!(
                "the pack is {} version {}, not {FORMAT} version {FORMAT_VERSION}",
                self.format, self.format_version
            ));
        }
        let expected_input_channels = match (
            self.preprocessing.name.as_str(),
            self.preprocessing.version,
        ) {
            (PREPROCESSING, PREPROCESSING_VERSION) => 1,
            (PREPROCESSING_RGB, PREPROCESSING_RGB_VERSION) => 3,
            _ => {
                return invalid(format!(
                    "the model takes {} version {}, not {PREPROCESSING} version {PREPROCESSING_VERSION} or {PREPROCESSING_RGB} version {PREPROCESSING_RGB_VERSION}",
                    self.preprocessing.name, self.preprocessing.version
                ));
            }
        };
        if self.input.channels != expected_input_channels || self.output.channels != 1 {
            return invalid(format!(
                "the model must take {expected_input_channels} channel(s) and answer one channel"
            ));
        }
        let Tiling { tile, overlap } = self.tiling;
        if !(MIN_TILE..=MAX_TILE).contains(&tile) || tile % 16 != 0 {
            return invalid(format!(
                "a tile of {tile} pixels: tiles are {MIN_TILE} to {MAX_TILE}, a multiple of 16"
            ));
        }
        if overlap * 2 >= tile {
            return invalid(format!(
                "an overlap of {overlap} pixels must be less than half the {tile}-pixel tile"
            ));
        }
        let name = Path::new(&self.model.file);
        if name.components().count() != 1 || name.file_name().is_none() {
            return invalid(format!(
                "the model file `{}` must be a bare file name",
                self.model.file
            ));
        }
        let hex = &self.model.sha256;
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return invalid("the model's SHA-256 must be 64 lowercase hexadecimal digits".into());
        }
        Ok(())
    }
}

/// A pack checked on disk: its folder, its contract, and the digest of its
/// manifest, which names the model for provenance and cache identity.
#[derive(Debug, Clone)]
pub struct Pack {
    pub dir: PathBuf,
    pub contract: Contract,
    /// Lowercase hexadecimal SHA-256 of the manifest's bytes. The manifest pins
    /// the model file's digest, so this names the model and its contract both.
    pub digest: String,
}

impl Pack {
    /// Reads the pack in `dir`: its manifest, checked, and its model file, which
    /// must have the size and SHA-256 the manifest pins. A missing pack names what
    /// is missing; nothing here asks for Python or installs anything.
    pub fn open(dir: &Path) -> Result<Self, InferenceError> {
        let manifest = dir.join(MANIFEST);
        let bytes = std::fs::read(&manifest).map_err(|e| {
            InferenceError::ModelInvalid(format!(
                "no dust model pack in {}: cannot read {MANIFEST}: {e}",
                dir.display()
            ))
        })?;
        let text = std::str::from_utf8(&bytes).map_err(|_| {
            InferenceError::ModelInvalid(format!("{} is not UTF-8", manifest.display()))
        })?;
        let contract = Contract::parse(text)?;
        let model = dir.join(&contract.model.file);
        let data = std::fs::read(&model).map_err(|e| {
            InferenceError::ModelInvalid(format!("cannot read {}: {e}", model.display()))
        })?;
        if data.len() as u64 != contract.model.size_bytes {
            return Err(InferenceError::ModelInvalid(format!(
                "{} is {} bytes, not the {} its manifest pins",
                model.display(),
                data.len(),
                contract.model.size_bytes
            )));
        }
        let actual = sha256_hex(&data);
        if actual != contract.model.sha256 {
            return Err(InferenceError::ModelInvalid(format!(
                "{} has SHA-256 {actual}, not the {} its manifest pins",
                model.display(),
                contract.model.sha256
            )));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            digest: sha256_hex(&bytes),
            contract,
        })
    }

    /// The model file's path.
    pub fn model_path(&self) -> PathBuf {
        self.dir.join(&self.contract.model.file)
    }
}

/// Lowercase hexadecimal SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(model: &[u8]) -> Contract {
        Contract {
            format: FORMAT.into(),
            format_version: FORMAT_VERSION,
            id: "test".into(),
            version: "0".into(),
            model: ModelFile {
                file: "model.onnx".into(),
                size_bytes: model.len() as u64,
                sha256: sha256_hex(model),
            },
            input: Tensor {
                name: "intensity".into(),
                channels: 1,
            },
            output: Tensor {
                name: "confidence".into(),
                channels: 1,
            },
            preprocessing: Preprocessing {
                name: PREPROCESSING.into(),
                version: PREPROCESSING_VERSION,
            },
            tiling: Tiling {
                tile: 512,
                overlap: 64,
            },
            opset: 17,
            training: serde_json::Value::Null,
        }
    }

    fn pack(dir: &Path, contract: &Contract, model: &[u8]) {
        std::fs::write(dir.join("model.onnx"), model).unwrap();
        std::fs::write(dir.join(MANIFEST), serde_json::to_string(contract).unwrap()).unwrap();
    }

    #[test]
    fn a_pinned_pack_opens_and_names_its_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let contract = manifest(b"weights");
        pack(dir.path(), &contract, b"weights");
        let opened = Pack::open(dir.path()).unwrap();
        assert_eq!(opened.contract, contract);
        let bytes = std::fs::read(dir.path().join(MANIFEST)).unwrap();
        assert_eq!(opened.digest, sha256_hex(&bytes));
    }

    #[test]
    fn a_changed_model_or_another_contract_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        pack(dir.path(), &manifest(b"weights"), b"weightz");
        assert!(matches!(
            Pack::open(dir.path()),
            Err(InferenceError::ModelInvalid(_))
        ));
        let mut other = manifest(b"weights");
        other.preprocessing.version = 2;
        assert!(other.check().is_err());
        for (tile, overlap) in [(500, 64), (512, 256), (16, 0)] {
            let mut bad = manifest(b"weights");
            bad.tiling = Tiling { tile, overlap };
            assert!(bad.check().is_err(), "{tile} {overlap}");
        }
        let mut escape = manifest(b"weights");
        escape.model.file = "../model.onnx".into();
        assert!(escape.check().is_err());
        let text = serde_json::to_string(&manifest(b"w")).unwrap();
        let unknown = text.replacen('{', r#"{"surprise": 1,"#, 1);
        assert!(Contract::parse(&unknown).is_err());
    }

    #[test]
    fn rgb_contract_is_accepted_with_three_input_channels_only() {
        let mut rgb = manifest(b"weights");
        rgb.preprocessing = Preprocessing {
            name: PREPROCESSING_RGB.into(),
            version: PREPROCESSING_RGB_VERSION,
        };
        rgb.input = Tensor {
            name: "rgb".into(),
            channels: 3,
        };
        assert!(rgb.check().is_ok());
        rgb.input.channels = 1;
        assert!(rgb.check().is_err());
        rgb.input.channels = 3;
        rgb.output.channels = 3;
        assert!(rgb.check().is_err());
    }

    #[test]
    fn a_missing_pack_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let Err(InferenceError::ModelInvalid(why)) = Pack::open(dir.path()) else {
            panic!("an empty folder opened as a pack")
        };
        assert!(why.contains("no dust model pack"), "{why}");
    }
}
