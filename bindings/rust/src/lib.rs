//! Safe bindings to TieredQ's native vector quantization codec.
//!
//! Vectors and queries are row-major `f32` slices. Codes are contiguous fixed-width
//! byte rows. Models use TieredQ's native serialized format.

use std::ffi::{c_char, c_void, CStr};
use std::fmt;
use std::ptr::{self, NonNull};

extern "C" {
    fn tq_error() -> *const c_char;
    fn tq_train(
        rows: *const f32,
        count: usize,
        dim: u32,
        bits: u32,
        seed: u64,
        out: *mut *mut c_void,
    ) -> i32;
    fn tq_load(data: *const u8, size: usize, out: *mut *mut c_void) -> i32;
    fn tq_free(p: *mut c_void);
    fn tq_save(p: *mut c_void, out: *mut *mut c_void) -> i32;
    fn tq_blob_len(p: *mut c_void) -> usize;
    fn tq_blob_data(p: *mut c_void) -> *const u8;
    fn tq_blob_free(p: *mut c_void);
    fn tq_dim(p: *mut c_void) -> usize;
    fn tq_width(p: *mut c_void) -> usize;
    fn tq_encode(p: *mut c_void, rows: *const f32, count: usize, out: *mut u8) -> i32;
    fn tq_decode(p: *mut c_void, codes: *const u8, count: usize, out: *mut f32) -> i32;
    fn tq_score(
        p: *mut c_void,
        queries: *const f32,
        nq: usize,
        dim: usize,
        codes: *const u8,
        count: usize,
        out: *mut f32,
    ) -> i32;
}

/// An error from the native codec or an invalid input shape.
#[derive(Debug)]
pub struct Error(String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for Error {}

fn check(result: i32) -> Result<(), Error> {
    if result == 0 {
        return Ok(());
    }
    let error = unsafe { CStr::from_ptr(tq_error()) }
        .to_string_lossy()
        .into_owned();
    Err(Error(error))
}

fn row_count(len: usize, width: usize) -> Result<usize, Error> {
    if width == 0 || !len.is_multiple_of(width) {
        return Err(Error("slice length is not a multiple of row width".into()));
    }
    Ok(len / width)
}

/// A trained inner-product TieredQ codec.
///
/// This owns native state and is deliberately not `Send` or `Sync`. Load a model
/// independently on each thread when concurrent calls are needed.
pub struct Codec(NonNull<c_void>);

impl Drop for Codec {
    fn drop(&mut self) {
        unsafe { tq_free(self.0.as_ptr()) }
    }
}

impl Codec {
    /// Train from row-major vectors with a total per-vector code budget in bits.
    /// Up to 256 centroids are used, with at least two training rows per centroid.
    pub fn train(rows: &[f32], dimensions: u32, code_bits: u32, seed: u64) -> Result<Self, Error> {
        let count = row_count(rows.len(), dimensions as usize)?;
        let mut p = ptr::null_mut();
        check(unsafe { tq_train(rows.as_ptr(), count, dimensions, code_bits, seed, &mut p) })?;
        Ok(Self(
            NonNull::new(p).ok_or_else(|| Error("null codec".into()))?,
        ))
    }

    /// Restore a model produced by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut p = ptr::null_mut();
        check(unsafe { tq_load(bytes.as_ptr(), bytes.len(), &mut p) })?;
        Ok(Self(
            NonNull::new(p).ok_or_else(|| Error("null codec".into()))?,
        ))
    }

    /// Serialize the trained model independently of its encoded vectors.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Error> {
        let mut p = ptr::null_mut();
        check(unsafe { tq_save(self.0.as_ptr(), &mut p) })?;
        let bytes = unsafe { std::slice::from_raw_parts(tq_blob_data(p), tq_blob_len(p)) }.to_vec();
        unsafe { tq_blob_free(p) };
        Ok(bytes)
    }

    /// Number of floats in an input vector.
    pub fn dimensions(&self) -> usize {
        unsafe { tq_dim(self.0.as_ptr()) }
    }

    /// Bytes per encoded vector, including metadata.
    pub fn bytes_per_vector(&self) -> usize {
        unsafe { tq_width(self.0.as_ptr()) }
    }

    /// Encode row-major vectors as contiguous fixed-width codes.
    pub fn encode(&self, rows: &[f32]) -> Result<Vec<u8>, Error> {
        let count = row_count(rows.len(), self.dimensions())?;
        let len = count
            .checked_mul(self.bytes_per_vector())
            .ok_or_else(|| Error("size overflow".into()))?;
        let mut out = vec![0; len];
        check(unsafe { tq_encode(self.0.as_ptr(), rows.as_ptr(), count, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Reconstruct row-major vectors from contiguous fixed-width codes.
    pub fn decode(&self, codes: &[u8]) -> Result<Vec<f32>, Error> {
        let count = row_count(codes.len(), self.bytes_per_vector())?;
        let len = count
            .checked_mul(self.dimensions())
            .ok_or_else(|| Error("size overflow".into()))?;
        let mut out = vec![0.0; len];
        check(unsafe { tq_decode(self.0.as_ptr(), codes.as_ptr(), count, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Score all codes against each query, in query-major order.
    pub fn score(&self, queries: &[f32], codes: &[u8]) -> Result<Vec<f32>, Error> {
        let nq = row_count(queries.len(), self.dimensions())?;
        let count = row_count(codes.len(), self.bytes_per_vector())?;
        let len = nq
            .checked_mul(count)
            .ok_or_else(|| Error("size overflow".into()))?;
        let mut out = vec![0.0; len];
        check(unsafe {
            tq_score(
                self.0.as_ptr(),
                queries.as_ptr(),
                nq,
                self.dimensions(),
                codes.as_ptr(),
                count,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_reject_bad_inputs() {
        let rows: Vec<f32> = (0..256).map(|i| (i as f32 * 0.21).sin()).collect();
        let codec = Codec::train(&rows, 8, 32, 7).unwrap();
        let codes = codec.encode(&rows).unwrap();
        let restored = Codec::from_bytes(&codec.to_bytes().unwrap()).unwrap();
        assert_eq!(restored.dimensions(), 8);
        assert_eq!(restored.encode(&rows).unwrap(), codes);
        assert_eq!(
            restored.decode(&codes).unwrap(),
            codec.decode(&codes).unwrap()
        );
        assert_eq!(
            restored.score(&rows, &codes).unwrap(),
            codec.score(&rows, &codes).unwrap()
        );
        assert!(codec.encode(&rows[..3]).is_err());
        assert!(codec.decode(&codes[..1]).is_err());
        assert!(Codec::from_bytes(&[1, 2, 3]).is_err());
        assert!(Codec::train(&rows, 0, 1, 1).is_err());
    }
}
