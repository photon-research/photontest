//! Indicator and cross-symbol columns kept between runs in one process (research batches: many variants of one
//! script on one data set). An entry is one symbol's column of one reusable node (`Program::reusable`), keyed by
//! the node's structural key and the run's data key (a fingerprint of every input `run_backtest` receives that a
//! formula can read). Only one data key is held: a run on other data clears the store. The size is capped by
//! `PHOTON_RUST_CACHE_GB` (default 3; 0 turns reuse off). `PHOTON_RUST_CACHE_CHECK=1` recomputes every reused
//! column and fails the run on a change in values or missing rows (tests).
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct Store {
    data: u128,
    bytes: usize,
    columns: HashMap<(u128, usize), Arc<[f64]>>,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

fn store() -> std::sync::MutexGuard<'static, Option<Store>> {
    STORE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cap_bytes() -> usize {
    let gb = std::env::var("PHOTON_RUST_CACHE_GB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(3.0);
    if gb.is_finite() && gb > 0.0 { (gb * 1e9) as usize } else { 0 }
}

/// Recompute every reused column and compare (tests).
pub fn check() -> bool {
    std::env::var_os("PHOTON_RUST_CACHE_CHECK").is_some_and(|v| v != "0" && !v.is_empty())
}

/// Start a run on the data that `key` fingerprints: returns the key to use, or None when reuse is off (then `key`
/// is never computed). Other data's entries are dropped.
pub fn begin(key: impl FnOnce() -> u128) -> Option<u128> {
    if cap_bytes() == 0 {
        *store() = None;
        return None;
    }
    let key = key();
    let mut guard = store();
    if guard.as_ref().is_none_or(|s| s.data != key) {
        *guard = Some(Store { data: key, bytes: 0, columns: HashMap::new() });
    }
    Some(key)
}

pub fn get(data: u128, node: u128, symbol: usize) -> Option<Arc<[f64]>> {
    let guard = store();
    let s = guard.as_ref().filter(|s| s.data == data)?;
    s.columns.get(&(node, symbol)).cloned()
}

pub fn put(data: u128, node: u128, symbol: usize, column: &[f64]) {
    let size = std::mem::size_of_val(column) + 64;
    let cap = cap_bytes();
    let mut guard = store();
    let Some(s) = guard.as_mut().filter(|s| s.data == data) else { return };
    if s.bytes + size > cap || s.columns.contains_key(&(node, symbol)) { return; }
    s.bytes += size;
    s.columns.insert((node, symbol), Arc::from(column));
}

/// Different NaN encodings still mean the same row is missing. Keep the finite and shape checks:
/// even a small price difference can cross an order boundary.
pub fn verify(node: u128, symbol: usize, cached: &[f64], fresh: &[f64]) -> Result<(), String> {
    if cached.len() == fresh.len()
        && cached.iter().zip(fresh).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
    {
        return Ok(());
    }
    Err(format!("reused column differs from its recomputation (node key {node:032x}, symbol {symbol})"))
}

pub fn clear() {
    *store() = None;
}

/// (data key or 0, entries, bytes): for tests and diagnostics.
pub fn stats() -> (u128, usize, usize) {
    store().as_ref().map_or((0, 0, 0), |s| (s.data, s.columns.len(), s.bytes))
}

#[cfg(test)]
mod tests {
    use super::verify;

    #[test]
    fn reuse_check_accepts_different_nan_representations() {
        assert!(verify(0, 0, &[10.0, f64::NAN], &[10.0, -f64::NAN]).is_ok());
    }

    #[test]
    fn reuse_check_rejects_changed_finite_values_or_missingness() {
        assert!(verify(0, 0, &[10.0], &[10.0_f64.next_up()]).is_err());
        assert!(verify(0, 0, &[10.0], &[f64::NAN]).is_err());
        assert!(verify(0, 0, &[10.0], &[]).is_err());
    }
}
