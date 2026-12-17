//! Performance diagnostics on stderr, off unless asked: PHOTON_RUST_PROFILE=1 prints the CPU seconds of each core
//! stage (all threads), PHOTON_RUST_PROFILE=nodes also the exclusive thread CPU of each formula kind.
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

static TABLE: Mutex<Option<HashMap<String, (f64, u64)>>> = Mutex::new(None);
thread_local! { static CHILD: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) }; }

#[cfg(target_os = "linux")]
#[repr(C)]
struct Timespec { sec: i64, nsec: i64 }
#[cfg(target_os = "linux")]
extern "C" { fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32; }

#[cfg(target_os = "linux")]
fn cpu_clock(id: i32) -> f64 {
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: valid pointer; ids 2 and 3 are CLOCK_PROCESS_CPUTIME_ID and CLOCK_THREAD_CPUTIME_ID on Linux.
    unsafe { clock_gettime(id, &mut ts); }
    ts.sec as f64 + ts.nsec as f64 * 1e-9
}

/// Elsewhere (Windows has no clock_gettime; macOS numbers its clocks differently) the profile reports wall time.
#[cfg(not(target_os = "linux"))]
fn cpu_clock(_id: i32) -> f64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// This thread's CPU seconds (CLOCK_THREAD_CPUTIME_ID); wall time misleads on a loaded machine.
pub fn thread_cpu() -> f64 { cpu_clock(3) }

/// The process's CPU seconds, all threads.
pub fn process_cpu() -> f64 { cpu_clock(2) }

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PHOTON_RUST_PROFILE").is_some())
}
pub fn nodes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PHOTON_RUST_PROFILE").is_ok_and(|v| v == "nodes"))
}
pub fn enter() { CHILD.with(|c| c.borrow_mut().push(0.0)); }
pub fn leave(name: String, elapsed: f64) {
    let child = CHILD.with(|c| { let mut c = c.borrow_mut(); let child = c.pop().unwrap_or(0.0);
        if let Some(parent) = c.last_mut() { *parent += elapsed; } child });
    let mut t = TABLE.lock().unwrap();
    let e = t.get_or_insert_with(HashMap::new).entry(name).or_insert((0.0, 0));
    e.0 += elapsed - child; e.1 += 1;
}
pub fn add(name: &str, elapsed: f64) {
    let mut t = TABLE.lock().unwrap();
    let e = t.get_or_insert_with(HashMap::new).entry(name.to_string()).or_insert((0.0, 0));
    e.0 += elapsed; e.1 += 1;
}
pub fn dump() {
    if !on() { return; }
    let mut t = TABLE.lock().unwrap();
    let Some(map) = t.take() else { return };
    let mut rows: Vec<_> = map.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
    let total: f64 = rows.iter().map(|r| r.1.0).sum();
    eprintln!("rust profile: node compute total {total:.2}s cpu");
    for (name, (secs, n)) in rows.iter().take(40) { eprintln!("  {secs:8.2}s {n:9} {name}"); }
}
