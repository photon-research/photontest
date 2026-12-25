# photon-rust-core

The fast Rust backtest core for [PhotonTest](https://github.com/photon-research/photontest).
PhotonTest finds it on its own and runs backtests on it; without it, PhotonTest falls back to its
slower Python engine.

```bash
pip install "photontest[data]" photon-rust-core   # Python 3.10 or newer
photontest doctor                                 # the "rust core" line should say OK
```

Wheels are built for Linux x86-64 and ARM64 (glibc 2.17 or newer) and work on Python 3.10 and newer.
On other systems pip builds it from source, which needs a [Rust toolchain](https://rustup.rs/).

MIT licensed. Source: the `rust_core` folder of the PhotonTest repository.
