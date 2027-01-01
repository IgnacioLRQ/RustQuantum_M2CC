# RustQuantum_M2CC

A molecule-to-circuit pipeline in pure Rust: from a molecular geometry to a
qubit Hamiltonian and an ADAPT-VQE ansatz, for small molecules in the STO-3G
basis.

## Status

Early assembly. So far the repository holds the physical constants, the
maths helpers, the molecular geometry types, the STO-3G basis set and the
one- and two-electron integrals over Gaussian functions.
Modules are added one at a time, each after its code, tests and provenance
have been reviewed:

1. Classical chemistry: basis set, integrals, restricted Hartree-Fock, FCI reference
2. Qubit mapping and state-vector simulator
3. VQE and ADAPT-VQE on CPU
4. Circuit optimisation and OpenQASM 3 export
5. CEO pool and moment-based energy correction
6. Experimental CUDA backend (off by default)

## Building

```
cargo build
cargo test
```

## Licence

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Third-party notices are listed in [NOTICE](NOTICE).

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this work by you, as defined in the Apache-2.0
licence, shall be dual licensed as above, without any additional terms or
conditions.
