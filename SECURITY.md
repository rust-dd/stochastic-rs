# Security policy

## Supported versions

Security fixes go to the latest release on crates.io and PyPI. During the 3.0 release-candidate series, use the newest `3.0.0-rc.N` release in Rust or `3.0.0rcN` in Python. After 3.0.0, fixes go to the latest 3.x release.

## Reporting a vulnerability

[Report a vulnerability privately through GitHub](https://github.com/rust-dd/stochastic-rs/security/advisories/new). Please keep the details out of public issues.

Include the affected crate or Python package, version, a minimal reproduction and the impact you observed. We acknowledge reports within a week, coordinate the fix and disclosure, and credit you in the advisory unless you ask otherwise.

## Scope

The library crates, Python wheels and build and release workflows are in scope. This includes memory-safety and supply-chain issues in the experimental `stochastic-rs-ai` crate and GPU backends. For numerical accuracy issues with no security impact, use the [public issue tracker](https://github.com/rust-dd/stochastic-rs/issues).
