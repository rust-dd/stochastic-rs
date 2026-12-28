---
name: release-checklist
description: Step-by-step release workflow for stochastic-rs (rc → stable → patch). Invoke when bumping versions, cutting a tag, publishing to crates.io, or shipping wheels to PyPI.
---

# Release checklist — stochastic-rs

This SKILL formalises the release workflow used to ship rc.0 → rc.1 →
rc.2 → stable. Follow it whenever the user asks to "cut a release", "bump
to vX.Y.Z", "tag stable", "publish wheels", or similar.

Prepare the release in a branch. Confirm publication before pushing the signed
tag and creating the GitHub release. Publishing a release, including a prerelease,
triggers the Zenodo archive, PyPI workflow and billed CUDA job. The Rust packages
are published separately in stage 6.

## Stage 1 — pre-flight checks

Run from the workspace root of the candidate checkout.

```bash
# 1.1 Working tree clean?
git status --porcelain     # must be empty (no uncommitted, no untracked)
git log -1 --oneline       # capture the HEAD commit for the release notes

# 1.2 Tests + clippy + features matrix
cargo test --workspace --exclude stochastic-rs-py --no-fail-fast
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings   # the §4.1 feature-flag traps; the Metal artifact must be fresh
cargo check --workspace --no-default-features                # baseline build still works
```

If any of those fail, **stop**. Do not bump versions on a broken HEAD —
the rc.1 → rc.2 cycle exists exactly because we caught issues post-bump
and had to revert.

The `stochastic-rs-py` crate is excluded from `cargo test`: it has no Rust
tests, its pytest suite runs in the `python_smoke` job, and its wheels are
built and smoke-tested in stage 7.

### When updating Basin

Compare the parent and candidate with the same Rust toolchain, target,
features and build profile. Keep the two lockfiles and run in both checkouts:

```bash
cargo test --locked --release -p stochastic-rs-quant --lib \
  calibration::least_squares::tests::two_pivoted_qr_fits_keep_their_iteration_and_evaluation_counts -- --exact
cargo test --locked --release -p stochastic-rs-quant --lib vol_surface::sabr_smile::tests
cargo test --locked --release -p stochastic-rs --test it lm_calibration:: -- --nocapture
cargo bench --locked -p stochastic-rs --bench calibration --no-run
```

The SABR benchmark exercises `SabrCalibrator`. Check the seeded smile
search separately because `SabrSmileCalibrator` builds on Basin's local
solver. Apply seed changes on top of the updated adapter and compare at the
same seed first. Rough Heston uses the shared `minimize_in_box` solver.

Check that the first command ran one test. Compare the iteration and evaluation
counts, convergence flags and RMSEs. For changed stats solvers, also compare
the fitted likelihoods and stopping reasons on the same inputs. If a trajectory
moves, explain the cause, record both results under `Numerical changes` in
`website/content/docs/migration.mdx` and review the new expectation before changing a pin.

Time the two built `calibration` executables in parent, candidate, candidate,
parent order. Run each with `--bench --noplot` and a distinct `CRITERION_HOME`.
For each case report the two means per version, their average and the relative
change. Repeat noisy results before drawing conclusions. Keep the numerical
comparison and the timing table with the dependency PR.

## Stage 2 — version bumps (10 crates)

The workspace has 10 crates that all share a version number. Bump them
together:

```
stochastic-rs                  (umbrella, Cargo.toml workspace.package + dependencies)
stochastic-rs-core
stochastic-rs-distributions
stochastic-rs-stochastic
stochastic-rs-copulas
stochastic-rs-stats
stochastic-rs-quant
stochastic-rs-ai
stochastic-rs-metal-kernels    (publish = false)
stochastic-rs-py               (publish = false)
```

**One-pass approach** (preferred): edit `Cargo.toml` `[workspace.package]`
`version = "X.Y.Z"`, then in `[workspace.dependencies]` pin every
`stochastic-rs-*` line exactly, `version = "=X.Y.Z"` (the user's ruling,
2026-11-21): a caret requirement on an rc also matches the next rc, so a
fresh resolve of an older release would mix sub-crate versions. Sub-crates
inherit the workspace-package version via `version.workspace = true`
already, so this is the only file that needs editing for version itself.

Cross-checks after editing:

```bash
# 2.1 No leftover old-version literals: the READMEs, the website and CITATION.cff carry them too;
#     every hit left must be history
git grep -n -F "<previous version>" -- . ':!Cargo.lock'
# Also check the Python spelling, e.g. 3.0.0rc7, in installation examples.

# 2.2 Workspace re-resolves
cargo metadata --no-deps --format-version=1 | jq '.packages[] | {name, version}' | grep stochastic-rs

# 2.3 After the bump, `cargo update --workspace` rewrites the 10 workspace versions in the
#     committed Cargo.lock; commit it with the bump, or the umbrella `cargo publish` aborts
cargo update --workspace
git add Cargo.lock

# 2.4 Follow stochastic-rs-metal-kernels/README.md to set up the pinned compiler.
# Every root manifest edit invalidates the Metal inputs.
env -u METAL_OXIDE_ARTIFACTS cargo build --locked -p stochastic-rs-stochastic --features metal
METAL_OXIDE_ARTIFACTS=locked cargo check --locked -p stochastic-rs-stochastic --features metal,accelerate
git add stochastic-rs-stochastic/metal/src/device/metal.rs/bindings-fast
```

Run the hardware checks on the final candidate. Confirm actual GPU execution
and compare the saved Euler and FFT references on the same hardware.
A separate pre-release T4 check uses `gh workflow run cuda.yml --ref <branch>`
and requires approval for the billed run. Check the commit SHA before dispatch.

## Stage 3 — Migration notes and metadata

Update `website/content/docs/migration.mdx` with breaking changes, replacement
calls and any references users must regenerate. Link to it from the GitHub
release notes. Include a `Numerical changes` section with concrete before/after
results for significant changes to fitted values, sample paths or stopping rules.

Review the new types reported by `.github/scripts/public_structs.py`. Classify them
in `.github/scripts/struct_roles.txt` and record any commitments to public fields
in `website/content/docs/stability.mdx`.

Set `version` and `date-released` in `CITATION.cff` to the release version and
actual release date. Keep the concept DOI and remove the previous version DOI.
Add the new version DOI only once Zenodo has minted it.

Use `Development Status :: 4 - Beta` for release candidates and
`Development Status :: 5 - Production/Stable` for stable releases in `pyproject.toml`.
Use the Cargo spelling in Rust examples and the PyPI spelling in Python examples.

## Stage 4 — local publish dry run

```bash
# 4.1 Package and verify the published crates together, in dependency order (core → distributions
# → copulas → stochastic → stats → quant → ai → umbrella), against a local registry of the siblings.
cargo publish --workspace --dry-run --locked
# 4.2 The umbrella carries an `include` allow-list: its package is the sources, examples, README,
#     LICENSE and the KaTeX header, about twenty files and no benches
cargo package -p stochastic-rs --list --locked | wc -l
# 4.3 The stochastic package ships the prebuilt metallib
cargo package -p stochastic-rs-stochastic --list --locked | grep metallib
```

`./publish.sh --dry-run` runs the same workspace dry run after its gate. CI's
`hygiene.yml` runs `cargo publish --workspace --dry-run` on every pull request too.

`publish.sh` (stage 6) runs its **own** fmt + clippy (default-off and all-features) + test gate before
publishing anything, so stage 1 and stage 6 overlap deliberately.
Its other flags: `--allow-dirty` (publish with uncommitted changes) and
`--skip-gate` (bypass the fmt/clippy/test gate — not recommended). It
skips `stochastic-rs-py` entirely (`publish = false`; it is a
maturin-built cdylib for PyPI, not a crates.io crate), and it skips any
crate already published at the current local version, so it is safe to
re-run after a partial failure.

If a dry-run fails, fix and restart from stage 1. Common causes:
- A new `path = "../foo"` dependency was added without a matching
  `version = "X.Y.Z"` (crates.io rejects path-only deps).
- A `[features]` block accidentally references a stripped-by-publish
  member.

Before pushing the tag, run `gh workflow run pypi.yml --ref <branch> -f publish=false`.
Verify eight installed wheels, the QuantLib comparisons and the build from the
unpacked source archive. The upload job must be skipped.

Build the source archive with Python 3.12 and the project's Maturin requirement.

```bash
python stochastic-rs-py/scripts/build_sdist.py dist
```

The script prunes the lockfile for the smaller Python workspace and rejects new
dependency pins. Build with `--locked` from a fresh extraction outside the checkout.
Only the original eight wheels and the verified source archive go to PyPI.

## Stage 5 — sign and push the tag

Confirm publication and verify that the tested commit is on main. The tag must
match the workspace version, including any prerelease suffix.

```bash
git status --porcelain
tag="v$(cargo metadata --locked --no-deps --format-version 1 | jq -r '.packages[] | select(.name == "stochastic-rs") | .version')"
git tag -s "$tag" -m "stochastic-rs $tag"
git push origin "$tag"
```

## Stage 5.5 — GitHub release and Zenodo DOI

`gh release create vX.Y.Z` is what mints the DOI: the repo carries a Zenodo
webhook on `release` events, so every release is archived automatically.
Zenodo never backfills — a release created before the webhook existed has no
DOI and cannot get one retroactively.

`.zenodo.json` at the repo root controls the record's title, abstract,
keywords and ORCID. Without it Zenodo names the record
`rust-dd/stochastic-rs: vX.Y.Z` with an empty description, so keep it in the
tree at tag time.

```bash
case "$tag" in
  *-*) kind=--prerelease ;;
  *) kind=--latest ;;
esac
gh release create "$tag" --verify-tag "$kind" --title "$tag" --notes-file notes.md

# Allow time for DataCite to index the new Zenodo record.
curl -fsS 'https://api.datacite.org/dois?query=relatedIdentifiers.relatedIdentifier:10.5281%2Fzenodo.21553307&page%5Bsize%5D=70' \
  | jq -r --arg tag "$tag" '.data[] | select(.attributes.version == $tag) | .id'
```

- **Concept DOI** (`10.5281/zenodo.21553307`) always resolves to the newest
  version. The README badge uses it, so it never needs touching.
- **Version DOI** changes every release. After verifying the tag in the Zenodo record, add
  its DOI as a second `identifiers:` entry in `CITATION.cff`.

## Stage 6 — publish to crates.io

**This stage is irreversible.** Only run it after the user confirms.

```bash
./publish.sh                  # without --dry-run; same dependency order
```

The script publishes one sub-crate at a time. There is **no manual
sleep** between crates — cargo ≥ 1.66 waits for the registry index to
sync after each publish on its own. If a sub-crate fails mid-flight,
fix the cause and simply re-run `./publish.sh`: already-published
versions are detected and skipped, so a resume needs no version
surgery.

`cargo publish --workspace` does it in one command and verifies all
eight crates before the first upload; a resume after a failed upload
needs `--exclude` for the crates already published.

## Stage 7 — build & publish PyPI wheels

**This stage is automatic.** `.github/workflows/pypi.yml` (there is no
`release.yml`) is triggered by `release: published` — that is, by
stage 5.5's `gh release create`, **not** by the tag push — and also by
`workflow_dispatch` for a manual re-run. It builds the Linux, macOS,
Windows and sdist legs and then publishes them itself:

```yaml
- uses: PyO3/maturin-action@v1
  with:
    command: upload
    args: --non-interactive --skip-existing dist/*
```

So there is no `twine`, no TestPyPI hop, and nothing to run locally.
Each platform builds a stable ABI wheel with `pyo3/abi3-py311` and a separate native CPython 3.14t wheel. The Linux jobs use native x86-64 and ARM runners. Each wheel is installed and imported on its matching interpreter before publication. The linear algebra stack uses pure Rust through `faer`. Note that
`stochastic-rs-py` has no `python` feature: it enables the library crates'
internal `python` features itself, and maturin (>= 1.12.1) sets
`PYO3_BUILD_EXTENSION_MODULE` for its cargo call.

A local wheel for debugging one platform, from the repo root as CI does
(the root `pyproject.toml` carries `manifest-path`, `module-name` and
`license-files`):

```bash
maturin build --release --locked --strip --features pyo3/abi3-py311 -i python3.11
maturin build --release --locked --strip -i python3.14t
python stochastic-rs-py/scripts/check_wheel.py target/wheels --both
```

**Platform coverage is settled — do not re-add Intel macOS.** The macOS
matrix has a single `macos-15` runner (aarch64; GitHub stopped serving `macos-14` in 2026-11) and that is deliberate:
Intel-Mac wheels were dropped at v3.0.0-beta.2 (user decision,
2026-08-28). GitHub has retired the `macos-13` runner, so adding that
leg back does not fail — it **queues forever with no runner assigned**
(observed: 14 hours), and because `publish` needs every build job, one
stuck leg blocks the whole PyPI release. If Intel support is ever
revisited, it needs a cross-compilation lane, not a `macos-13` entry.

## Stage 8 — post-release housekeeping

```bash
# 8.1 Bump main to next-dev version (open the next rc / patch cycle)
# (manual edit Cargo.toml workspace.package.version → "X.Y.Z+1-dev" or "X.Y+1.0-dev")
cargo update --workspace && git add Cargo.lock   # then 2.4: the Metal artifact is stale again

# 8.2 Verify docs.rs picked up the build (auto-triggered on crates.io publish)
open https://docs.rs/stochastic-rs/X.Y.Z/

# 8.3 Update any open issue / PR references to the new version
gh issue list --state open --label "v$(MAJOR.MINOR)"

# 8.4 Update CLAUDE.md / per-crate CLAUDE.md notes if the surface changed.
```

## Anti-patterns (do not do)

- **Do not** publish a single sub-crate "to test" without running the
  workspace-wide test/clippy gate. Sub-crates depend on each other; a
  partially-published version will leave users with a broken graph.
- **Do not** force-push `main` after a tag is published. The tag points
  at a specific commit; rewriting the branch breaks reproducibility.
- **Do not** skip the all-features clippy of stage 1.2. The audit §4.1 trap
  (a feature-gated symbol whose dispatch type didn't compile) escaped
  rc.0 because nothing in the test suite forced the all-features path.
- **Do not** bump `stochastic-rs-py` ahead of the workspace. PyPI
  versions must match crates.io versions exactly so users tracking one
  ecosystem can predict the other.

## Related SKILLs

- `feature-flag-management` — for ensuring the all-features build stays
  clean (mandatory pre-bump check).
- `python-bindings` — for the per-class registration steps that need to
  be in place before stage 7 can succeed.
- `bench-writing` — note there is no tracked bench baseline and no
  bench CI job; benchmarking is not a gate in this checklist.

## Reference: the v2.0.0 cycle (2026-05)

The shape that produced v2.0.0 was rc.0 → rc.1 → rc.2 → stable, each rc
closing a numbered audit's findings, with a multi-day soak before the
stable cut. The audit documents those rcs closed are **no longer in the
tree** — do not follow links to `docs/V2_RELEASE_AUDIT_*.md` or
`docs/QUANT_AUDIT_*.md`; they were removed. `docs/` today holds the
wave ledgers (`A1*_WAVE_LEDGER.md`, `A2_WAVE_LEDGER.md`,
`DETERMINISTIC_PARALLELISM_LEDGER.md`, …) and
`docs/VALIDATION_COVERAGE_AUDIT_2026_08_12.md`.

Read the version from the root `Cargo.toml` (`[workspace.package] version`) before
assuming which cut comes next.

Each stage is triggered by the user; do not autonomously start a
release without explicit confirmation. Note the standing preference: an
explicit "cut X.Y.Z" authorises the whole tag → push → `gh release`
flow, so do not re-confirm at every step.
