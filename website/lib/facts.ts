import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pythonBindings } from './python-parity';

function workspaceVersion(): string {
  const manifest = readFileSync(join(process.cwd(), '..', 'Cargo.toml'), 'utf8');
  const version = manifest.match(/\[workspace\.package\][^[]*?\nversion\s*=\s*"([^"]+)"/)?.[1];
  if (!version) throw new Error('no [workspace.package] version in the root Cargo.toml');
  return version;
}

/**
 * The headline numbers every surface outside the MDX reads, so a count cannot drift between
 * them; re-derive each from the source it names when a release adds a type.
 */
export const FACTS = {
  /** `[workspace.package] version` in the root `Cargo.toml`, read at build time. */
  version: workspaceVersion(),
  /** One guard per process in `stochastic-rs-stochastic/tests/it/reproducibility_all_processes`. */
  processes: 131,
  /** `EulerSpec` has 94 direct families, plus 30 in `HestonSpec` and 11 in `VolatilitySpec`. */
  deviceFamilies: 135,
  /** `Fgn` and `Fbs` use dedicated pipelines. */
  processesOnEngine: 129,
  /** Public `Simd*` types implementing `SimdDistribution`, excluding the sealing doctest. */
  distributions: 35,
  /** 15 bivariate + 6 multivariate `BivariateExt` / `MultivariateExt` implementors. */
  copulas: 21,
  /** Sixteen `Calibrator` implementations in `calibration` plus `vol_surface::SabrSmileCalibrator`. */
  calibrators: 17,
  /** Public module entries shipped in the default wheel. */
  pythonEntries: pythonBindings().filter((row) => row.kind !== 'ai').length,
  /** Lower bound from explicit `#[test]` functions across the Rust workspace. */
  testsFloor: 5000,
} as const;

export const INSTALL = {
  rust: `cargo add stochastic-rs@=${FACTS.version}`,
  python: `python -m pip install stochastic-rs==${FACTS.version.replace('-rc.', 'rc')}`,
} as const;

/** The process count rounded down to ten, for prose that should stay true between releases. */
export const PROCESSES_ROUNDED = `${Math.floor(FACTS.processes / 10) * 10}+`;
