#!/usr/bin/env bun
// This stub is generated from the native module and checked for freshness by the Python gate.
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pythonBindings, stubPath } from '../lib/python-parity';

const rows = pythonBindings();
const out = {
  source: stubPath,
  count: rows.length,
  classes: rows.filter((row) => row.entry_kind === 'class').length,
  functions: rows.filter((row) => row.entry_kind === 'function').length,
  rows,
};
const destination = join(import.meta.dir, '..', 'public', 'python-parity.json');
writeFileSync(destination, JSON.stringify(out, null, 2) + '\n');
console.log(`✔ wrote ${out.count} public bindings (${out.classes} classes + ${out.functions} functions)`);
