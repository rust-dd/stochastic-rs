import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const kinds = {
  ai: 'ai',
  copulas: 'copula',
  distributions: 'distribution',
  quant: 'pricer',
  stats: 'estimator',
  stochastic: 'process',
} as const;

type Section = keyof typeof kinds;
type Entry = {
  python_name: string;
  kind: (typeof kinds)[Section];
  entry_kind: 'class' | 'function';
};

export const stubPath = 'stochastic-rs-py/python/stochastic_rs/__init__.pyi';

export function parseBindings(stub: string): Entry[] {
  const names = new Set<string>();
  const sections = new Set<string>();
  const rows: Entry[] = [];
  let section: Section | undefined;

  for (const line of stub.split(/\r?\n/)) {
    const header = /^# Bindings: (\w+)\s*$/.exec(line);
    if (header) {
      if (!Object.hasOwn(kinds, header[1])) throw new Error(`Unknown binding group: ${header[1]}`);
      section = header[1] as Section;
      continue;
    }
    // Methods are indented. Only public, top-level declarations belong to the module.
    const declaration = /^(class|def)\s+([A-Za-z]\w*)\b/.exec(line);
    if (!declaration) continue;
    const [, type, name] = declaration;
    if (!section) throw new Error(`${name} has no binding group`);
    if (names.has(name)) throw new Error(`Duplicate binding: ${name}`);
    names.add(name);
    sections.add(section);
    rows.push({
      python_name: name,
      kind: kinds[section],
      entry_kind: type === 'class' ? 'class' : 'function',
    });
  }
  for (const group of Object.keys(kinds)) {
    if (!sections.has(group)) throw new Error(`Missing bindings for ${group} in ${stubPath}`);
  }
  return rows;
}

export function pythonBindings() {
  const stub = readFileSync(join(process.cwd(), '..', stubPath), 'utf8');
  return parseBindings(stub);
}
