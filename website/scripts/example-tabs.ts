type Language = 'Rust' | 'Python';
type Group = { labels: string[]; active?: string; examples: Set<string>; line: number };

export function exampleErrors(source: string): string[] {
  const issues: string[] = [];
  const languages = new Set<Language>();
  const outside: string[] = [];
  let group: Group | undefined;
  let fence: string | undefined;

  function record(language: Language, line: number) {
    languages.add(language);
    if (!group) {
      outside.push(`line ${line}: place the ${language} example in language tabs`);
      return;
    }
    if (group.active !== language || !group.labels.includes(language)) {
      issues.push(`line ${line}: ${language} code belongs in its own labelled tab`);
    }
    group.examples.add(language);
  }

  for (const [index, raw] of source.split(/\r?\n/).entries()) {
    const line = raw.trim();
    const number = index + 1;
    if (fence) {
      if (line.startsWith(fence) && !line.replaceAll(fence[0], '')) fence = undefined;
      continue;
    }
    const opening = /^(`{3,}|~{3,})\s*(\w*)/.exec(line);
    if (opening) {
      fence = opening[1];
      if (opening[2] === 'rust') record('Rust', number);
      if (opening[2] === 'python') record('Python', number);
      continue;
    }
    for (const [tag] of line.matchAll(/<\/?(?:Tabs?|RustExample)\b[^>]*>/g)) {
      if (tag.startsWith('<Tabs')) {
        const labels = [...tag.matchAll(/['"](Rust|Python)['"]/g)].map((m) => m[1]);
        if (labels.length) group = { labels, examples: new Set(), line: number };
      } else if (tag.startsWith('<RustExample')) {
        record('Rust', number);
      } else if (group && tag.startsWith('<Tab ')) {
        group.active = /\bvalue\s*=\s*['"]([^'"]+)['"]/.exec(tag)?.[1];
      } else if (group && tag === '</Tab>') {
        group.active = undefined;
      } else if (group && tag === '</Tabs>') {
        if (!['Rust', 'Rust,Python'].includes(group.labels.join(','))) {
          issues.push(`line ${group.line}: list Rust first, then Python`);
        }
        for (const label of group.labels) {
          if (!group.examples.has(label)) issues.push(`line ${group.line}: empty ${label} tab`);
        }
        group = undefined;
      }
    }
  }
  if (group) issues.push(`line ${group.line}: unclosed language tabs`);
  if (languages.size === 2) issues.push(...outside);
  return issues;
}
