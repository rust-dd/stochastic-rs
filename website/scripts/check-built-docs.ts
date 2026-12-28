#!/usr/bin/env bun
import { join } from 'node:path';
import { SITE } from '../lib/site';

const app = join(import.meta.dir, '../.next/server/app');
const ids = new Map<string, Set<string>>();
const links = new Map<string, Set<string>>();
const errors = new Set<string>();

if (!(await Bun.file(join(app, 'docs.html')).exists())) {
  throw new Error('Run bun run build before checking the rendered documentation.');
}

const pages = ['/'];
const content = join(import.meta.dir, '../content');
for (const source of new Bun.Glob('docs/**/*.mdx').scanSync({ cwd: content })) {
  pages.push('/' + source.replace(/(\/index)?\.mdx$/, ''));
}

if (!pages.includes('/docs')) throw new Error('Missing documentation index.');

for (const page of pages) {
  const file = page === '/' ? 'index.html' : page.slice(1) + '.html';
  const anchors = new Set<string>();
  const targets = new Set<string>();
  ids.set(page, anchors);
  links.set(page, targets);
  new HTMLRewriter()
    .on('[id]', {
      element(el) {
        anchors.add(el.getAttribute('id')!);
      },
    })
    .on('a[href]', {
      element(el) {
        targets.add(el.getAttribute('href')!);
      },
    })
    .on('.katex-error', {
      element(el) {
        errors.add(`${page} — ${el.getAttribute('title') ?? 'invalid formula'}`);
      },
    })
    .transform(await Bun.file(join(app, file)).text());
}

for (const [page, targets] of links) {
  for (const href of targets) {
    const { origin, pathname, hash } = new URL(href, SITE.url + page);
    if (origin !== SITE.url) continue;
    const path = pathname.replace(/\.md$|\/$/, '') || '/';
    if (path !== '/' && path !== '/docs' && !path.startsWith('/docs/')) continue;
    const anchors = ids.get(path);
    if (!anchors || (hash && !anchors.has(decodeURIComponent(hash.slice(1))))) {
      errors.add(`${page} → ${href}`);
    }
  }
}

if (errors.size > 0) {
  for (const error of errors) console.error(error);
  process.exit(1);
}
console.log(`Checked internal links and formulas on ${ids.size} rendered pages.`);
