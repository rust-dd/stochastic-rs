import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { replaceSource } from 'fumadocs-core/mdx-plugins/stringifier';
import type { Code, Parent, RootContent } from 'mdast';
import { toMarkdown } from 'mdast-util-to-markdown';
import type { VFile } from 'vfile';

type JsxElement = Extract<RootContent, { type: 'mdxJsxFlowElement' }>;

function attribute(node: JsxElement, name: string): string | undefined {
  const found = node.attributes.find(
    (attr) => attr.type === 'mdxJsxAttribute' && attr.name === name,
  );
  return typeof found?.value === 'string' ? found.value : undefined;
}

function toCode(node: JsxElement, workspace: string): Code {
  const path = attribute(node, 'path');
  if (!path) throw new Error('<RustExample> needs a `path` attribute');

  const range = attribute(node, 'highlight');
  return {
    type: 'code',
    lang: 'rust',
    meta: range ? `title="${path}" {${range}}` : `title="${path}"`,
    value: readFileSync(join(workspace, path), 'utf8')
      .replace(/^\/\/ docs: [^\n]*\n/, '')
      .trimEnd(),
  };
}

function inline(parent: Parent, workspace: string, file: VFile) {
  parent.children.forEach((node, i) => {
    if (node.type === 'mdxJsxFlowElement' && node.name === 'RustExample') {
      const code = toCode(node, workspace);
      replaceSource(file, node, toMarkdown(code).trimEnd());
      parent.children[i] = code;
    } else if ('children' in node) {
      inline(node, workspace, file);
    }
  });
}

// Render the same Rust source in HTML and in the Markdown and search exports.
export function remarkRustExample() {
  const workspace = join(process.cwd(), '..');
  return (tree: Parent, file: VFile) => inline(tree, workspace, file);
}
