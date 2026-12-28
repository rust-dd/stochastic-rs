import { defineConfig } from 'fumadocs-mdx/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { remarkGitLastModified } from './lib/git-last-modified';
import { remarkRustExample } from './lib/remark-rust-example';

export default defineConfig({
  mdxOptions: {
    remarkPlugins: [remarkMath, remarkRustExample, remarkGitLastModified],
    rehypePlugins: (v) => [rehypeKatex, ...v],
  },
});
