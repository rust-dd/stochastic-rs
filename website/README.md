# stochastic-rs documentation site

Fumadocs + Next.js + MDX. Deployed to Vercel.

## Prerequisites

- [Bun](https://bun.sh) ≥ 1.3 (this project uses Bun, not pnpm/npm)
- Node 22.15+ on the 22.x line, or Node 24+ for Next.js, Fumadocs MDX and ESLint

## Develop

```bash
cd website
bun install --frozen-lockfile
bun run dev          # http://localhost:3000
```

## Production build

```bash
bun run build        # compile the MDX and render static pages
bun run audit:build  # check rendered page links, heading anchors and KaTeX errors
bun run start        # serve the production build locally
```

## Lint / audit

```bash
bun run typecheck    # tsc --noEmit
bun run lint         # run ESLint
bun run lint:mdx     # frontmatter and example tabs
bun run audit        # frontmatter, sidebar, comparison counts and Rust example files
bun run python:parity   # rebuild public/python-parity.json from the checked Python stub
bun test ./scripts/*.test.ts  # check example layout and parity parsing
```

## Layout

```
website/
├── app/                   # Next App Router (RSC)
│   ├── (home)/            # landing page route group
│   ├── docs/              # /docs/* (Fumadocs pages)
│   ├── api/search/        # search route handler
│   ├── layout.tsx         # root provider
│   ├── layout.config.tsx  # nav links, repo URL
│   └── global.css         # Tailwind v4 + KaTeX CSS
├── content/docs/          # MDX content (the docs themselves)
├── components/            # figures, paper references and page actions
├── lib/remark-rust-example.ts  # inline Rust tests into pages and Markdown
├── lib/source.ts          # Fumadocs source loader
├── scripts/               # docs-audit, lint-mdx, python-parity
├── source.config.ts       # Fumadocs MDX config (KaTeX wired here)
├── next.config.mjs
└── tsconfig.json
```

## Adding a page

Add the MDX page to its directory’s `meta.json`. See the [writing guide](../.claude/skills/docs-writing/SKILL.md) for templates and examples. Run `bun run audit` before the build and `bun run audit:build` afterwards.

From the repository root, run `cargo test --locked --test it doctest_` for the default Rust examples. In a Python environment with the wheel and pytest installed, run `python -m pytest stochastic-rs-py/tests/test_website_examples.py`. Optional AI and CUDA examples need a build with the corresponding feature.

## Deployment

On Vercel, use the Next.js preset with `website/` as the root directory. Install with `bun install --frozen-lockfile` and build with `bun run build`. The build reads the workspace manifest and example files from the parent directory.
