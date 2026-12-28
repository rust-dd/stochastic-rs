import { SITE } from '@/lib/site';
import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';

export const baseOptions: BaseLayoutProps = {
  nav: {
    title: (
      <>
        <span className="font-mono font-semibold">stochastic-rs</span>
      </>
    ),
  },
  links: [
    {
      text: 'Documentation',
      url: '/docs',
      active: 'nested-url',
    },
    {
      text: 'Benchmarks',
      url: '/docs/benchmarks',
    },
    {
      text: 'crates.io',
      url: SITE.crates,
      external: true,
    },
    {
      text: 'docs.rs',
      url: SITE.docsRs,
      external: true,
    },
    {
      text: 'GitHub',
      url: SITE.repository,
      external: true,
    },
  ],
  githubUrl: SITE.repository,
};
