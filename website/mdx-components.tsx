import defaultMdxComponents from 'fumadocs-ui/mdx';
import { Tab, Tabs, type TabProps } from 'fumadocs-ui/components/tabs';
import { Callout } from 'fumadocs-ui/components/callout';
import type { MDXComponents } from 'mdx/types';
import { PaperRef } from '@/components/PaperRef';

export function getMDXComponents(components?: MDXComponents): MDXComponents {
  return {
    ...defaultMdxComponents,
    // Include both languages in the static page, even before hydration.
    Tab: (props: TabProps) => <Tab {...props} keepMounted />,
    Tabs,
    Callout,
    PaperRef,
    ...components,
  };
}
