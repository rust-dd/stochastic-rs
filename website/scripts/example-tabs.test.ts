import { expect, test } from 'bun:test';
import { exampleErrors } from './example-tabs';

const rust = '<RustExample path="tests/it/doctest_quickstart_ou.rs" />';
const python = '```python\nprint(12)\n```';
const paired = `<Tabs items={['Rust', 'Python']}>
<Tab value="Rust">${rust}</Tab>
<Tab value="Python">
${python}
</Tab>
</Tabs>`;

test('a Rust include or fence alongside an untabbed Python example is rejected', () => {
  for (const example of [rust, '```rust\nlet x = 1;\n```']) {
    expect(exampleErrors(`${example}\n### Python\n${python}`)).toHaveLength(2);
  }
  expect(exampleErrors(`${paired}\n${python}`)).toHaveLength(1);
});

test('each language has a matching nonempty tab in Rust/Python order', () => {
  expect(exampleErrors(paired)).toEqual([]);
  expect(exampleErrors(paired.replace(python, ''))).toHaveLength(1);
  expect(exampleErrors(paired.replace('value="Python"', 'value="Rust"'))).toHaveLength(1);
  expect(exampleErrors(paired.replace("'Rust', 'Python'", "'Python', 'Rust'"))).toHaveLength(1);
});

test('single-language guides and text inside other fences are left alone', () => {
  expect(exampleErrors(python)).toEqual([]);
  expect(exampleErrors(`<Tabs items={['Rust']}><Tab value="Rust">${rust}</Tab></Tabs>`)).toEqual([]);
  expect(exampleErrors([python, '````mdx', rust, '````'].join('\n'))).toEqual([]);
});
