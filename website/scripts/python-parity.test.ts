import { expect, test } from 'bun:test';
import { parseBindings } from '../lib/python-parity';

const stub = `# Bindings: stochastic
class Fheston:
    def sample(self): ...
# Bindings: distributions
class PoissonDistribution: ...
# Bindings: quant
class HestonPricer: ...
# Bindings: stats
def block_maxima(): ...
# Bindings: copulas
class GaussianCopula: ...
# Bindings: ai
class HestonNn: ...
def calibrate_surrogate(): ...
`;

test('registration groups and top-level public declarations determine parity', () => {
  const entries = parseBindings(stub);
  expect(entries).toHaveLength(7);
  expect(entries.slice(0, 2)).toEqual([
    { kind: 'process', python_name: 'Fheston', entry_kind: 'class' },
    { kind: 'distribution', python_name: 'PoissonDistribution', entry_kind: 'class' },
  ]);
  expect(entries.filter((row) => row.kind !== 'ai')).toHaveLength(5);
  expect(entries.at(-1)?.entry_kind).toBe('function');
});

test('missing, ambiguous and unknown registrations cannot silently shrink the inventory', () => {
  expect(() => parseBindings(stub.replace('class Fheston:', ''))).toThrow('Missing bindings');
  expect(() => parseBindings(stub + 'class HestonNn: ...')).toThrow('Duplicate');
  expect(() => parseBindings(stub.replace('stochastic', 'unknown'))).toThrow('Unknown');
});
