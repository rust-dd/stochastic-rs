import Link from 'next/link';

import { Figures } from '@/components/Figures';
import { FACTS, INSTALL } from '@/lib/facts';

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center px-6 pb-24">
      <Hero />
      <Stats />
      <Thread />
      <Figures />
      <Tasks />
      <Why />
      <Close />
    </main>
  );
}

function Hero() {
  return (
    <section className="flex flex-col items-center pt-20 pb-16 text-center">
      <p className="mb-5 font-mono text-xs uppercase tracking-[0.2em] text-fd-muted-foreground">
        Rust · Python · CUDA · Metal
      </p>
      <h1 className="text-5xl font-bold tracking-tight sm:text-6xl">
        stochastic-rs
      </h1>
      <p className="mt-6 max-w-2xl text-balance text-lg text-fd-muted-foreground">
        Simulate paths, price options and estimate model parameters in Rust
        and Python. Choose from {FACTS.processes} stochastic processes. Run
        simulations on the CPU or use CUDA or Metal for supported models.
      </p>

      <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
        <Link
          href="/docs/getting-started/quickstart"
          className="rounded-lg bg-fd-primary px-5 py-3 text-sm font-medium text-fd-primary-foreground shadow-sm transition hover:opacity-90"
        >
          Run the quickstart
        </Link>
        <Link
          href="/docs"
          className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium transition hover:bg-fd-muted"
        >
          Documentation
        </Link>
        <a
          href="https://github.com/rust-dd/stochastic-rs"
          className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium transition hover:bg-fd-muted"
        >
          GitHub
        </a>
      </div>

      <p className="mt-6 font-mono text-xs text-fd-muted-foreground">
        {INSTALL.rust} · {INSTALL.python}
      </p>
    </section>
  );
}

const STATS: [string, string][] = [
  [String(FACTS.processes), 'processes behind one trait'],
  [String(FACTS.calibrators), 'model calibrators'],
  [`${FACTS.testsFloor.toLocaleString('en-US').replace(',', ' ')}+`, 'tests across the Rust workspace'],
  [String(FACTS.pythonEntries), 'Python classes and functions'],
];

function Stats() {
  return (
    <section className="grid w-full max-w-5xl grid-cols-2 gap-px overflow-hidden rounded-xl border border-fd-border bg-fd-border lg:grid-cols-4">
      {STATS.map(([figure, label]) => (
        <div key={label} className="bg-fd-card px-6 py-7">
          <div className="font-mono text-3xl font-semibold tracking-tight">
            {figure}
          </div>
          <div className="mt-2 text-sm text-fd-muted-foreground">{label}</div>
        </div>
      ))}
    </section>
  );
}

const THREAD: { title: string; body: string; code: string }[] = [
  {
    title: 'Simulate a price path batch',
    body: 'Draw 1,000 geometric Brownian motion paths with Euler–Maruyama. Each row includes the initial price and 1,023 subsequent values.',
    code: `let gbm = Gbm::<f32, _>::new(
  0.05, 0.2, 1_024, 100.0, Some(1.0), Deterministic::new(7),
);
let paths = gbm.sample_par(1_000);`,
  },
  {
    title: 'Collect terminal prices on Metal',
    body: 'On Apple silicon with the metal feature enabled, the callback borrows each path and returns just its final price. Use try_sample_map_view to handle device errors.',
    code: `let terminal = gbm
  .on::<Metal>()
  .try_sample_map_view(1_000, |p| p[p.len() - 1])?;`,
  },
  {
    title: 'Price a Heston call',
    body: 'Supply the variance parameters once. This call has one year to expiry, a 3% risk-free rate and zero dividend yield.',
    code: `let model = HestonPricer::new(HestonParams::new(0.04, 2.0, 0.04, 0.3, -0.5));
let call = model.price_call(100.0, 100.0, 0.03, 0.0, 1.0);
// 9.2450`,
  },
  {
    title: 'Estimate the Hurst exponent',
    body: 'Fractional Gaussian noise already consists of increments. Turn off differencing before applying the rescaled-range estimator.',
    code: `let noise = Fgn::<f64, _>::new(0.3, 4_096, Some(1.0), Deterministic::new(7)).sample();
let fit = RescaledRange::default()
  .with_take_differences(false)
  .estimate(noise.view())?;`,
  },
];

function Thread() {
  return (
    <section className="mt-24 w-full max-w-5xl">
      <h2 className="text-2xl font-semibold tracking-tight">
        Rust examples
      </h2>
      <p className="mt-2 max-w-2xl text-fd-muted-foreground">
        For complete examples with imports and Python equivalents, see the{' '}
        <Link href="/docs/getting-started/quickstart" className="underline underline-offset-4">
          quickstart
        </Link>
        .
      </p>

      <ol className="mt-10 flex flex-col gap-12">
        {THREAD.map((step, i) => (
          <li key={step.title} className="grid gap-6 lg:grid-cols-[1fr_1.15fr] lg:gap-10">
            <div>
              <div className="flex items-baseline gap-3">
                <span className="font-mono text-sm text-fd-muted-foreground">
                  {String(i + 1).padStart(2, '0')}
                </span>
                <h3 className="text-lg font-semibold">{step.title}</h3>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-fd-muted-foreground">
                {step.body}
              </p>
            </div>
            <Code text={step.code} />
          </li>
        ))}
      </ol>
    </section>
  );
}

/// A code block with its comment lines dimmed — enough shape to read at a
/// glance without pulling a highlighter into the landing page.
function Code({ text }: { text: string }) {
  return (
    <pre className="overflow-x-auto rounded-xl border border-fd-border bg-fd-card p-5 text-[13px] leading-relaxed">
      <code className="font-mono">
        {text.split('\n').map((line, i) => (
          <span
            key={i}
            className={line.trimStart().startsWith('//') ? 'text-fd-muted-foreground' : undefined}
          >
            {line}
            {'\n'}
          </span>
        ))}
      </code>
    </pre>
  );
}

const TASKS: { title: string; body: string; links: [string, string][] }[] = [
  {
    title: 'Simulate paths',
    body: 'Choose a process, time grid and seed. Compare CPU and GPU samples or collect a payoff from each path.',
    links: [
      ['Processes', '/docs/processes'],
      ['GPU paths on Colab', '/docs/tutorials/gpu-paths-on-colab'],
    ],
  },
  {
    title: 'Price and calibrate options',
    body: 'Compare Fourier, finite-difference and Monte Carlo prices. Check a calibration against the original quotes.',
    links: [
      ['Quant', '/docs/quant'],
      ['Heston tutorial', '/docs/tutorials/heston'],
      ['SVI surface tutorial', '/docs/tutorials/svi-volatility-surface'],
    ],
  },
  {
    title: 'Measure counterparty exposure',
    body: 'Build a discount curve, simulate a swap or supply your own trade values. Compare credit losses before and after netting.',
    links: [
      ['Swap CVA', '/docs/tutorials/swap-cva'],
      ['Commodity forwards', '/docs/tutorials/commodity-forward-cva'],
    ],
  },
  {
    title: 'Estimate from data',
    body: 'Estimate persistence, fit a time series or test for jumps and changes in volatility.',
    links: [
      ['Stats', '/docs/stats'],
      ['Hurst tutorial', '/docs/tutorials/hurst-exponent'],
    ],
  },
  {
    title: 'Sample distributions',
    body: `Choose from ${FACTS.distributions} SIMD samplers. Use a copula to model dependence between marginals.`,
    links: [
      ['Distributions', '/docs/distributions'],
      ['Copulas', '/docs/copulas'],
    ],
  },
  {
    title: 'Use Python',
    body: 'Install the CPU wheel or build from source for optional device support. Check array shapes and numeric precision before running large batches.',
    links: [
      ['Installation', '/docs/getting-started/installation-python'],
      ['Python API', '/docs/python'],
    ],
  },
];

function Tasks() {
  return (
    <section className="mt-28 w-full max-w-5xl">
      <h2 className="text-2xl font-semibold tracking-tight">
        Guides by task
      </h2>
      <div className="mt-8 divide-y divide-fd-border border-y border-fd-border">
        {TASKS.map((task) => (
          <div key={task.title} className="grid gap-2 py-6 lg:grid-cols-[220px_1fr] lg:gap-10">
            <h3 className="font-semibold">{task.title}</h3>
            <div>
              <p className="text-sm leading-relaxed text-fd-muted-foreground">
                {task.body}
              </p>
              <div className="mt-3 flex flex-wrap gap-4">
                {task.links.map(([label, href]) => (
                  <Link
                    key={href}
                    href={href}
                    className="text-sm font-medium underline underline-offset-4 hover:opacity-80"
                  >
                    {label} →
                  </Link>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

const WHY: { title: string; body: string }[] = [
  {
    title: 'Device support',
    body: 'The simulation engine generates CUDA and Metal kernels from shared model definitions. Fractional Gaussian noise and fractional Brownian sheets use separate FFT pipelines.',
  },
  {
    title: 'Output and memory',
    body: 'A batch of full paths retains every time step. A mapped call keeps the result of your callback for each path. Some models also offer a dedicated terminal sampler.',
  },
  {
    title: 'Numerical checks',
    body: 'Tests compare model statistics with analytical values where available. Other tests compare host and device samples or replay a fixed seed under concurrent calls.',
  },
];

function Why() {
  return (
    <section className="mt-28 w-full max-w-5xl">
      <h2 className="text-2xl font-semibold tracking-tight">Simulation details</h2>
      <div className="mt-8 grid gap-8 lg:grid-cols-3">
        {WHY.map((item) => (
          <div key={item.title}>
            <h3 className="font-semibold">{item.title}</h3>
            <p className="mt-3 text-sm leading-relaxed text-fd-muted-foreground">
              {item.body}
            </p>
          </div>
        ))}
      </div>
      <p className="mt-8 text-sm text-fd-muted-foreground">
        See the{' '}
        <Link href="/docs/concepts/gpu-support" className="underline underline-offset-4">
          device requirements
        </Link>{' '}
        and compare{' '}
        <Link href="/docs/benchmarks" className="underline underline-offset-4">
          timings by batch size and hardware
        </Link>.
      </p>
    </section>
  );
}

function Close() {
  return (
    <section className="mt-28 flex w-full max-w-5xl flex-col items-center gap-5 rounded-xl border border-fd-border bg-fd-card px-6 py-12 text-center">
      <h2 className="text-2xl font-semibold tracking-tight">
        Simulate a path, price an option, estimate a Hurst exponent
      </h2>
      <p className="max-w-xl text-sm text-fd-muted-foreground">
        The quickstart does all three, in Rust and in Python side by side.
      </p>
      <div className="flex flex-wrap items-center justify-center gap-3">
        <Link
          href="/docs/getting-started/quickstart"
          className="rounded-lg bg-fd-primary px-5 py-3 text-sm font-medium text-fd-primary-foreground shadow-sm transition hover:opacity-90"
        >
          Quickstart
        </Link>
        <a
          href="https://crates.io/crates/stochastic-rs"
          className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium transition hover:bg-fd-muted"
        >
          crates.io
        </a>
        <a
          href="https://pypi.org/project/stochastic-rs/"
          className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium transition hover:bg-fd-muted"
        >
          PyPI
        </a>
      </div>
    </section>
  );
}
