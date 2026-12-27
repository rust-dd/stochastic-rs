use std::time::Instant;

use stochastic_rs_core::simd_rng::Deterministic;

use super::*;
use crate::diffusion::gbm::Gbm;

fn mark(s: &Arc<CudaStream>) -> CudaEvent {
  s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
    .unwrap()
}

fn us(a: &CudaEvent, b: &CudaEvent) -> f64 {
  1000. * f64::from(a.elapsed_ms(b).unwrap())
}

fn median(mut samples: Vec<f64>) -> f64 {
  samples.sort_by(f64::total_cmp);
  samples[samples.len() / 2]
}

fn pipeline(input: &Inputs<f32>, rows: usize, full: &[f32]) {
  let Launcher { streams, func, .. } = input.launcher(0).unwrap();
  let n = input.n;
  let m = full.len() / n;
  let mut outputs = streams
    .each_ref()
    .map(|s| s.alloc_zeros::<f32>(rows * n).unwrap());
  let mut pins: [PinnedHost<f32>; 2] =
    std::array::from_fn(|_| PinnedHost::take(&mut None, rows * n).unwrap());
  let mut result = vec![0f32; full.len()];
  let mut times = [vec![], vec![]];
  let mut trace: Vec<(usize, CudaEvent, CudaEvent, CudaEvent)> = Vec::new();
  for iteration in 0..13 {
    for old in [false, true] {
      let timed = iteration == 12 && !old;
      let start = Instant::now();
      let base = mark(&streams[0]);
      streams[1].wait(&base).unwrap();
      let tables = (!old).then(|| input.upload(&streams[0]).unwrap());
      let mut pending = [None; 2];
      let mut wait = 0.0;
      let mut drain = |slot: usize, pin: &mut PinnedHost<f32>, part: Option<(usize, usize)>| {
        if let Some((at, len)) = part {
          let t = Instant::now();
          let view = pin.wait().unwrap();
          wait += t.elapsed().as_secs_f64() * 1e6;
          result[at * n..(at + len) * n].copy_from_slice(view);
          std::hint::black_box(slot);
        }
      };
      for (k, first) in (0..m).step_by(rows).enumerate() {
        let slot = k % 2;
        let s = &streams[slot];
        drain(slot, &mut pins[slot], pending[slot].take());
        let len = rows.min(m - first);
        let fresh = old.then(|| input.upload(s).unwrap());
        let data = tables.as_ref().or(fresh.as_ref()).unwrap();
        let k0 = timed.then(|| mark(s));
        input
          .launch(
            s,
            &func,
            data,
            launch_scalars(n, first, len, 0).unwrap(),
            None,
            &mut outputs[slot],
          )
          .unwrap();
        let k1 = timed.then(|| mark(s));
        pins[slot].enqueue(&outputs[slot], len * n).unwrap();
        if timed {
          trace.push((slot, k0.unwrap(), k1.unwrap(), mark(s)));
        }
        pending[slot] = Some((first, len));
      }
      for slot in 0..2 {
        drain(slot, &mut pins[slot], pending[slot].take());
      }
      let elapsed = start.elapsed().as_secs_f64() * 1e6;
      if iteration > 0 && iteration < 12 {
        times[old as usize].push(elapsed);
      }
      assert!(
        result
          .iter()
          .zip(full)
          .all(|(a, b)| a.to_bits() == b.to_bits())
      );
      if timed {
        let mut kernel = 0.;
        let mut copies = 0.;
        let mut overlap = 0.;
        let mut spans = Vec::new();
        for (slot, a, b, c) in &trace {
          kernel += us(a, b);
          copies += us(b, c);
          spans.push((*slot, us(&base, a), us(&base, b), us(&base, c)));
        }
        for &(i, a, b, _) in &spans {
          for &(j, _, c, d) in &spans {
            if i != j {
              overlap += (b.min(d) - a.max(c)).max(0.);
            }
          }
        }
        println!(
          "TRACE rows={rows} pinned_bytes_each={} chunks={} kernel_us={kernel:.2} dtoh_us={copies:.2} overlap_us={overlap:.2} wait_us={wait:.2} sample={:?}",
          4 * n * rows,
          spans.len(),
          &spans[..3.min(spans.len())]
        );
      }
    }
  }
  let [batch, per] = times;
  println!(
    "UPLOAD rows={rows} per_chunk_us={:.2} batch_us={:.2} matched={} chunks={}",
    median(per),
    median(batch),
    full.len(),
    m.div_ceil(rows)
  );
}

fn inputs(s: &Arc<CudaStream>, inp: &mut Inputs<f32>) {
  for &weight in &[0.25f32, 0.75, 0.25] {
    inp.params[0] = weight;
    inp.lift = std::array::from_fn(|i| vec![weight + i as f32; 176]);
    inp.curve = vec![weight; inp.n * 8];
    inp.program = vec![weight; euler::PROGRAM_SLOTS];
    let tables = inp.upload(s).unwrap();
    assert_eq!(s.clone_dtoh(&tables.params).unwrap(), inp.params);
    assert_eq!(
      s.clone_dtoh(tables.curve.as_ref().unwrap()).unwrap(),
      inp.curve
    );
    assert_eq!(
      s.clone_dtoh(tables.program.as_ref().unwrap()).unwrap(),
      inp.program
    );
    for (d, h) in tables.lift.iter().zip(&inp.lift) {
      assert_eq!(s.clone_dtoh(d.as_ref().unwrap()).unwrap(), *h);
    }
    let mut results = vec![];
    for count in [1, 32] {
      let mut times = vec![];
      for _ in 0..11 {
        let start = Instant::now();
        for _ in 0..count {
          std::hint::black_box(inp.upload(s).unwrap());
        }
        s.synchronize().unwrap();
        times.push(start.elapsed().as_secs_f64() * 1e6);
      }
      results.push(median(times));
    }
    println!(
      "TABLES param={weight} bytes={} uploads1_us={:.2} uploads32_us={:.2} roundtrip=ok",
      4 * (inp.params.len() + inp.curve.len() + inp.program.len() + 528),
      results[0],
      results[1]
    );
  }
}

fn terminal(input: &Inputs<f32>, full: &[f32]) {
  let Launcher {
    streams: [s, _],
    func,
    ..
  } = input.launcher(0).unwrap();
  let shape = Shape::new(
    families::Family::from_code(input.family).unwrap(),
    false,
    false,
  );
  let source = kernel_source("float", shape);
  let mut count = 0;
  let mut src = String::new();
  for line in source.lines() {
    if line.contains("out[") && line.contains("= reported[c]") {
      let test = if count == 0 {
        "steps == 1u"
      } else {
        "i+1u == steps"
      };
      src.push_str(&format!("if ({test}) out[path] = reported[0];\n"));
      count += 1;
    } else {
      src.push_str(line);
      src.push('\n');
    }
  }
  assert_eq!(count, 2);
  src.push_str(
    r#"
extern "C" __global__ void sum_calls(const float* x, double* sums, unsigned int m) {
    __shared__ double tmp[256];
    unsigned int j = threadIdx.x, idx = blockIdx.x * blockDim.x + j;
    tmp[j] = idx < m && x[idx] > 100.0f ? (double)x[idx] - 100.0 : 0.;
    __syncthreads();
    for(unsigned int k = 128; k; k >>= 1) {
        if(j < k) tmp[j] += tmp[j+k];
        __syncthreads();
    }
    if(j == 0) sums[blockIdx.x] = tmp[0];
}
"#,
  );
  let module = s
    .context()
    .load_module(nvrtc::compile_ptx(src).unwrap())
    .unwrap();
  let end = module.load_function("euler_paths_float").unwrap();
  let sum = module.load_function("sum_calls").unwrap();
  let n = input.n;
  let m = full.len() / n;
  let blocks = m.div_ceil(256);
  let expected: Vec<_> = full.chunks_exact(n).map(|p| p[n - 1]).collect();
  let expected_sum: f64 = expected
    .iter()
    .map(|x| (f64::from(*x) - 100.).max(0.))
    .sum();
  let mut d = s.alloc_zeros::<f32>(full.len()).unwrap();
  let mut terminals = s.alloc_zeros::<f32>(m).unwrap();
  let mut sums = s.alloc_zeros::<f64>(blocks).unwrap();
  let tables = input.upload(&s).unwrap();
  let mut pin = PinnedHost::<f32>::take(&mut None, full.len()).unwrap();
  let mut reduced = PinnedHost::<f64>::take(&mut None, blocks).unwrap();
  let dims = launch_scalars(n, 0, m, 0).unwrap();
  for mode in 0..3 {
    let mut kernels = vec![];
    let mut dtoh = vec![];
    for _ in 0..13 {
      let a = mark(&s);
      let (f, buf, len) = if mode == 0 {
        (&func, &mut d, full.len())
      } else {
        (&end, &mut terminals, m)
      };
      input.launch(&s, f, &tables, dims, None, buf).unwrap();
      if mode == 2 {
        let cfg = LaunchConfig {
          grid_dim: (blocks as u32, 1, 1),
          block_dim: (256, 1, 1),
          shared_mem_bytes: 0,
        };
        unsafe {
          s.launch_builder(&sum)
            .arg(&*buf)
            .arg(&mut sums)
            .arg(&(m as u32))
            .launch(cfg)
            .unwrap();
        }
      }
      let b = mark(&s);
      if mode == 2 {
        reduced.enqueue(&sums, blocks).unwrap();
      } else {
        pin.enqueue(buf, len).unwrap();
      }
      let c = mark(&s);
      if mode == 2 {
        assert_eq!(reduced.wait().unwrap().iter().sum::<f64>(), expected_sum);
      } else {
        let reference = if mode == 0 { full } else { &expected };
        assert!(
          pin
            .wait()
            .unwrap()
            .iter()
            .zip(reference)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        );
      }
      kernels.push(us(&a, &b));
      dtoh.push(us(&b, &c));
    }
    println!(
      "DEVICE mode={mode} m={m} n={n} bytes={} kernel_us={:.2} dtoh_us={:.2} sum={expected_sum:.12} verified=true",
      [full.len() * 4, m * 4, blocks * 8][mode],
      median(kernels),
      median(dtoh)
    );
  }
}

#[test]
fn device_profiles() {
  let n = 129;
  let m = 8193;
  let p = Gbm::new(0.05f32, 0.2, n, 100., Some(1.), Deterministic::new(91));
  let mut input = Inputs::from_process(&p, 91);
  let reference = Cuda::default().euler_kernel(&p, 0, m, 91).unwrap();
  let full = reference.as_slice().unwrap();
  for rows in [64, 256, 1024, 4096] {
    pipeline(&input, rows, full);
  }
  terminal(&input, full);
  let s = input.launcher(0).unwrap().streams[0].clone();
  inputs(&s, &mut input);
}
