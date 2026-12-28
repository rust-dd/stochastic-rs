# Notebooks

Choose a GPU runtime in Colab. Both source notebooks use `REF = "main"`
by default. Set `REF` to a tag such as `"v3.0.0-rc.7"` or a commit before
running the checkout cell to test a specific revision.

| Notebook | What it checks |
|---|---|
| [CUDA checks](https://colab.research.google.com/github/rust-dd/stochastic-rs/blob/main/notebooks/colab_cuda_check.ipynb) | Runs Rust CUDA tests, compares CPU and device samples and profiles the Euler engine. Set `RUN_PYTHON = False` to skip the optional wheel build and Python plots. |
| [CPU and CUDA paths](https://colab.research.google.com/github/rust-dd/stochastic-rs/blob/main/notebooks/colab_cpu_vs_cuda_paths.ipynb) | Starts with 78 configurations across ten families and skips those that report a host fallback. Set `ONLY` to restrict the families or `DEVICE = "cpu"` for a local control. |

The gallery compares distributions at a selected grid index. CPU and CUDA
use different random streams even with the same seed. The table reports
differences in means and standard deviations in estimated standard errors
where applicable. It omits those scores for the CPU control and for
α-stable rows with infinite variance. Timings cover one representative
per family and include returning the NumPy array to the host.

Keep source notebooks free of output. Save executed copies under `runs/`
with the notebook name, GPU and date. The [T4 run from 3 September 2026](https://github.com/rust-dd/stochastic-rs/blob/main/notebooks/runs/colab_cuda_check_T4_2026-09-03.ipynb)
records the revision and hardware used for that run.
