<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/harvard-seas-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/harvard-seas.svg">
    <img
      src="https://raw.githubusercontent.com/HarvardMadSys/RouteWise/main/docs/assets/harvard-seas-wordmark.png"
      alt="Harvard John A. Paulson School of Engineering and Applied Sciences"
      width="270"
    >
  </picture>
</p>

<h1 align="center">RouteWise</h1>

<p align="center">
  <strong>Latency–Cost Optimization for Multi-Provider LLM Routing</strong>
  <br>
  <sub>Learn from recent outcomes · Route each request · Hedge selectively</sub>
</p>

<p align="center">
  Developed and maintained by the
  <a href="https://juncheng.seas.harvard.edu/" title="Harvard Measurements and Design of Computer Systems Lab">Harvard MadSys Lab</a>
  at <a href="https://seas.harvard.edu/">Harvard SEAS</a>.
</p>

<p align="center">
  <a href="https://2027.eurosys.org/"><img alt="EuroSys '27" src="https://img.shields.io/badge/EuroSys-'27-A51C30?style=flat-square"></a>
  <a href="https://pypi.org/project/llm-routewise/"><img alt="PyPI" src="https://img.shields.io/pypi/v/llm-routewise?style=flat-square&amp;label=PyPI&amp;color=A51C30"></a>
  <a href="https://harvardmadsys.github.io/RouteWise/"><img alt="Documentation" src="https://img.shields.io/badge/docs-latest-0E7C7B?style=flat-square"></a>
  <a href="https://github.com/HarvardMadSys/RouteWise/actions/workflows/package.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/HarvardMadSys/RouteWise/package.yml?branch=main&amp;style=flat-square&amp;label=CI"></a>
  <a href="https://pypi.org/project/llm-routewise/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/llm-routewise?style=flat-square&amp;color=4B5563"></a>
  <a href="https://github.com/HarvardMadSys/RouteWise/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/pypi/l/llm-routewise?style=flat-square&amp;color=4B5563"></a>
  <a href="https://github.com/HarvardMadSys/RouteWise/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/HarvardMadSys/RouteWise?style=flat-square&amp;color=4B5563&amp;label=stars"></a>
</p>

<p align="center">
  <a href="https://harvardmadsys.github.io/RouteWise/paper/routewise.pdf">Paper PDF</a>
  ·
  <a href="https://harvardmadsys.github.io/RouteWise/">Documentation</a>
  ·
  <a href="https://harvardmadsys.github.io/RouteWise/reference/api/">English API</a>
  ·
  <a href="https://harvardmadsys.github.io/RouteWise/zh/reference/api/">中文 API</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/routewise-routing-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/routewise-routing-hero.svg">
    <img
      src="https://raw.githubusercontent.com/HarvardMadSys/RouteWise/main/docs/assets/routewise-routing-hero.svg"
      alt="RouteWise adaptive routing loop: request, RouteWise cost and latency policy, decision, application dispatch, and outcome feedback"
      width="1000"
    >
  </picture>
</p>

RouteWise is a dependency-free Python library for cost-aware,
latency-optimized routing across multiple LLM API providers. Applications
supply provider prices, dispatch the returned attempt, and report outcomes so
RouteWise can learn from them.

The `main` branch contains the public library, its documentation, examples,
tests, and release tooling. The EuroSys paper artifact is maintained separately
on the [`eurosys27-ae`](https://github.com/HarvardMadSys/RouteWise/tree/eurosys27-ae)
branch so that its simulator, experiments, data preparation, and reproduction
environment remain self-contained.

> **Package name:** The PyPI project `routewise` is an unaffiliated,
> incompatible project. Install the `llm-routewise` distribution and import
> the `llm_routewise` package for HarvardMadSys RouteWise.

## Paper

**[RouteWise: Latency–Cost Optimization for Multi-Provider LLM Routing](https://harvardmadsys.github.io/RouteWise/paper/routewise.pdf)** · [EuroSys '27](https://2027.eurosys.org/)
<br>
Muxin Tian, Haoran Ni, Yiyan Zhai, Yangsun Park, and Juncheng Yang
<br>
[Paper PDF](https://harvardmadsys.github.io/RouteWise/paper/routewise.pdf) · [ACM DOI](https://doi.org/10.1145/3842654.3848534) · [Artifact (`eurosys27-ae`)](https://github.com/HarvardMadSys/RouteWise/tree/eurosys27-ae)

## Installation

RouteWise requires Python 3.10 or later. The published wheel has no runtime
dependencies.

```bash
python -m pip install llm-routewise
```

For repository development:

```bash
git clone https://github.com/HarvardMadSys/RouteWise.git
cd RouteWise
uv sync --locked
```

## Quickstart

```python
import llm_routewise as rw

router = rw.Router(
    [
        rw.Provider("fast", price_in=3.0, price_out=15.0, price_cached=0.30),
        rw.Provider("cheap", price_in=0.15, price_out=0.60),
    ],
    alpha=0.25,  # Cost budget: 0 = cheapest; 1 = full range for latency optimization.
)

decision = router.route(
    input_tokens=800,
    estimated_cached_tokens=600,  # Prompt prefix you expect to hit cache.
)
response = call_your_provider(decision.provider)
decision.completed(
    ttft_ms=response.ttft_ms,
    output_tokens=response.output_tokens,
    cached_tokens=response.cached_tokens,
)
```

If your application already predicts completion length, pass that point
estimate with the request. Omit it to use RouteWise's internal online estimate.

```python
predicted_tokens = predict_output_tokens(prompt)
decision = router.route(
    input_tokens=800,
    estimated_output_tokens=predicted_tokens,
)
```

The estimate affects route and hedge cost calculations only; it is not actual
usage. On completion, report the adopted attempt's actual `output_tokens` and
`cached_tokens` (or an explicit `cost_usd`) for billing. Positive actual output tokens also update
RouteWise's internal estimator.

`Router` computes decisions but performs no network I/O and does not read API
keys. Your application owns provider clients, credentials, and dispatch. Read
the [English API reference](https://harvardmadsys.github.io/RouteWise/reference/api/)
or [中文 API 参考](https://harvardmadsys.github.io/RouteWise/zh/reference/api/)
for the full contract.

Two offline examples use only the public API: a single decision, and a full
request lifecycle showing dispatch, failure reporting, and how outcomes change
routing. Run them with:

```bash
uv run python examples/basic.py
uv run python examples/simple_router.py
```

## Repository Development

Install the development tools and run the complete library checks:

```bash
uv sync --locked
uv run ruff check .
uv run pytest -q
uv run python examples/basic.py
uv run python examples/simple_router.py
uv run python -m build --wheel
uv run python scripts/check_wheel.py dist/*.whl
```

Maintainer docs live in
[docs/maintainers/](https://github.com/HarvardMadSys/RouteWise/tree/main/docs/maintainers).

## Citation

If you use RouteWise in your research, please cite [our paper](https://doi.org/10.1145/3842654.3848534):

```bibtex
@inproceedings{tian2027routewise,
  title     = {{RouteWise}: Latency--Cost Optimization for Multi-Provider LLM Routing},
  author    = {Muxin Tian and Haoran Ni and Yiyan Zhai and Yangsun Park and Juncheng Yang},
  booktitle = {22nd European Conference on Computer Systems (EuroSys '27), April 19--23, 2027, Rabat, Morocco},
  year      = {2027},
  month     = apr,
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3842654.3848534},
  isbn      = {979-8-4007-2971-3},
  url       = {https://doi.org/10.1145/3842654.3848534}
}
```

## License

Code: [MIT](https://github.com/HarvardMadSys/RouteWise/blob/main/LICENSE). Paper: CC BY 4.0.
