<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/harvard-seas-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/harvard-seas.svg">
    <img
      src="https://raw.githubusercontent.com/HarvardMadSys/RouteWise/main/docs/assets/harvard-seas-wordmark.png"
      alt="Harvard John A. Paulson School of Engineering and Applied Sciences"
      width="215"
    >
  </picture>
</p>

<h1 align="center">RouteWise</h1>

<p align="center">
  <strong>Choose among multiple providers for the same LLM</strong>
</p>

<p align="center">
  <a href="https://2027.eurosys.org/"><img alt="EuroSys '27" src="https://img.shields.io/badge/EuroSys-'27-A51C30?style=flat-square"></a>
  <a href="https://pypi.org/project/llm-routewise/"><img alt="PyPI" src="https://img.shields.io/pypi/v/llm-routewise?style=flat-square&amp;label=PyPI&amp;color=A51C30"></a>
  <a href="https://github.com/HarvardMadSys/RouteWise/actions/workflows/package.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/HarvardMadSys/RouteWise/package.yml?branch=main&amp;style=flat-square&amp;label=CI"></a>
  <a href="https://github.com/HarvardMadSys/RouteWise/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/pypi/l/llm-routewise?style=flat-square&amp;color=4B5563"></a>
</p>

<p align="center">
  <a href="https://harvardmadsys.github.io/RouteWise/">Documentation</a> ·
  <a href="https://harvardmadsys.github.io/RouteWise/zh/">中文文档</a> ·
  <a href="https://harvardmadsys.github.io/RouteWise/paper/routewise.pdf">Paper</a> ·
  <a href="https://github.com/HarvardMadSys/RouteWise/tree/eurosys27-ae">Artifact</a>
</p>

RouteWise is a Python library for **multi-provider LLM routing**. You choose the
model and set a budget. RouteWise picks a provider for each request to minimize
time to first token (TTFT). Your app sends the request using its existing API client.

## How it works

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset=".github/assets/routewise-architecture-compact.png">
    <source srcset=".github/assets/routewise-architecture.png">
    <img
      src="https://raw.githubusercontent.com/HarvardMadSys/RouteWise/main/.github/assets/routewise-architecture.png"
      alt="RouteWise estimates each provider’s cost and uses latency profiles to select a primary provider. Smart hedging can recommend a backup if the first token may arrive late."
      width="1152"
    >
  </picture>
</p>

The **cost layer** estimates what each provider would cost for the request.
The **latency layer** finds the mix of providers with the lowest expected TTFT
within budget. **Smart hedging** can recommend a backup if the primary provider
is likely to miss the first-token deadline.

## Quickstart

```bash
python -m pip install llm-routewise
```

RouteWise requires Python 3.10+ and has no runtime dependencies. The PyPI
package `routewise` is unrelated.

The Python library currently supports pay-per-token providers only. This
offline example simulates three providers serving the same model. Prices
are in USD per million tokens.

```python
import llm_routewise as rw

providers = [
    rw.Provider("A", price_in=0.50, price_out=3.00),
    rw.Provider("B", price_in=1.00, price_out=6.00),
    rw.Provider("C", price_in=1.50, price_out=9.00),
]
router = rw.Router(providers, alpha=0.5)

# Simulate recent observations for the same model.
router.observe("A", ttft_ms=900)
router.observe("B", ttft_ms=400)
router.observe("C", ttft_ms=300)

decision = router.route(input_tokens=800, estimated_output_tokens=200)
print(decision.provider)  # B
decision.completed(ttft_ms=410, output_tokens=190)
```

At `alpha=0.5`, RouteWise picks B (400 ms). A 50/50 split between A and C
would cost the same on average ($0.002 per request) but have a higher expected
TTFT (600 ms). Try `alpha=0` for the cheapest provider (A) or `alpha=1` for the
fastest (C).

## Using RouteWise in your app

Reuse the same `Router` to retain latency history across requests.
Your application sends the request to `decision.provider` and reports the
outcome with `decision.completed(...)` or `decision.failed(...)`.
See [simple_router.py](https://github.com/HarvardMadSys/RouteWise/blob/main/examples/simple_router.py)
for a complete example with timeouts and billing.

| Setting | Effect |
| --- | --- |
| [`alpha`](https://harvardmadsys.github.io/RouteWise/guide/cost-budget/) | Controls the cost budget. At `0`, RouteWise chooses the cheapest eligible provider. Raise it toward `1` to give latency more weight. The default is `0.25`. |
| [`slo_ms`](https://harvardmadsys.github.io/RouteWise/guide/hedging/) | Sets a first-token target in milliseconds and enables smart hedging. If the first token hasn't arrived at a checkpoint, call `decision.hedge_now(...)` to ask whether to send a backup. The default is `None`. |

The budget applies to the **expected cost of the primary attempt**. Individual
requests can cost more, and a backup can incur a separate charge.

For output length estimates, cache pricing, and the full request lifecycle,
see the [Python API](https://harvardmadsys.github.io/RouteWise/reference/api/)
or [中文 API 参考](https://harvardmadsys.github.io/RouteWise/zh/reference/api/).

## Paper and citation

**[RouteWise: Latency–Cost Optimization for Multi-Provider LLM Routing](https://harvardmadsys.github.io/RouteWise/paper/routewise.pdf)**<br>
Muxin Tian, Haoran Ni, Yiyan Zhai, Yangsun Park, and Juncheng Yang<br>
[EuroSys 2027](https://2027.eurosys.org/) · [ACM DOI](https://doi.org/10.1145/3842654.3848534)

RouteWise is developed by the [Harvard MadSys Lab](https://juncheng.seas.harvard.edu/)
at [Harvard SEAS](https://seas.harvard.edu/).
The [`eurosys27-ae` branch](https://github.com/HarvardMadSys/RouteWise/tree/eurosys27-ae)
contains the simulator, experiments, and instructions for reproducing the paper.

<details>
<summary>BibTeX</summary>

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

</details>

## Development

<details>
<summary>Run the tests and examples with uv</summary>

Install [uv](https://docs.astral.sh/uv/) before running these commands.

```bash
git clone https://github.com/HarvardMadSys/RouteWise.git
cd RouteWise
uv sync --locked
uv run ruff check .
uv run pytest -q
uv run python examples/basic.py
uv run python examples/simple_router.py
```

</details>

<details>
<summary>Build and verify the wheel</summary>

```bash
uv run python -m build --wheel
uv run python scripts/check_wheel.py dist/*.whl
```

See the [maintainer guides](https://github.com/HarvardMadSys/RouteWise/tree/main/docs/maintainers)
for release instructions.

</details>

## License

The RouteWise source code is available under the [MIT License](https://github.com/HarvardMadSys/RouteWise/blob/main/LICENSE).
The paper is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
