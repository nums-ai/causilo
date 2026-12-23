<h1 align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/assets/causilo-banner-compact.png">
    <img src="docs/assets/causilo-banner.png" alt="Causilo 1.5. A New Standard for Prediction." width="100%">
  </picture>
</h1>

<p align="center">Tabular classification and regression with a scikit-learn API.</p>

<p align="center">
  <a href="https://pypi.org/project/causilo/"><img src="https://img.shields.io/pypi/v/causilo?label=PyPI&amp;color=brightgreen&amp;style=flat" alt="Causilo package version on PyPI"></a>
  <a href="#documentation"><img src="https://img.shields.io/badge/Docs-Python-blue?style=flat" alt="Causilo Python documentation"></a>
  <a href="https://arxiv.org/abs/2612.08668"><img src="https://img.shields.io/badge/Technical%20report-arXiv-913f47?style=flat" alt="Causilo 1.5 Technical Report on arXiv"></a>
  <br>
  <a href="#license"><img src="https://img.shields.io/badge/License-Code%20%2F%20weights-646b73?style=flat" alt="Code and model weights licenses"></a>
  <a href="https://nums.world/"><img src="https://img.shields.io/badge/Nums%20AI-Website-283442?style=flat" alt="Nums AI website"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%E2%80%933.14-646b73?style=flat" alt="Python 3.10–3.14"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.13%2B-646b73?style=flat" alt="PyTorch 2.13 or newer"></a>
</p>

## Quick start

### Installation

Install [Causilo from PyPI](https://pypi.org/project/causilo/).

```sh
pip install causilo
```

If you already have Causilo, upgrade with `pip install --upgrade causilo`.

The first `fit` downloads the [public Causilo 1.5 checkpoint](https://huggingface.co/nums-ai/causilo-1.5) for the estimator's task. No Hugging Face account is required.

### Classification

```python
from causilo import CausiloClassifier

clf = CausiloClassifier()
clf.fit(X_train, y_train)
labels = clf.predict(X_test)
```

### Regression

```python
from causilo import CausiloRegressor

reg = CausiloRegressor()
reg.fit(X_train, y_train)
predictions = reg.predict(X_test)
```

**Causilo 1.5** uses the full training context by default. Set `mode="light"`
on either estimator for **Causilo 1.5 (Light)**. To sample from larger tables,
set `max_context=200_000`. Set `model_version="1.0"` to use **Causilo 1.0**.

`fit` prepares preprocessing and an inference context from your labeled table. `predict` uses that context with fixed model weights.

### Explain a prediction

[![Open nums-ai/causilo-explainer on GitHub](https://img.shields.io/badge/GitHub-nums--ai%2Fcausilo--explainer-24292f?logo=github&style=flat)](https://github.com/nums-ai/causilo-explainer)

Use **Causilo Explainer** to inspect feature contributions and compare
predictions after changing an input or removing a training row.

With the source build and the optional Explainer installed, use DataFrames
to predict once and run analyses on demand.

```python
clf.fit(X_train, y_train, retain_for_analysis=True)
result = clf.predict_with_analysis(X_test)
print(result.predictions)
first = result.row(0)
print(first.feature_effects().result.contributions)
print(first.context_effects([0]).result.removals)
```

See [retention and costs](docs/inference.md#prediction-analysis),
the [installation instructions ↗](https://github.com/nums-ai/causilo-explainer#install) and
[worked example in the Explainer repository ↗](https://github.com/nums-ai/causilo-explainer#explain-one-prediction).

## Benchmarks

<a href="https://nums.world/blog/causilo-1-5/#predictive-performance">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/causilo-1-5-benchmark-overview-dark.png">
    <img alt="Overall Elo across ten benchmarks (left) and the TabArena Pareto frontiers with and without Causilo 1.5 (right)" src="docs/assets/causilo-1-5-benchmark-overview-wide.png">
  </picture>
</a>

<details>
<summary>Benchmark details and sources</summary>

| Group | Evaluation snapshots · Nov 26, 2026 (UTC) | Live leaderboards |
| --- | --- | --- |
| **General** | [TabArena](https://huggingface.co/nums-ai/causilo-1.5/blob/c2109e225b6cad0e827acf2e454c82fc550f5e7e/benchmarks/tabarena/leaderboard.csv) · [BeyondArena](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/leaderboard.csv) · [TALENT](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/talent/leaderboard.csv) · [ScoringBench](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/scoringbench/leaderboard.csv) | [TabArena](https://huggingface.co/spaces/TabArena/leaderboard) · [BeyondArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=beyondarena) · [TALENT](https://huggingface.co/spaces/LAMDA-Tabular/TALENT-leaderboard) · [ScoringBench](https://scoringbench.com/) |
| **Multimodal** | [STRABLE](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/strable/leaderboard.csv) · [MulTaBench Text](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/multabench-text/leaderboard.csv) · [MulTaBench Image](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/multabench-image/leaderboard.csv) | [STRABLE](https://gblayer.github.io/strable-leaderboard/) · [MulTaBench](https://huggingface.co/spaces/multabench/leaderboard) |
| **Scientific** | [RamanBench](https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench/blob/9daf8b9f9baf59bec2af85e83178ffe067d076ae/data/v1/leaderboard_all.csv) · [TabBench-Bio](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/tabbench-bio/leaderboard.csv) · [TabBioMed](https://huggingface.co/nums-ai/causilo-1.5/blob/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/tabbiomed/leaderboard-release.csv) | [RamanBench](https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench) · [TabBench-Bio](https://tabbench-bio.eu/) · [TabBioMed](https://huggingface.co/spaces/TabBioMed/leaderboard) |

**TabArena Pareto.** Figure 7 fits all four Causilo settings jointly with the benchmark reference pool, so its Elo values differ from the leaderboard row. Causilo was measured on an RTX PRO 6000 Blackwell with KV caching off. Peer runtimes use published TabArena estimates.

</details>

## Documentation

[Python inference](docs/inference.md) · [Checkpoints](docs/checkpoints.md) · [Examples](examples/)

## License

Code is licensed under [Apache-2.0](LICENSE).

Causilo 1.5 weights are licensed under the [Nums AI Model License](https://huggingface.co/nums-ai/causilo-1.5/blob/main/LICENSE).

## Citation

[Causilo 1.5 Technical Report](https://arxiv.org/abs/2612.08668)

```bibtex
@misc{jeong2026causilo15technicalreport,
  title={Causilo 1.5 Technical Report},
  author={Minho Jeong and Jinmo Lee and Yoonseop Choi and Gadisa Firisa and Jaeyoung Jang and Sangjoon Lee and Jongrak Park and Minyong Cho and Dooho Lee and Jaemin Yoo},
  year={2026},
  eprint={2612.08668},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.08668},
}
```

<details>
<summary>Causilo 1.0 citation</summary>

[Causilo 1.0 Technical Report](https://arxiv.org/abs/2609.22866)

```bibtex
@misc{cho2026causilotechnicalreport,
  title={Causilo Technical Report},
  author={Minyong Cho and Minho Jeong and Dooho Lee and Jinmo Lee and Jaemin Yoo},
  year={2026},
  eprint={2609.22866},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2609.22866},
}
```

</details>
