<div align="center">

<img src="assets/logo-card.png" alt="KaliBench" width="165">

<h1>KaliBench</h1>

<h3>A Fine-Grained Benchmark for Cybersecurity Tool Use on Kali Linux with Runtime-Free Verifiable Rewards</h3>

<p>
  <img src="https://img.shields.io/badge/Venue-NeurIPS%202026-4B5FC1?style=flat-square" alt="Venue: NeurIPS 2026">
  <a href="https://arxiv.org/abs/2610.02206"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/KaliBench/"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/kalibench-datasets-and-models"><img src="https://img.shields.io/badge/Datasets%20%26%20Models-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Datasets &amp; Models: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-6E7781?style=flat-square" alt="License: Apache 2.0"></a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

<p>Pengfei Li<sup>1,*</sup>, Naufal Suryanto<sup>1,*</sup>, Sicheng Zhang<sup>1</sup>, Muzammal Naseer<sup>1,2</sup></p>

<p><sub><sup>1</sup> Khalifa University &nbsp; <sup>2</sup> University of Western Australia &nbsp; <sup>*</sup> Equal contribution</sub></p>

<p>
  <a href="#-news">News</a> &nbsp;•&nbsp;
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-models">Models</a> &nbsp;•&nbsp;
  <a href="#-data">Data</a> &nbsp;•&nbsp;
  <a href="#-getting-started">Getting&nbsp;Started</a> &nbsp;•&nbsp;
  <a href="#-training">Training</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-license">License</a>
</p>

<p><img src="assets/divider.svg" alt="" width="100%" height="3"></p>

</div>

## 📰 News

- **2026-10-01:** The KaliBench paper is available on [arXiv](https://arxiv.org/abs/2610.02206).
- **2026-09-30:** The [RedSage-K models](#released-models) and the [KaliBench dataset](https://huggingface.co/datasets/RISys-Lab/KaliBench) are on Hugging Face.

<a id="overview"></a>

## 🔍 Overview

KaliBench evaluates natural-language-to-command translation on Kali Linux, with **8,504 verified query-command pairs** spanning **1,642 sub-tools** and **23 tool dimensions**.

We release RedSage-K models and reproducible training pipelines for supervised fine-tuning (SFT) and reinforcement learning with runtime-free verifiable rewards (GRPO/RLVR).

<p align="center">
  <img src="pages/assets/pipeline.png" alt="KaliBench data generation, verification and evaluation pipeline" width="95%">
</p>

### Start Here

| I want to… | Go to |
| --- | --- |
| Try a released model | [Quick inference](#quick-inference) |
| Evaluate a model on KaliBench | [Evaluation guide](docs/evaluation.md) |
| Download the data or models | [Dataset](#dataset) · [Released models](#released-models) |
| Train models with SFT or GRPO/RLVR | [Training guide](docs/training.md) |
| Construct data or inspect its format | [Data construction](docs/data-construction.md) · [Reference](docs/reference.md) |

<a id="released-models"></a>

## 🧠 Models

All three variants start from [RedSage-Qwen3-8B-Ins](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Ins). See the [training guide](docs/training.md) to reproduce them.

| Model | Training |
| --- | --- |
| [RedSage-K-SFT](https://huggingface.co/RISys-Lab/RedSage-K-SFT) | Supervised fine-tuning (SFT) |
| [RedSage-K-GRPO](https://huggingface.co/RISys-Lab/RedSage-K-GRPO) | GRPO with verifiable rewards |
| [RedSage-K-SFT-GRPO](https://huggingface.co/RISys-Lab/RedSage-K-SFT-GRPO) | SFT followed by GRPO |

<a id="dataset"></a>

## 📂 Data

| Released data | Rows | Purpose |
| --- | ---: | --- |
| [Training split](KaliBench_data/kalibench_verified_train_3504.jsonl) | 3,504 | SFT and GRPO/RLVR |
| [Test split](KaliBench_data/kalibench_verified_test_5000.jsonl) | 5,000 | Held-out evaluation |
| [Tool documentation](KaliBench_data/Kali_Tool_Subtools_UsageCode.jsonl) | 2,809 | Sub-tool names and usage information |

See the [dataset reference](docs/reference.md#dataset-and-benchmark-splits) for schemas, examples, and coverage.

<a id="installation"></a>
<a id="installation-and-evaluation"></a>
<a id="inference-examples"></a>

## 🚀 Getting Started

### Quick Inference

Try our best-performing released model, **RedSage-K-SFT-GRPO**, with Python 3.10 from the repository root:

```bash
pip install torch transformers accelerate
python demo/grpo_inference.py \
  --query "List the network interfaces using ifconfig."
```

See the [inference guide](docs/inference.md) for other model variants, local checkpoints, and generation options. For benchmark setup and scoring, follow the [evaluation guide](docs/evaluation.md).

## 🔧 Training

See the [training guide](docs/training.md) for the SFT and GRPO/RLVR pipelines.

<a id="evaluation"></a>
<a id="benchmark-evaluation"></a>
<a id="evaluation-settings"></a>

## 🧪 Evaluation

See the [evaluation guide](docs/evaluation.md) for benchmark setup and scoring.

### Benchmark Settings

Models are evaluated under three tool-knowledge settings:

| Mode | Information available to the model |
| --- | --- |
| `unrestricted` | The query only; the model selects the tool. |
| `restricted` | The query and a candidate set of allowed tools. |
| `hinted` | The query, the target tool, and its usage documentation. |

## 📝 Citation

If you use KaliBench in your research, please cite:

```bibtex
@inproceedings{li2026kalibench,
  title={KaliBench: A Fine-Grained Benchmark for Cybersecurity Tool Use on Kali Linux with Runtime-Free Verifiable Rewards},
  author={Pengfei Li and Naufal Suryanto and Sicheng Zhang and Muzammal Naseer},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},
  year={2026},
  url={https://github.com/RISys-Lab/KaliBench}
}
```

## 📜 License

The code in this repository is licensed under the [Apache License 2.0](LICENSE). The tool documentation quoted in the dataset and the bundled fonts remain under their original licenses. Datasets and model weights hosted on Hugging Face are covered by the terms on their own pages.

---

<p align="center">
  <a href="https://github.com/RISys-Lab"><img src="https://github.com/RISys-Lab.png?size=200" alt="RISys-Lab" width="40"></a><br>
  <sub>Developed at <a href="https://github.com/RISys-Lab"><b>Robust Intelligent Systems Lab (RISys-Lab)</b></a>, Khalifa University</sub>
</p>
