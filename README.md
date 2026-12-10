<h1 align="center">Intent Speaks Louder:<br>Controllable User Simulation Beyond Response Imitation</h1>

<p align="center">
  <strong>User Intent-Directive Alignment (UserIDA)</strong>
</p>

<p align="center">
  <strong>AAAI 2027 Main Technical Track</strong> · Poster presentation
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.09420"><img src="https://img.shields.io/badge/arXiv-2608.09420-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://github.com/ptwang773/UserIDA"><img src="https://img.shields.io/badge/Code-UserIDA-181717?logo=github&logoColor=white" alt="Code"></a>
  <a href="https://huggingface.co/datasets/wangkevin02/LMSYS-USP"><img src="https://img.shields.io/badge/Dataset-LMSYS--USP-FFD21E?logo=huggingface&logoColor=black" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4CAF50" alt="License"></a>
</p>

This repository contains the official implementation of **UserIDA**, a
controllable user-simulation framework that separates *which interaction intent
the next user turn should realize* from *how that intent is naturally
expressed*. UserIDA combines a canonical six-way intent interface,
directive-conditioned supervised fine-tuning, and intent-calibrated policy
optimization to improve functional controllability while preserving semantic
fidelity, personal style, and dialogue coherence.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="UserIDA framework: canonical intent annotation, intent supervised fine-tuning, and intent-calibrated policy optimization.">
</p>

## 🔥 News

- **[2026-12]** UserIDA was accepted to the AAAI 2027 Main Technical Track
  and will be presented as a poster.

- **[2026-08]** Initial public release of the Intent-SFT, intent-calibrated
  policy-optimization, and directive-conditioned inference code.
- **[2026-08]** Paper released on
  [arXiv](https://arxiv.org/abs/2608.09420).

## 📦 Resources and Data

| Resource | Description |
| --- | --- |
| [Paper](https://arxiv.org/abs/2608.09420) | *Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation*. |
| [LMSYS-USP](https://huggingface.co/datasets/wangkevin02/LMSYS-USP) | Public source corpus of profile-augmented human--LLM conversations derived from LMSYS-Chat-1M. |
| [`data/samples.jsonl`](data/samples.jsonl) | Six compact turn-level examples, one for each canonical interaction intent. |
| [`config.json`](config.json) | Central configuration for Intent-SFT, policy optimization, rewards, and inference. |

The LMSYS-USP conversation-level partitions contain **87,882 training**,
**4,626 validation**, and **2,366 test** conversations, for **94,874
conversations** in total. We expand each conversation into next-user-turn
prediction instances. After excluding turns labeled `AMBIGUOUS`, the resulting
data contain **444,635 training**, **27,778 validation**, and **9,233 test**
turns.

Each JSONL record follows this schema:

```json
{
  "id": "sample-002",
  "profile": "A short implicit user profile.",
  "history": [
    {"role": "user", "content": "Earlier user turn."},
    {"role": "assistant", "content": "Latest assistant turn."}
  ],
  "intent": "AMEND",
  "target_user_turn": "The observed next user turn."
}
```

The repository ships compact examples rather than the full intent-labeled
corpus. Other dialogue corpora can be used after conversion to the same
per-user-turn schema and annotation with the intent protocol described in the
paper.

## 🧭 Method Overview

UserIDA has three stages:

1. **Canonical Intent Annotation.** Each observed user turn is assigned one
   primary local interaction intent from a six-way taxonomy.
2. **Intent Supervised Fine-tuning.** A turn-local intent directive conditions
   next-user-turn generation, while loss is applied only to the observed target
   user turn and its end-of-turn token.
3. **Intent-Calibrated Policy Optimization.** Within each rollout group,
   intent-violating candidates are demoted below intent-compliant alternatives,
   while response-quality rewards continue to rank valid generations.

| Intent | Local interaction function |
| --- | --- |
| `INITIATE` | Start a new top-level goal, request, question, or dialogue thread. |
| `AMEND` | Continue, refine, or update an existing task or procedure. |
| `SUPPLY` | Provide information, evidence, values, or a choice without opening a new processing task. |
| `REPAIR` | Explicitly correct or challenge a mismatch in the previous assistant response. |
| `SET_REGISTER` | Set or invoke a role, protocol, tone, register, or behavior mode. |
| `GROUND_ACCEPT` | Greet, acknowledge, accept, continue without constraints, or close the interaction. |

Refer to the paper for the complete method, intent taxonomy and annotation
protocol, Intent-SFT objective, intent-calibrated relative reward, data
construction, and evaluation design.

## 🚀 Quick Start

### 1. Environment

Python 3.10 or 3.11 and a CUDA-capable PyTorch installation are recommended.
Install the PyTorch build matching the local CUDA driver, followed by the
remaining dependencies:

```bash
conda create -n userida python=3.10 -y
conda activate userida

pip install torch
pip install -r requirements.txt
pip install vllm
```

### 2. Configuration

Edit [`config.json`](config.json) and set:

- `model.base_model` to the base-model checkpoint;
- `data.train_file` to the prepared intent-labeled JSONL file; and
- `rl.reward.url` to the frozen scorer service.

All optimization, LoRA, reward, and decoding settings are centralized in this
file.

### 3. Intent-SFT

Intent-SFT inserts a turn-local system directive and masks all tokens except
the target user turn and its end-of-turn token:

```bash
torchrun --nproc_per_node=4 train_sft.py --config config.json
```

Merge the learned LoRA adapter with the base model before starting rollout
generation:

```bash
python train_sft.py --config config.json --merge-only
```

### 4. Intent-Calibrated Policy Optimization

The policy-optimization stage uses a frozen scorer that returns semantic
similarity, style similarity, AI-likeness, and the realized interaction intent
for each sampled user turn. Start TRL's vLLM server on the merged Intent-SFT
model:

```bash
CUDA_VISIBLE_DEVICES=0 trl vllm-serve \
  --model outputs/sft_merged \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu_memory_utilization 0.85 \
  --max_model_len 8192 \
  --enable_prefix_caching true
```

After starting the frozen scorer at the URL configured in `config.json`, run
policy optimization on the remaining GPUs:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 accelerate launch --num_processes 3 \
  train_rl.py --config config.json
```

### 5. Inference

Generate directive-conditioned next-user turns with the complete UserIDA
model:

```bash
python inference.py --config config.json --limit 6
```

Run the supervised model without the policy adapter:

```bash
python inference.py --config config.json --limit 6 --sft-only
```

Predictions are written to the output file configured under `inference` in
`config.json`.

## 🗂️ Repository Layout

```text
.
├── assets/
│   └── framework.png          # UserIDA method overview
├── data/
│   └── samples.jsonl          # six intent-conditioned examples
├── userida/
│   ├── chat_template.jinja    # LLaMA-3 user-simulator chat template
│   ├── prompts.py             # intent directives and prompt construction
│   ├── data.py                # target-only Intent-SFT dataset and collator
│   └── reward.py              # frozen scorer client and intent calibration
├── config.json                # centralized experiment configuration
├── train_sft.py               # Intent-SFT
├── train_rl.py                # intent-calibrated policy optimization
├── inference.py               # directive-conditioned generation
└── requirements.txt
```

## 🔁 Reproducibility

This repository provides the core training, reward-client, and inference paths
together with representative records that exercise the complete intent
interface. Model weights, the full intent-labeled corpus, the annotation
service, and the frozen scorer service are not included. The paper describes
the corresponding annotation protocol, data construction, model settings, and
evaluation procedure.

## 📄 License

The code is released under the [Apache License 2.0](LICENSE).

## 📖 Citation

```bibtex
@article{wang2026userida,
  title={Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation},
  author={Wang, Bo and Zhang, Ruixing and Liu, Yunqi and Zhang, Yang and Han, Liangzhe and Zhu, Tongyu and Sun, Leilei},
  journal={arXiv preprint arXiv:2608.09420},
  year={2026}
}
```
