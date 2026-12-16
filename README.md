# PHM Personal Health Manager: Lab Report Interpretation and Health Advice with Qwen3.5-4B

**English** | [中文](README.zh-CN.md)

## Overview

PHM (Personal Health Manager) is an LLM fine-tuning and deployment project. Starting from Qwen3.5-4B, two models were fine-tuned separately with LoRA: a **vision-language (VL) model** that identifies abnormal indicators in lab report images, and a **text model** that generates health advice from those indicators. Both are served with vLLM and connected through FastAPI and a web page into one pipeline: upload a lab report image → identify abnormal indicators → generate health advice.

> Note: the training data is Chinese (cMedQA2 and Alibaba Tianchi lab reports), so the models take Chinese input and answer in Chinese.

```mermaid
graph LR
    A[User] --> B[Web page]
    B --> C[FastAPI report service]

    subgraph "Inference (vLLM)"
        D[Qwen3.5-4B VL model<br/>port 8001]
        E[Qwen3.5-4B text model<br/>port 8000]
    end

    C -->|1. Lab report image| D
    D --> H[Image analysis result]
    H -->|2. Abnormal indicators| C
    C -->|3. Abnormal indicators| E
    E --> I[Health advice]
    I -->|4. Health advice| C
    C --> B

    subgraph "Training data"
        K[Tianchi lab report images<br/>162 images]
        J[cMedQA2 doctor–patient Q&A<br/>~120k pairs]
    end

    K -.LoRA fine-tuning.-> D
    J -.LoRA fine-tuning.-> E
```

## Tech Stack

| Stage | Tools |
|---|---|
| Base model | Qwen3.5-4B |
| Fine-tuning | Unsloth + LoRA (r=32), TRL SFTTrainer |
| Evaluation | EvalScope (ROUGE / BLEU) |
| Inference | vLLM 0.19 (OpenAI-compatible API) |
| Service and front end | FastAPI + plain HTML/CSS/JavaScript |
| Hardware | AutoDL: RTX 5090 32GB (training, evaluation), RTX PRO 6000 96GB (dual-model serving) |

## Directory Structure

```
phm-medical-llm/
├── 1-training/                    # Model training and evaluation
│   ├── 1-prototype-image/         # Prototype screenshots
│   ├── 2-prepare-dataset/         # Dataset preparation
│   │   ├── prepare_dataset.py     # Raw dataset processing
│   │   ├── convert_to_evalscope_format.py
│   │   └── split_dataset.py       # Train/test split
│   ├── 3-eval-llm/                # LLM evaluation
│   │   ├── 1-eval/                # EvalScope evaluation
│   │   ├── 2-vllm/                # vLLM inference server
│   │   └── 3-app/                 # Evaluation result viewer
│   ├── 4-train-llm/               # Text model fine-tuning
│   ├── 5-train-vl/                # VL model fine-tuning
│   └── 6-vllm-vl/                 # VL model validation
│
└── 2-serving/                     # Deployment and application
    ├── 1-launch-vllm/             # vLLM launch scripts
    ├── 2-validation/              # Model validation
    │   └── test-img/              # Test images
    └── 3-service/                 # Lab report interpretation service
        ├── v1/                    # Basic file upload
        ├── v2/                    # Base64 image transfer
        ├── v3/                    # vLLM integration
        └── v4/                    # Full web UI
```

## Core Features

### 1. Lab Report Image Analysis (VL model)

Takes a lab report image and identifies abnormal indicators automatically:

```
Input: lab report image
    │
    ▼
VL model analyses the image
    │
    ▼
Output: "The following abnormal indicators were detected: ..."
```

### 2. Health Q&A (text model)

Fine-tuned on cMedQA2 doctor–patient Q&A to answer health questions:

```
Input: "Why does my stomach hurt?"
    │
    ▼
LLM health adviser
    │
    ▼
Output: "Based on the symptoms you describe, possible causes include..."
```

### 3. End-to-End Analysis

The VL and text models together provide a complete health analysis:

1. The user uploads a lab report image
2. The VL model identifies abnormal indicators
3. The text model generates health advice from those indicators
4. A full analysis report is returned

## Fine-Tuning Results

### Text model (cMedQA2 test set, 256 samples)

| Metric | Before | After | Change |
|---|---|---|---|
| ROUGE-L-F | 0.0178 | **0.1529** | ↑ ~8.6× |
| ROUGE-L-P | 0.0092 | 0.1752 | ↑ ~19× |
| ROUGE-L-R | 0.3930 | 0.1922 | ↓ (shorter answers, less coverage) |
| ROUGE-1-F | 0.0496 | 0.2041 | ↑ ~4.1× |
| BLEU-1 | 0.0088 | 0.1406 | ↑ ~16× |
| Avg. output length | 2,838 tokens | 1,098 tokens | ↓ 61% |
| Avg. response time | 27.8 s | 12.0 s | ↓ 57% |

The base model first produced a long reasoning trace — close to 3,000 tokens on average — giving high recall but precision under 1%. After fine-tuning it learned to answer briefly, the way a doctor would.

Training configuration: 3,000 steps, effective batch size 16 (~0.5 epoch), 4 h 9 min on an RTX 5090; loss fell from 4.1 to about 2.0.

### VL model (162 lab report images)

Trained for 3 epochs (33 steps) in 4 min 22 s on an RTX 5090; loss fell from 1.76 to 0.09. The original configuration of 16 epochs drove loss down to 0.0003 with clear overfitting, so training was reduced to 3 epochs.

## Problems Encountered and Solutions

### 1. Finding and fixing data leakage

The preprocessing script merged Q&A pairs with a `set`. Python string hashing is randomised on every run, so each run produced a different data order. The test set from my first run and the training set from my second run came from two different splits, and **212 of the 256 (83%)** evaluation questions turned out to be in the training set. I switched to a train and test set produced by the same split, re-ran the baseline, and confirmed zero overlap.

### 2. Fixing a chat template mismatch

When no template is specified, Unsloth's `apply_chat_template` defaults to the **Llama 3 format** (`<|start_header_id|>`, `<|eot_id|>`), while Qwen uses ChatML (`<|im_start|>`, `<|im_end|>`). Training and inference formats did not match, so garbage `<|eot_id|>` tokens appeared at the end of answers. I rebuilt the training text following Qwen's official template (including an empty `<think></think>`), and the fine-tuned output no longer shows the problem.

### 3. Speeding up evaluation 14.5×

The evaluation client sent requests one at a time, and vLLM `--max-num-seqs` was initially set to 2, so 256 samples were estimated to take 66 minutes. Based on the KV cache capacity reported in the vLLM logs, I raised both server concurrency and the client `eval_batch_size` to 32. Evaluation time dropped to **4 min 33 s**, overall throughput rose from ~157 tok/s to ~2,700 tok/s, and ROUGE scores were essentially unchanged.

### 4. VRAM allocation for dual-model serving

When deploying both models on a 32GB RTX 5090, the VL model failed to start; its log showed available KV cache of −0.01 GB. From the shortfall in two failed attempts, I worked out that the two models' weights plus warm-up peak came to about 27GB, close to the card's limit. I moved to a 96GB RTX PRO 6000, with each service using 45% of VRAM.

## Fine-Tuned Models (published on ModelScope)

| Model | Link |
|---|---|
| Text model | https://www.modelscope.cn/models/JingweiYang/phm-qwen35-4b-med-llm |
| VL model | https://www.modelscope.cn/models/JingweiYang/phm-qwen35-4b-med-vl |


## Disclaimer

- This is a learning project in LLM fine-tuning and deployment. Model output **is not medical advice** and cannot replace diagnosis by a qualified doctor.
- The models can make mistakes in recognition and judgement. Training data comes from the public cMedQA2 dataset and the Alibaba Cloud Tianchi lab report dataset, and some labels may be wrong.
