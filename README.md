<p align="center">
  <img src="./assets/banner.svg" alt="Navya Kumar: efficient ML and ML systems" width="100%">
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/YOUR-LINKEDIN/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
  <a href="mailto:YOUR-EMAIL"><img src="https://img.shields.io/badge/Email-EA4335?style=flat&logo=gmail&logoColor=white" alt="Email"></a>
</p>

## 🚀 Featured projects

### 🔍 [qwen3-vl-efficiency](https://github.com/22navyakumar/qwen3-vl-efficiency): KV-cache compression for vision-language models

<a href="https://github.com/22navyakumar/qwen3-vl-efficiency"><img src="./assets/qwen-kv.svg" alt="Prefill latency on MMMU: 127 ms without compression, 373 ms for H2O at cr 0, 186 ms for H2O at cr 0.5. Accuracy change at 50% compression: H2O +1.2 pp, PyramidKV +0.7, SnapKV -1.3, StreamingLLM -4.2." width="100%"></a>

Benchmarked training-free KV-cache compression (H2O, SnapKV, StreamingLLM, PyramidKV, modality-aware H2O) on Qwen3-VL-4B. **Takeaway:** compression is mostly accuracy-neutral, but the prefill speedups people quote are largely the method recovering its own overhead.
`PyTorch` `transformers` `kvpress` `Slurm`

### ⚡ [workload-aware-tensorRT](https://github.com/22navyakumar/workload-aware-tensorRT): when does graph partitioning hurt inference?

<a href="https://github.com/22navyakumar/workload-aware-tensorRT"><img src="./assets/tensorrt-partitioning.svg" alt="DistilBERT latency at batch 1 x 128: PyTorch eager 3.84 ms, single TensorRT engine 0.59 ms, GELU fallback 1.87 ms, attention fallback 2.48 ms, LayerNorm fallback 2.87 ms." width="100%"></a>

My part of this four-person team project was the graph-partitioning experiment (E1). A single TensorRT engine is **6.6× faster** than PyTorch eager. Every TensorRT↔PyTorch boundary adds cost, and the number of boundaries tracks latency closely (Spearman 0.93).
`Torch-TensorRT` `TensorRT` `Nsight` `FP16`

### 🔐 [Sumcheck](https://github.com/Srijan1972/Sumcheck): accelerating zero-knowledge proof kernels in JAX

<a href="https://github.com/Srijan1972/Sumcheck"><img src="./assets/sumcheck-speedup.svg" alt="Sum-Check prover latency at 16 variables on CPU, original vs optimized: a 0.68 to 0.20 ms (3.4x), a*b 2.12 to 0.32 ms (6.6x), a*b+c 3.43 to 0.39 ms (8.8x), a*b*c 4.28 to 0.45 ms (9.5x)." width="100%"></a>

A team project (ECE-GY 9413, with Srijan Gupta and Vanshika Bagaria) to optimize the Sum-Check prover and the Number Theoretic Transform for CPU, GPU and TPU. I rewrote the 32-bit Sum-Check prover: one vectorized tensor for all evaluation points, an additive trick that removes the modular multiplies, and a single fused 64-bit reduction. That made it **up to 9.5× faster**, and all 60/60 test cases pass. Team results: a **510×** CPU-to-GPU speedup for Sum-Check, and an NTT that runs in **161 µs** at batch 48, N = 2¹⁶.
`JAX` `XLA` `CUDA GPU` `TPU` `modular arithmetic`

### ☁️ [aesthetic_hub](https://github.com/22navyakumar/aesthetic_hub): MLOps platform for an ML photo-ranking system

<a href="https://github.com/22navyakumar/aesthetic_hub"><img src="./assets/aesthetic-hub-architecture.svg" alt="Architecture: Terraform and Ansible provision a Kubernetes cluster running Immich; Argo Workflows train and evaluate models tracked in MLflow and MinIO; ArgoCD and Helm roll out staging, canary and production; Prometheus, Alertmanager and Grafana monitor the cluster." width="100%"></a>

The full platform for an ML photo-ranking system: infrastructure as code, GitOps model delivery with a 10% canary, autoscaling and monitoring.
`Kubernetes` `Terraform` `Ansible` `ArgoCD` `Helm` `MLflow` `Prometheus` `Grafana`

### 🧲 Active Matter JEPA: preventing representation collapse *(team project, NYU Deep Learning, in progress)*

Diagnosing representation collapse in Joint-Embedding Predictive Architectures trained on physics simulations ([`active_matter`](https://huggingface.co/datasets/polymathic-ai/active_matter), The Well). We compare the VICReg and SIGReg baselines and design a new anti-collapse regularizer. The frozen encoder is judged by how well a linear probe and kNN recover the hidden physical parameters.
`PyTorch` `self-supervised learning` `W&B` `HPC`

## 🛠️ Tech stack

**ML:**
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=black)
![JAX](https://img.shields.io/badge/JAX-A8B9CC?style=flat&logo=google&logoColor=black)
![TensorRT](https://img.shields.io/badge/TensorRT-76B900?style=flat&logo=nvidia&logoColor=white)
![Weights & Biases](https://img.shields.io/badge/W%26B-FFBE00?style=flat&logo=weightsandbiases&logoColor=black)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)

**Infra:**
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat&logo=kubernetes&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-844FBA?style=flat&logo=terraform&logoColor=white)
![Ansible](https://img.shields.io/badge/Ansible-EE0000?style=flat&logo=ansible&logoColor=white)
![Argo](https://img.shields.io/badge/Argo-EF7B4D?style=flat&logo=argo&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=flat&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=flat&logo=grafana&logoColor=white)
![Slurm / HPC](https://img.shields.io/badge/Slurm%20%2F%20HPC-4B5563?style=flat&logo=linux&logoColor=white)

## 📫 Get in touch
Open to ML / ML-systems internships and research collaborations. Reach me on [LinkedIn](https://www.linkedin.com/in/YOUR-LINKEDIN/) or by email.
