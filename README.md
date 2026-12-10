<p align="center">
  <img src="./assets/banner.svg" alt="Navya Kumar: ML inference and performance engineering" width="100%">
</p>

<p align="center">
  <a href="https://www.linkedin.com/in/YOUR-LINKEDIN/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white" alt="LinkedIn"></a>
  <a href="mailto:YOUR-EMAIL"><img src="https://img.shields.io/badge/Email-EA4335?style=flat&logo=gmail&logoColor=white" alt="Email"></a>
</p>

I work on making models cheaper and faster to run: compiling graphs for inference, compressing KV caches and writing accelerator kernels in JAX. Above all, I measure carefully enough to tell a real speedup from an artifact.

<img src="./assets/highlights.svg" alt="6.6x faster than PyTorch eager with a single TensorRT engine; 9.5x faster Sum-Check prover; 510x CPU to GPU speedup; H2O KV compression gives 1.5x slower prefill than no compression." width="100%">

## 🚀 Inference projects

### 🔍 [qwen3-vl-efficiency](https://github.com/22navyakumar/qwen3-vl-efficiency): do KV-cache compression speedups hold up?

<a href="https://github.com/22navyakumar/qwen3-vl-efficiency"><img src="./assets/qwen-kv.svg" alt="Prefill latency on MMMU: 127 ms without compression, 373 ms for H2O at cr 0, 186 ms for H2O at cr 0.5. Accuracy change at 50% compression: H2O +1.2 pp, PyramidKV +0.7, SnapKV -1.3, StreamingLLM -4.2." width="100%"></a>

My part of the team project [cache-me-if-you-can](https://github.com/anokhimehta/cache-me-if-you-can), which makes Qwen3-VL inference cheaper. It's an 84-run sweep of training-free KV-cache eviction (H2O, SnapKV, StreamingLLM, PyramidKV, modality-aware H2O) on Qwen3-VL-4B, run on an A100. Compression is mostly accuracy-neutral. But H2O's "2× prefill speedup" only pays back the attention-statistics overhead it adds itself: at 50% compression it is still about 1.5× slower than not compressing.
`PyTorch` `transformers` `kvpress` `Slurm`

### ⚡ [workload-aware-tensorRT](https://github.com/22navyakumar/workload-aware-tensorRT): what does graph partitioning cost in Torch-TensorRT?

<a href="https://github.com/22navyakumar/workload-aware-tensorRT"><img src="./assets/tensorrt-partitioning.svg" alt="DistilBERT latency at batch 1 x 128: PyTorch eager 3.84 ms, single TensorRT engine 0.59 ms, GELU fallback 1.87 ms, attention fallback 2.48 ms, LayerNorm fallback 2.87 ms." width="100%"></a>

I owned the graph-partitioning experiment in this four-person project. I swept `min_block_size`, the partitioner and forced op fallbacks across 22 configs, mapped every TensorRT/PyTorch region, and timed each config on an A100. A single engine is 6.6× faster than eager. Each boundary adds cost (Spearman 0.93 between boundary count and latency). The team then showed that one tuned CUDA Graphs config stays within 0.5% of the best on every held-out batch × sequence shape.
`Torch-TensorRT` `TensorRT` `CUDA Graphs` `FP16` `A100`

### 🎯 [llm-strategy-shift-detection](https://github.com/22navyakumar/llm-strategy-shift-detection): game-theoretic scheduling for multi-tenant LLM serving

<a href="https://github.com/22navyakumar/llm-strategy-shift-detection"><img src="./assets/scheduler-slo.svg" alt="SLO attainment per tenant at 1.5x load for six schedulers: FCFS, static priority, weighted fair, DRF, equal partition and Nash bargaining. Nash bargaining reaches 88% for chat, 30% for code and 52% for batch at 766 output tokens per second." width="100%"></a>

When chat, coding-assistant and batch tenants share one GPU, who gets served? I built a continuous-batching simulator with KV-cache admission and roofline-derived A100 / Llama-2-7B costs. I then implemented a weighted Nash-bargaining scheduler (an exact water-filling solver, under 2 µs per iteration) and compared it against FCFS, priority, weighted fair sharing, DRF and an equal partition. One finding: without preemption, *reserving* capacity matters more than *ordering* requests. Next: experiments where tenants misreport their needs. *(NYU ECE-GY 6263 Game Theory · simulator results, not a production engine)*
`Python` `continuous batching` `KV-cache admission` `SLOs` `Nash bargaining` `DRF`

### 🔐 [Sumcheck](https://github.com/Srijan1972/Sumcheck): zero-knowledge proof kernels in JAX on CPU, GPU and TPU

<a href="https://github.com/Srijan1972/Sumcheck"><img src="./assets/sumcheck-speedup.svg" alt="Sum-Check prover latency at 16 variables on CPU, original vs optimized: a 0.68 to 0.20 ms (3.4x), a*b 2.12 to 0.32 ms (6.6x), a*b+c 3.43 to 0.39 ms (8.8x), a*b*c 4.28 to 0.45 ms (9.5x)." width="100%"></a>

A team project (ECE-GY 9413, with Srijan Gupta and Vanshika Bagaria). I rewrote the 32-bit Sum-Check prover in three steps: all evaluation points go in one vectorized tensor, an additive trick removes the modular multiplies, and one fused 64-bit reduction replaces a 19-level tree of modular adds. It became **up to 9.5× faster**, with 60/60 test cases passing. Team results: a **510×** CPU-to-GPU speedup for Sum-Check, and an NTT that runs in **161 µs** at batch 48, N = 2¹⁶.
`JAX` `XLA` `GPU` `TPU v6e` `modular arithmetic`

### ☁️ [aesthetic_hub](https://github.com/22navyakumar/aesthetic_hub): serving and MLOps platform on Kubernetes

<a href="https://github.com/22navyakumar/aesthetic_hub"><img src="./assets/aesthetic-hub-architecture.svg" alt="Architecture: Terraform and Ansible provision a Kubernetes cluster running Immich; Argo Workflows train and evaluate models tracked in MLflow and MinIO; ArgoCD and Helm roll out staging, canary and production; Prometheus, Alertmanager and Grafana monitor the cluster." width="100%"></a>

ONNX models served on Triton, with GitOps rollout through staging → 10% canary → production, autoscaling, and Prometheus/Grafana monitoring. Everything is provisioned from code with Terraform and Ansible.
`Triton` `ONNX` `Kubernetes` `ArgoCD` `Helm` `MLflow` `Prometheus` `Grafana` `Terraform`

## 📝 Field notes: what the measurements showed

- **A partitioned graph costs you launch overhead, not GPU work.** PyTorch eager takes about 3.2 to 4.1 ms on DistilBERT at almost every shape we tested, and each PyTorch fallback region brings part of that fixed cost back. CUDA Graphs makes a GELU-partitioned model 1.6× faster and a LayerNorm-partitioned one 2.3× faster.
- **Fewer boundaries isn't automatically faster.** With LayerNorm forced to PyTorch, a larger `min_block_size` halved the boundaries (25 → 13) but ran slower (2.87 → 3.05 ms), because it pushed 24 more ops out of TensorRT.
- **Which op falls back matters as much as how many boundaries it creates.** GELU and attention fallbacks produce the same partition structure. Attention is still 0.6 ms slower, because it loses TensorRT's fused SDPA kernel.
- **Check what a speedup is relative to.** KV-eviction methods that collect attention statistics slow down prefill first, then claw part of it back. Measured against a cheap baseline, H2O never breaks even on prefill.
- **For a 4B VLM at batch size 1, the KV cache isn't the memory problem.** Even at 70% compression, peak memory falls by at most 7.8%, because the vision encoder and prefill activations dominate.
- **Warm the GPU up before timing sub-millisecond kernels.** After an idle spell, the first timed repeats came out about 20% slow. A 2-second settle under load fixed it.
- **Fixed-function hardware has cliffs.** On TPU, NTT latency jumped about 10× from N = 2¹⁶ to 2¹⁸ even though the work grew only 4.5×. This lines up with the 256 × 256 matrix unit's capacity.

**How I benchmark:**
- warm-up plus a GPU settle period before timing;
- the median of 5 repeats of 100 iterations;
- a measured noise floor (about 0.7%), so I don't report differences under 1%;
- outputs checked against eager (cosine similarity ≥ 0.9999);
- confidence intervals on accuracy deltas.

## 🧲 Also working on

**[wse-linalg-kernels](https://github.com/22navyakumar/wse-linalg-kernels)** *(early stage)*: distributed GEMV, GEMM (SUMMA) and softmax kernels for the Cerebras Wafer-Scale Engine, written in CSL. It comes with `wsekit`, a latency/bandwidth model of the PE mesh used to search the design space before running anything: reduction topology (chain, bidirectional or tree), SUMMA panel width, double buffering, and two-pass vs online softmax. The model checks numerics against NumPy (105 tests). Next step: run the kernels on the SDK's cycle-accurate simulator and calibrate the model against those measurements.
`CSL` `Cerebras WSE` `dataflow` `performance modelling`

**Active Matter JEPA** *(team project, NYU Deep Learning)*: studying representation collapse in Joint-Embedding Predictive Architectures trained on physics simulations ([`active_matter`](https://huggingface.co/datasets/polymathic-ai/active_matter), The Well). We're designing a new anti-collapse regularizer.

## 🛠️ Stack

**Inference & kernels:**
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-76B900?style=flat&logo=nvidia&logoColor=white)
![CUDA Graphs](https://img.shields.io/badge/CUDA%20Graphs-76B900?style=flat&logo=nvidia&logoColor=white)
![JAX](https://img.shields.io/badge/JAX%20%2F%20XLA-A8B9CC?style=flat&logo=google&logoColor=black)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black)
![ONNX](https://img.shields.io/badge/ONNX-005CED?style=flat&logo=onnx&logoColor=white)
![Triton](https://img.shields.io/badge/Triton%20Inference%20Server-76B900?style=flat&logo=nvidia&logoColor=white)

**Hardware:** NVIDIA A100 · RTX PRO 6000 · Google TPU v6e · Slurm HPC clusters

**Platform:**
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?style=flat&logo=kubernetes&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-844FBA?style=flat&logo=terraform&logoColor=white)
![Argo](https://img.shields.io/badge/Argo-EF7B4D?style=flat&logo=argo&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=flat&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=flat&logo=grafana&logoColor=white)

## 📫 Get in touch
I'm looking for ML inference and performance engineering roles. Reach me on [LinkedIn](https://www.linkedin.com/in/YOUR-LINKEDIN/) or by email.
