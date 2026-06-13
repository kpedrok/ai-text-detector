# Roadmap

Where this goes from "working demo" to "service teachers rely on".
Ordered by horizon; within each, roughly by value-per-effort.

## v1.1 — Hardening (make the current thing trustworthy)

- [ ] **Re-fit calibration at scale on a GPU box** — 10k+ docs instead of 1,200.
      Features are cached (`data/feature_cache_*.jsonl`), so refits are
      incremental. Add 2025/26-era generators (Claude, Gemini, Llama-3+) and
      genuinely human student-essay corpora (PERSUADE 2.0, ASAP, BAWE) — HC3
      humans are Reddit/wiki answerers, not students.
      *Where:* RunPod/Modal RTX 4090 (~$0.35–0.70/hr, ≈$0.50/refit) or NVIDIA
      Brev if you prefer one-click provisioning (slight markup, same GPUs).
      AWS g6.xlarge ($0.81/hr + EBS/ECR friction) only if credits make it free.
- [ ] **Published bias audit** — measure and publish FPR on non-native English
      writing (e.g. TOEFL11 corpus) per length bucket. The caveat currently
      asserts the bias; the eval should quantify it. Gate releases on it.
- [ ] **CI pipeline** — GitHub Actions: pytest + ruff + mypy + golden test on PR;
      Docker build + `-m slow` smoke on main. The repo has the gates, nothing
      enforces them yet.
- [ ] **Redis-backed rate limiting** — current slowapi limiter is per-replica;
      multi-replica deployments need shared counters (slowapi supports Redis
      storage; `REDIS_URL` is already plumbed).
- [ ] **Observability** — structured JSON logs, Prometheus `/metrics` (latency
      histograms, band distribution, cache hit rate). Band-distribution drift is
      the early-warning signal that a new model family is fooling the ensemble.
- [ ] **Batch endpoint** — `POST /v1/detect/batch` (sync, ≤20 docs) for
      grade-a-stack-of-essays workflows; window batching already exists.

## v2 — Scale & deployment (serve real traffic)

- [ ] **Split inference from the API** — queue + worker pool (arq or Ray Serve)
      behind the existing `Detector` protocol seam
      (`app/detectors/__init__.py`); API pods stay tiny and stateless, workers
      get GPUs and autoscale on queue depth. Async job API
      (`POST /v1/jobs` → poll/webhook) for large batches.
- [ ] **GPU serving + `medium` profile default** — Qwen2.5-1.5B pair on a T4/A10
      cuts latency to ~150-500 ms and improves separation; quantized (4-bit)
      `large` profile as a quality tier.
- [ ] **Deployment recipes** — tiered docs + IaC (researched 2026-06; optimized
      for cheap + low-maintenance):
      - *Pilot (recommended)*: one Hetzner VPS (CPX31/CAX31, 4 vCPU/8 GB,
        ~€8/mo flat) running `docker compose up -d` — CPU `small` profile,
        always warm, deploy = `git pull && compose up -d --build`. Add a
        compose variant that mounts weights as a volume instead of baking the
        15 GB image. Free-tier option: Oracle Cloud Always Free ARM
        (4 cores/24 GB) if signup cooperates.
      - *GPU serving*: RunPod Serverless workers (per-second billing,
        scale-to-zero, fits bursty teacher traffic) behind the `Detector`
        seam; Modal as the Python-native alternative.
      - *AWS path* (only with credits or a compliance mandate): g4dn.xlarge
        T4 at $0.526/hr (~$385/mo always-on) is the cheapest sane GPU box;
        SageMaker *async* endpoints with `MinCapacity=0` are the only
        scale-to-zero GPU option (serverless inference is CPU-only) at a
        ~40% managed premium + IAM/VPC/ECR overhead. ~5× Hetzner's cost for
        CPU serving with no maintenance win at this scale.
      - *NVIDIA platforms — evaluated, not adopted*: DGX Cloud is enterprise-
        scale (and NVIDIA itself deprioritized it in 2026 in favor of the
        Lepton marketplace); DGX Cloud Lepton brokers the same providers
        (Lambda, CoreWeave, Nebius…) we'd use directly — useful when hunting
        scarce big GPUs, indirection for a single-GPU job; Brev is a
        convenient one-click GPU launcher (fine for refits/experiments,
        slight markup). NIM targets NVIDIA-packaged models, not custom
        ensembles like ours.
- [ ] **Key management & metering** — replace env-var keys with DB-backed issue/
      revoke + per-key quotas and usage metering (the billing hook if this is
      ever sold).
- [ ] **Calibration registry + shadow deploys** — version every artifact, run
      candidate calibrations in shadow against live traffic, compare band
      distributions before promoting. `model_versions` in the response already
      supports auditability.
- [ ] **SLOs + load testing** — p95 < 1 s (GPU) / < 6 s (CPU) at the rate limit;
      k6/locust suite in CI.

## Product — serving teachers (not just an API)

- [ ] **Minimal teacher UI** — paste essay → highlighted sentences + band +
      plain-language explanation, caveats prominent, printable. Single static
      page against the existing API; this is what makes it usable by
      non-developers.
- [ ] **File ingestion** — .docx/.pdf upload (text extraction server-side) on
      both API and UI.
- [ ] **Class batch reports** — upload N essays → report ranked by probability
      with uncertainty shown, never a red/green verdict list.
- [ ] **LMS integration** — LTI 1.3 tool (Canvas, Moodle, Schoology) and Google
      Classroom add-on; this is where teachers actually live.
- [ ] **Writing-history comparison** — long-term: authorship verification
      ("does this match the student's previous writing?") is more defensible
      than AI detection and sidesteps the arms race. Needs per-student opt-in
      corpus storage — significant privacy design.
- [ ] **Client SDKs** — generate TS + Python clients from the OpenAPI schema.

## Detection quality (continuous, never "done")

- [ ] **Dataset refresh pipeline** — monthly job: sample fresh generations from
      current frontier models, refit, eval-gate (AUROC/FPR thresholds), publish
      new calibration. Detection decays; this is the maintenance contract.
- [ ] **Full homoglyph/confusables normalization** — Unicode confusables map
      (the current NFKC pass catches only some); add a "suspicious unicode"
      signal to the response.
- [ ] **Per-domain calibration** — essays vs creative writing vs lab reports
      score differently; domain-conditional thresholds reduce FPR on formal
      registers (the known failure mode: formal human prose reads as AI).
- [ ] **Multilingual** — Spanish/Portuguese next; needs per-language model pairs,
      classifier, and calibration data.
- [ ] **Watermark checks** — detect provider watermarks (e.g. SynthID-Text)
      where APIs exist; cheap precision when present.

## Trust & policy (required before schools should adopt it)

- [ ] **Model card** — public doc: training data, eval slices, known failure
      modes, intended use, prohibited use (sole basis for discipline).
- [ ] **Data retention policy** — don't persist submitted essays by default
      (currently only hashed cache keys + responses are cached); document it,
      add opt-out for caching, TTL everything. FERPA/COPPA review for US
      schools.
- [ ] **Appeals guidance** — a template process schools can adopt: what a score
      means, what corroborating evidence looks like, how a student contests.
- [ ] **Per-response explanations** — surface *why* (top contributing signals,
      e.g. "very low perplexity ratio; formal register") so the score isn't an
      oracle.

## Explicitly not planned

- Binary verdicts, "AI percentage" without uncertainty, or removing the caveats
  — the probabilistic contract is the product.
- Detect-evade arms-race features (e.g. "humanizer" detection claims with no
  eval backing).
