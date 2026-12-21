# AWS benchmark of the customs analytics pipeline

**Stockholm · 21 December 2026 · 120 standard trials and two sustained-load trials**

For 500,000 declarations, four queued workers completed the pipeline in **2.88 seconds**, compared with **9.76 seconds** for one queued worker. This represents a **3.39× speedup**. Against a single Docker worker with direct dispatch, the speedup was **2.28×**. Queueing added overhead, so the choice of baseline matters.

![Completion times and capacity history](performance.png)

## Completion time by workload

Each cell is the arithmetic mean in seconds across five matched repetitions. Lower values indicate faster execution.

| Configuration | 10,000 | 50,000 | 100,000 | 500,000 |
|---|---:|---:|---:|---:|
| A · Native Ubuntu | 0.291 | 0.803 | 1.420 | 6.282 |
| B · Docker | 0.271 | 0.821 | 1.451 | 6.577 |
| C1 · SQS · 1 worker | 0.311 | 1.126 | 2.123 | 9.763 |
| C2 · SQS · 2 workers | 0.275 | 0.644 | 1.067 | 4.866 |
| C3 · SQS · 4 workers | 0.170 | 0.437 | 0.687 | 2.879 |
| D · SQS · elastic 1–4 | 0.413 | 1.226 | 2.266 | 10.726 |

### Containerization

At 500,000 rows, Docker took 0.295 seconds longer on average (4.7%). The paired 95% bootstrap interval for A/B speedup was 0.95–0.96×. At 10,000 rows, Docker finished 19 milliseconds sooner. With five repetitions per size, separate hosts and 100 ms completion polling, small differences should be interpreted cautiously. The study measures the complete pipeline, including dispatch and storage.

### Scaling across machines

Moving from B to C1 increased mean time by 3.19 seconds at 500,000 rows. Keeping SQS fixed, two workers delivered 2.01× speedup and four delivered 3.39×. The paired C1/C3 speedup interval was 3.32–3.46×. Four-worker parallel efficiency, calculated as speedup divided by four, was 84.8%.

## Resource use and cost at 500,000 rows

| Scenario | Rows/s | CPU, one core = 100% | Peak RSS, MiB | Active workers | Worker USD/trial |
|---|---:|---:|---:|---:|---:|
| A | 79,598 | 60.4% | 180.9 | 1.0 | $0.000178 |
| B | 76,032 | 60.2% | 178.3 | 1.0 | $0.000186 |
| C1 | 51,235 | 39.7% | 188.6 | 1.0 | $0.000276 |
| C2 | 102,788 | 84.2% | 188.7 | 2.0 | $0.000275 |
| C3 | 173,769 | 146.0% | 189.2 | 4.0 | $0.000325 |
| D | 46,630 | 41.5% | 189.1 | 1.0 | $0.000303 |

CPU aggregates process time spent on chunks across workers and divides it by elapsed time. RSS is the mean of each trial’s largest observed worker process lifetime high-water mark. Active workers counts distinct workers committing chunks. Throughput is the mean of per-run rates.

## Elastic provisioning

D targeted four visible messages per in-service worker, with a minimum of one and a maximum of four. The largest observed group contained 1 instances. Up to 1 workers committed chunks in a trial. The longest D trial took 10.95 seconds. Each trial used one burst with zero added idle time. The capacity traces show the response during these short jobs. They cannot establish long-term savings for sustained traffic and extended idle periods.

### Sustained queue experiment

A separate pair of trials used 8 million declarations each, 16,000 chunks of 500 rows, seed 2027 and a 30-second idle observation window. The shared application host coordinated both runs. Model fingerprints and scored outputs matched across the pair. This single repetition provides a case study of scale-out. The idle window is too short to characterize long-term scale-in savings.

| Allocation | Processing time | Rows/s | Workers committing chunks | Estimated worker USD including idle |
|---|---:|---:|---:|---:|
| C3 | 114.14 s | 70,090 | 4 | $0.01630 |
| D | 460.13 s | 17,386 | 1 | $0.02266 |

The first sample showing extra instances occurred at 386 seconds. The trace recorded only one in-service worker during the observation window. Elastic execution took 4.03× as long as four ready workers. Estimated worker spending changed by +39.0% relative to C3. Provisioning delay matters when a queue grows faster than workers can become ready.

[Fixed trial](../aws-20261221-sustained/C3/trials.csv) · [Elastic trial](../aws-20261221-sustained/D/trials.csv) · [Capacity history](../aws-20261221-sustained/D/capacity.csv)

## Experimental controls and evidence

All scenarios used m7i-flex.large workers with 2 vCPUs and 8 GiB each in eu-north-1a. A shared application and PostgreSQL server used the same encrypted gp3 storage throughout. For the standard matrix, a separate temporary coordinator released jobs in scenario order A, B, C1, C2, C3, D. Initial fleet provisioning and training finished before timing. Timing included dispatch, synthetic generation, preprocessing, both model scores, PostgreSQL COPY and commit, and completion polling. Staging other fleets overlapped some trials. Sequential scenario order leaves possible host and time effects.

Each repetition used the same seed across scenarios, 2,500-row chunks and a 4% injection probability. All 120 trials shared a trained-model fingerprint and the scored output hashes matched for every paired workload. The standard matrix processed 19,800,000 rows including repetitions. The earlier partial run is excluded.

Worker cost equals sampled group instance-seconds multiplied by the [AWS Linux On-Demand rate](https://aws.amazon.com/ec2/pricing/on-demand/) of $0.10175 per hour divided by 3,600. These estimates cover timed windows only. Provisioning, standby, billing minimums, credits, the shared server, coordinator, networking, storage and SQS affect actual billing. The retained demonstration server continues using project credits.

The [paired comparisons](comparison.csv) use geometric mean speedups and 4,000 paired bootstrap resamples. The headline ratios use arithmetic mean times. Raw measurements and capacity histories are in each scenario directory.

- **A** · [Measurements](A/trials.csv) · [Capacity trace](A/capacity.csv)
- **B** · [Measurements](B/trials.csv) · [Capacity trace](B/capacity.csv)
- **C1** · [Measurements](C1/trials.csv) · [Capacity trace](C1/capacity.csv)
- **C2** · [Measurements](C2/trials.csv) · [Capacity trace](C2/capacity.csv)
- **C3** · [Measurements](C3/trials.csv) · [Capacity trace](C3/capacity.csv)
- **D** · [Measurements](D/trials.csv) · [Capacity trace](D/capacity.csv)
