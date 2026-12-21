# Virtualized Cloud Infrastructure for AI-Driven Trade Data Analytics and Customs Decision Support

This project gives a customs analyst a way to explore simulated imports through Moroccan ports and select unusual declarations for review. It also gives an infrastructure engineer a repeatable workload for measuring the cost of generating, scoring and storing trade records under different container resource limits.

For example, a high-value shipment can be routine for its commodity and weight. The model looks at the price **per kilogram relative to the commodity’s reference price**. That lets an analyst investigate a small shipment with unusual pricing even when its total value looks ordinary. A flag indicates a statistical anomaly. Confirmation of fraud would require independent evidence.

## Research report and results

The [full report (PDF)](results/Trade-Observatory-Research-Report.pdf) covers the local benchmarks, 120 AWS trials and two sustained-load tests. It compares native Python, Docker, fixed worker pools and autoscaling, and evaluates both anomaly detectors on held-out data.

[Editable Word report](results/Trade-Observatory-Research-Report.docx) · [Complete evidence package](results/Trade-Observatory-Evidence.zip) · [AWS trial data](results/aws-20261221-stockholm/) · [Sustained-load data](results/aws-20261221-sustained/)

## Run the application

From the project directory, use a local Docker Engine with Docker Compose and GNU Make. The benchmark also needs host Python 3, curl, access to Docker’s Unix socket and a Docker host capable of granting the largest requested allocation. Python application dependencies are installed inside the images.

```sh
make up
```

Open the [dashboard](http://localhost:8501) or the [interactive API](http://localhost:8000/docs). On first startup the backend creates 10,000 demonstration declarations using seed 42. Start on **Overview**, then open **Risk Analysis**, select a port and inspect the highest-scoring declarations. **Experimental Results** can display the included measurements immediately.

| Command | Effect |
|---|---|
| `make up` | Build and start the three services and wait for readiness |
| `make test` | Start the stack and run the automated tests against it |
| `make benchmark` | Start the stack and execute the full 60-run experiment |
| `make down` | Stop the services and retain the PostgreSQL volume and exported results |

## Architecture

```mermaid
flowchart LR
    User[Browser] --> UI[Streamlit dashboard]
    UI -->|HTTP queries| API[FastAPI backend]
    API -->|Bulk writes and SQL queries| DB[(PostgreSQL)]
    Driver[Host benchmark.py] -->|Run pipeline| API
    Driver -->|Apply limits and sample counters| Docker[Docker Engine]
    Docker -->|CPU and RAM limits| API
    Driver -->|Timing and resource CSV| Files[results directory]
    API -->|Chart generation during suite export| Files
    Files -->|Read saved experiments| UI
```

The three containers are **backend**, **database** and **dashboard**. The benchmark driver runs on the host so it can adjust limits and read Docker statistics without giving the web application access to the Docker socket. Compose starts PostgreSQL first, checks backend readiness, then starts Streamlit. Only the dashboard and API publish host ports, both on the loopback interface. [Compose configuration](compose.yaml)

## How a declaration moves through the system

1. **Generate a batch.** A seeded NumPy generator produces a Pandas DataFrame of shipments dated throughout 2025. Each row has an ID, commodity, origin, port, weight, declared USD value and freight cost. Commodity influences origin and reference price. Weight influences both value and freight. Random variation around those relationships gives normal shipments a range of prices and sizes. A configurable fraction receives one of three changes: reduced declared value, inflated declared value or inflated freight. The generator records the injection type and sampled factor alongside the evaluation label. Routine rows have a factor of 1. [Generator](backend/model.py)
2. **Engineer three features.** The backend computes the log of the unit-price ratio, the log of freight relative to expected freight for that weight, and the log of weight. The ratios express how far a shipment departs from its expected economics. The logs compress the long tail of large shipments. Both detectors receive the same three columns. [Feature implementation](backend/model.py)
3. **Score the shipment.** Scikit-learn’s Isolation Forest assigns higher risk to observations that random tree splits can isolate quickly. The code reverses the sign of its native score so higher means more unusual. The baseline measures each feature’s distance from its training median in units of scaled median absolute deviation, then takes the largest distance. Each detector gets its own threshold from the training score distribution. With the default 4% rate, that threshold is the 96th percentile. The review queue uses the forest’s threshold. [Detector implementation](backend/model.py)
4. **Commit the dataset.** The backend adds both scores and the forest flag to each batch and streams CSV into PostgreSQL using `COPY`. It processes 25,000 rows at a time by default, so a 500,000-row job fits within the smallest allocation. Clearing the target table and writing every batch happen in one transaction. If a later batch fails, PostgreSQL rolls back the replacement. [Pipeline and schema](backend/pipeline.py)

The application reads the current demonstration dataset from `declarations`. Benchmark executions replace a separate table, `bench_declarations`. Both tables hold the declaration fields together with `injected`, `risk`, `baseline` and `flagged`. Historical experiment measurements accumulate in timestamped directories on the host.

## API and dashboard

FastAPI handles validation and database access. SQL aggregates produce trade totals and time series inside PostgreSQL, and the risk endpoint returns a bounded, score-sorted review queue. Streamlit requests those results over HTTP and builds interactive Plotly charts. [API routes](backend/api.py) · [Dashboard implementation](dashboard/app.py)

| Page | What to explore | Data source |
|---|---|---|
| Overview | Declaration count, declared value, cargo weight, flagged count, weekly or monthly activity, and commodity values | `GET /overview` |
| Risk Analysis | Filter by port and flag status, change the row limit, inspect a declaration’s observed unit price and freight against their reference values, and compare both detector decisions | `GET /risk` |
| Infrastructure Monitoring | Live backend CPU and memory, plus measured backend and PostgreSQL resource use, throughput and stage timings by allocation | `GET /telemetry` and saved performance CSVs |
| Experimental Results | Select a suite and metric, compare repetition means and variability, download measurements and inspect each detector’s confusion matrix and recall by injection type and magnitude | Saved suite files, with `GET /evaluation` as the evaluation fallback |

Live monitoring reads Linux cgroup v2 counters every three seconds. The historical benchmark uses Docker Stats. `GET /health` checks the backend’s database connection.

To **replace the demonstration dataset** with 50,000 newly scored declarations, run the following command. The response contains timings and throughput. For identical generated rows, repeat the size, seed, anomaly rate and batch size.

```sh
curl -fsS -X POST 'http://localhost:8000/pipeline?size=50000&seed=42&rate=0.04&batch=25000'
```

## Reproduce the infrastructure experiment

The default matrix crosses **1 vCPU / 1 GiB**, **2 vCPUs / 2 GiB** and **4 vCPUs / 4 GiB** with **10,000, 50,000, 100,000 and 500,000 declarations**. Five repetitions per combination produce 60 measured runs. Only the backend allocation varies. PostgreSQL and the dashboard keep their settings, and the backend’s original limits are restored after the experiment. [Benchmark driver](benchmark.py)

For each run, the driver applies its allocation, warms the pipeline with up to 2,000 rows, then submits the measured workload. Scenario order is shuffled with a fixed seed. For a given workload and repetition, every allocation receives the same data seed. Training occurs when the backend initializes, outside the workload timer.

| Measurement | Definition |
|---|---|
| Ingestion | Time to generate the synthetic source batches in memory |
| Preprocessing | Time to transform the batches into the three numeric model features |
| Inference | Time to score with both detectors and attach scores and flags |
| CSV serialization | Time spent converting scored Pandas batches to CSV |
| PostgreSQL COPY | Client-observed time to send each serialized batch and complete the COPY operation |
| Commit | Time spent waiting for PostgreSQL to acknowledge the transaction commit |
| Storage | Combined serialization and COPY time, retained for comparison with earlier runs |
| Total time and throughput | Wall time from database connection through transaction commit; throughput is declarations divided by total seconds |
| CPU utilization | Change in container CPU time divided by elapsed sample time, measured for the backend and PostgreSQL; 100% corresponds to one fully occupied core |
| Peak sampled memory | Largest memory usage per container observed through Docker Stats, in MiB. Short peaks between samples can be missed |

For a smaller experiment, use the same driver with a reduced matrix. Allocation arguments use the form `vCPU:GiB`.

```sh
make benchmark ARGS="--configs 1:1 2:2 --sizes 10000 50000 --repetitions 2"
python3 benchmark.py --help
```

Other controls include `--seed` (2026), `--rate` (0.04), `--batch` (25,000), `--interval` (0.2 seconds) and `--warmup-size` (2,000). Each suite exports raw observations to `performance.csv`, model quality to `evaluation.csv`, and configuration and environment details to JSON. The `anomaly-recall.csv` export gives injected, detected and missed counts and recall for each model and injection type, for all magnitudes and for factors below 3× or at least 3×. Earlier suites retain their original measurements. The chart exporter produces two 300-DPI PNGs. Infrastructure error bars show one sample standard deviation across repetitions. A `complete` marker identifies a finished suite. [Chart exporter](backend/charts.py)

## Results with database telemetry

Across the 15 runs at 500,000 declarations, mean execution time was 15.02 s. CSV serialization took 9.81 s, PostgreSQL COPY took 3.38 s, and commit took 0.006 s on average. Serialization was the largest measured stage on this host. The database allocation stayed fixed throughout. [Paired measurements](results/suite-20261210-152435/performance.csv) · [Backend and PostgreSQL chart](results/suite-20261210-152435/infrastructure.png)

The largest gap between the detectors occurred on inflated freight. The robust z-score baseline detected 112 of 140 cases (80.0%), and Isolation Forest detected 40 (28.6%). The dashboard’s magnitude filter shows how recall changes between smaller and larger injections. [Held-out results by type and factor](results/suite-20261210-152435/anomaly-recall.csv)

## Results from the original run

At 500,000 declarations, mean end-to-end execution time across five repetitions was **11.90 s** with 1 vCPU, **10.87 s** with 2 vCPUs and **10.91 s** with 4 vCPUs. Doubling the allocation from two to four cores yielded essentially the same mean time on this host. These measurements include serialization, database writes and commit. [Raw measurements](results/suite-20261210-144644/performance.csv) · [Infrastructure chart](results/suite-20261210-144644/infrastructure.png) · [Execution environment](results/suite-20261210-144644/environment.json)

### Held-out detection quality

Both detectors learned from 12,000 generated declarations using seed 734. Evaluation generated 10,000 independent declarations using seed 735 and applied the thresholds learned during training. The injected labels supply ground truth for scoring only. Precision measures how often a flag matches an injected anomaly, recall measures how many injected anomalies were flagged, F1 balances the two, and ROC-AUC measures ranking quality across thresholds.

| Detector | Precision | Recall | F1 | ROC-AUC | True positives | False positives | False negatives | True negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.535 | 0.531 | 0.533 | 0.937 | 212 | 184 | 187 | 9,417 |
| Robust z-score | 0.832 | 0.744 | 0.786 | 0.959 | 297 | 60 | 102 | 9,541 |

The baseline found 85 more of the 399 injected anomalies and raised 124 fewer false alarms. The simulator changes one economic quantity at a time, which is a good match for a baseline that selects the largest individual feature deviation. Performance on real customs declarations would require separate validation. [Evaluation CSV](results/suite-20261210-144644/evaluation.csv) · [Model comparison chart](results/suite-20261210-144644/model-quality.png)

To change model settings, set `TRAIN_SIZE`, `TRAIN_SEED`, `TRAIN_RATE`, `TREES`, `TEST_SIZE`, `TEST_SEED` or `TEST_RATE` in the environment before running Make. Defaults are 32 trees and a 4% injection probability for both datasets. Use distinct training and test seeds. After changing the model, run the pipeline again to refresh the stored demonstration scores. To archive results under the new settings, pass the same environment to `make benchmark`.

## Verification

Run `make test` to check seeded generation and anomaly injection, held-out evaluation, the API’s stored results and risk ordering, and atomic multi-batch replacement. The rollback test deliberately fails a later batch inside an isolated database schema, then checks that PostgreSQL still contains the complete previous dataset. [Automated tests](backend/test_project.py)

## AWS worker experiments

The AWS deployment uses a shared Ubuntu application server running the FastAPI backend, Streamlit and PostgreSQL on one encrypted gp3 root volume. A second CloudFormation stack provisions **workers only**. Every scenario uses the same shared server, subnet, database, storage, source bundle, locked worker packages, trained-model settings and EC2 worker type (`m7i-flex.large`, 2 vCPUs and 8 GiB). The existing local Docker-limit experiments remain available in their original dashboard tab.

| Scenario | Worker execution | Worker provisioning | Comparison |
|---|---|---|---|
| A | Native Ubuntu Python process | 1 fixed instance | Direct baseline |
| B | Same Python entry point in Docker | 1 fixed instance | A/B isolates the execution environment |
| C1 | Docker worker consuming SQS | 1 fixed instance | B/C1 measures queue and dispatch effects |
| C2, C3 | Docker workers consuming one SQS queue | 2 or 4 fixed instances | C1/C2/C3 measures horizontal scaling |
| D | Same Docker and SQS worker as C | Auto Scaling Group, minimum 1 and maximum 4 | Compare with fixed C fleets under the same arrival pattern |

A and B poll PostgreSQL for released work. C and D receive chunk IDs from SQS. Each row’s synthetic input depends on the repetition seed and chunk number. All workers call the same feature engineering, model scoring and COPY functions. In one database transaction a worker locks the chunk, stores its rows and records its completion. A second delivery can finish safely after a timeout or instance termination. The comparison checks model fingerprints and hashes of all scored rows before pairing results.

### Provision and run

Use AWS CLI v2, Python 3 and Make on the operator machine. Supply an existing S3 bucket, VPC and subnet in the same region. Choose a subnet with access to AWS APIs, Ubuntu package mirrors, PyPI and the container registry through NAT or public addressing and an internet gateway. The operator needs CloudFormation, EC2, Auto Scaling, CloudWatch, IAM role creation and passing, SQS, Secrets Manager, S3 and Systems Manager permissions for this deployment. Instance roles are defined in the templates. The database accepts worker traffic on the private network. Use Systems Manager for operator access.

```sh
export AWS_REGION=us-east-1 AWS_STACK=customs-study
# Set VPC_ID, SUBNET_ID, BUCKET and WORKER_USD_HOUR for your account.
aws sts get-caller-identity
make aws-setup ARGS="--vpc $VPC_ID --subnet $SUBNET_ID --bucket $BUCKET"
make aws-run ARGS="--price $WORKER_USD_HOUR"
```

Set the hourly rate to the regional Linux on-demand price for m7i-flex.large at the time of the study. Setup uploads a content-addressed project archive and creates the shared server and secret. The run command sends the coordinator to that server through Systems Manager and deploys one worker group at a time. It waits for ready workers before each trial and removes the scenario stack afterwards. A full run uses four workload sizes (10k, 50k, 100k, 500k), five repetitions and six scenarios, for **120 trials**. A short deployment check can use `--scenarios A B C1 --sizes 10000 --repetitions 1`.

To study elasticity, use identical burst arrivals and observation periods for C and D. For example, the following command schedules three waves 180 seconds apart, then measures another 900 seconds of idle capacity after the last chunk completes. The values set the experimental protocol. The observed capacity trace determines whether scaling actually occurred. Short single bursts can finish on the initial worker before CloudWatch triggers scaling. New Docker workers install dependencies and build their image during bootstrap, which contributes to scale-out latency.

```sh
make aws-run ARGS="--scenarios C1 C2 C3 D --price $WORKER_USD_HOUR --sizes 1500000 --chunk 1000 --waves 3 --wave-interval 180 --idle 900 --backlog 4 --repetitions 3"
python3 cloud/experiment.py run --help
```

A launch lifecycle hook admits each instance to service after its worker registers with PostgreSQL. D uses target tracking on visible SQS messages divided by Auto Scaling group in-service instances. The target backlog is configurable. The scheduler measures each trial from the first wave release until the coordinator observes that every chunk committed. This includes dispatch, inter-wave gaps, scale-out during the trial and completion polling. Initial fleet provisioning and model startup precede the timer. The sampling interval applies to the capacity trace. [AWS backlog-per-instance target tracking](https://docs.aws.amazon.com/autoscaling/ec2/userguide/ec2-auto-scaling-target-tracking-metric-math.html)

### Read and retain the measurements

The shared dashboard displays AWS trials under **Experimental Results → AWS experiments**. To open it remotely, use the Session Manager plugin and forward the shared instance’s port 8501. Find the instance ID in the shared stack’s `Server` output.

```sh
aws ssm start-session --target "$SERVER_ID" --document-name AWS-StartPortForwardingSession \
  --parameters '{"portNumber":["8501"],"localPortNumber":["8501"]}'
```

Results are downloaded into `results/aws-*/` on the operator machine. The scenario CSVs are also uploaded beneath the shared stack’s results prefix in the supplied S3 bucket.

- **trials.csv** contains wall time, rows/s, CPU seconds spent on chunks, CPU as a percentage of one core, the largest worker process lifetime RSS observed at chunk completion, workers that committed chunks, model fingerprint and output checksum. Per-process RSS is measured in MiB. CPU percentage can exceed 100% across workers.
- **capacity.csv** records sampled EC2 group membership, lifecycle states and in-service counts. This distinguishes a configured four-worker ceiling from an experiment that actually used four workers.
- **estimated_worker_usd** integrates sampled group size over the processing and configured idle window, multiplied by the supplied hourly rate. This is a worker-compute estimate. Shared-server, EBS, SQS, networking, taxes, initial bootstrap and billing minimums fall outside that estimate. Use AWS billing exports for invoice reconciliation.
- **comparison.csv** pairs repetitions and reports geometric mean speedup (baseline time divided by candidate time), a paired bootstrap 95% interval for speedup when multiple repetitions exist, mean time difference and mean estimated cost difference (candidate minus baseline). Workload and model checksums must match. Compare B/C1 for dispatch overhead and C1/C2/C3 for the effect of adding instances. **settings.json** records the worker AMI, source bundle, region, scenario order and protocol.

The datasets written by each trial are temporary. The coordinator verifies row count and captures output hashes before dropping that trial’s table. The demonstration dataset stays available throughout. After downloading results, tear down the shared stack to stop its EC2 charges. This deletes the shared instance and its experiment database volume. The supplied S3 bucket and archived objects persist.

```sh
make aws-teardown
```

The AWS templates and worker paths can be checked without creating EC2 instances. Run `cfn-lint -t cloud/shared.yaml cloud/workers.yaml -r us-east-1` for template validation. With the cloud Python dependencies installed and `DATABASE_URL` pointing to a test PostgreSQL database, run `PYTHONPATH=backend python3 cloud/test_worker.py` for concurrent delivery and deterministic output checks. [Worker implementation](backend/cloud_worker.py) · [Trial coordinator](backend/cloud_run.py) · [Deployment driver](cloud/experiment.py)
