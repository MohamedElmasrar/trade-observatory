# Notes for the group

Not part of the report. The numbers in the answers come from the result files; check them again after the fill.

## Finish the report

From the repository root, with a Python that has numpy, pandas, scipy and matplotlib:

    export PYTHONPATH=experiments/.work/runtime/site
    PY=experiments/.work/runtime/python/bin/python3.12
    $PY report/paper/fill_values.py --results . --out report/paper/generated
    $PY report/paper/make_plots.py  --results . --out report/paper/generated/plots
    cd report/paper && latexmk -pdf main.tex

Then replace each `\todo{...}` in `sections/` and the six texts in `placeholders.tex`.
To change a table, edit `make_tables.py` and run it; it also rewrites `values.csv`.
`test_fill_values.py` checks the statistics with made-up numbers. `sample_results.py` makes a fake `results/` folder.

After the fill, look at every page again for blank areas. The float settings are in `main.tex`; they were tested with made-up values and plots, not with the final text.

## Screenshots

`figures/screenshots/` holds the pictures of the report, taken on the laptop on 2026-12-25 in a 900-pixel window without the sidebar. The results page and the lower part of the monitoring page are left out, because they read `results/suite-20261210-*`, which come from another computer. That includes the *Model evaluation* tab: it reads the stored `evaluation.csv` of that suite when one exists.

## Sources read only as abstract or record

Every work in the related-work table was read in full text. Not accessible to us, and cited only for what the abstract states: Sharma et al. 2016, Mao and Humphrey 2012. Cited for a formula or method from the bibliographic record: Leys 2013, Amdahl 1967, Karp and Flatt 1990, Mann and Whitney 1947, Cliff 1993. Get these through the library before the defence.

## Placeholders

| What | Where | Count |
|---|---|---|
| Authors, supervisor | `placeholders.tex` | 2 |
| Reasons: Isolation Forest, SQS, PostgreSQL, m7i-flex.large | `placeholders.tex` | 4 |
| Conclusions that wait for values | `\todo` in sections 00 (1), 06 (20, one is a note to delete), 07 (3), 08 (1) | 25 |
| Measured values | `values.csv` | 2,307 |
| Plots | `make_plots.py` | 9 |

## Metrics the harness did not record

- AWS: time per stage, queue waiting time, queue depth, message age, repeated deliveries, start-up and deployment time, CPU credits or bursts, latency per chunk, kernel version, database CPU and memory.
- AWS: scaling with new instances at work (none came into service), recovery of a failed instance, dead-letter messages (no such queue exists).
- Local: drive operations and latency per container (only counters of the whole drive), energy, cost, failure of the database or network, several hosts.
- Service: time-outs as a separate count (k6 reports them only if there are any; failed requests are recorded), load with pauses between requests, load on `/ingest`.
- Models: repeated rows in the test months, fraud rate of the training months, precision at 5% and 10% in the seed runs on project data (4% was recorded), ablation over several seeds, probability calibration.

## Fifteen hard questions

1. **Your queue is sorted by the weaker detector. Why?**
   The code treats the Isolation Forest as the main model and the z-score as its baseline, and the queue was never changed. On the held-out project data the z-score scored better (F1 0.786 against 0.533). We report it and list a new ordering as future work. Changing it now, after seeing the test result, would hide the finding.
2. **Is 96% precision at 5% inspection believable?**
   Not as fraud detection. In the validation months, 83.4% of the rows repeat the product code, mass and price of a training row, and 97.2% of those have the same label. Without them PR-AUC falls from 0.800 to 0.248, with a fraud rate of about 0.21 over all validation rows. The model mostly recognises repeated records.
3. **Then why did you not remove the duplicates and test again?**
   We found them after the test set had been scored. Changing the model and testing again would turn the test set into a second validation set. We kept the result, labelled the check post hoc, and propose a split that keeps repeated records together.
4. **Do you beat Jeong et al.?**
   We make no such claim. Inputs, encoding and tuning differ, and question 2 limits what our values mean. The table puts the values side by side and says that it is not a ranking.
5. **Your unsupervised detectors are worse than random. Is there a bug?**
   ROC-AUC is about 0.45 and the intervals end at or below 0.471. The same code ranks well on the project data. On the Jeong data, unusual prices are less often labelled as fraud. We did not invert the scores, because choosing the direction after seeing the labels is no longer unsupervised.
6. **Your simulator injects what your features measure. Is that not circular?**
   Partly, yes. The features use the simulator's reference prices and freight formula, and the thresholds use its anomaly rate. The project data can compare detectors and test the pipeline. They cannot predict performance on real fraud.
7. **Is native against Docker against KVM a fair comparison?**
   Python, packages, code and C library are identical, with the same two cores and 4 GiB. Two differences remain: the network path to the database, and two extra processors for the I/O threads of QEMU. We state both and report computation and database time separately.
8. **Docker looks almost as fast as native. Did you prove they are equal?**
   No. A large p-value is not proof of equality. Read the interval of the overhead: it gives the range that the ten paired repetitions support.
9. **Why is X1 so slow with four processors?**
   It runs one process, and numerical libraries are limited to one thread, so it cannot use the other three. We include it to show that giving more processors to a container does nothing unless the program uses them. X2 against X3 is the comparison of containers.
10. **What does scenario A against B on AWS tell you about VMs?**
    Nothing about VMs against containers. Both run inside an EC2 virtual machine. The pair measures Docker inside a VM. Containers against a VM is measured only on the local host.
11. **Why is the queue slower or faster than polling?**
    We measured the difference, not its cause. The interval includes sending the messages, but we did not record sending, waiting, receiving and deleting separately. The scenarios were also not interleaved.
12. **Did automatic scaling work?**
    The policy launched instances in the sustained run, first seen after 386 s, but none came into service before the work ended. We measured the delay, not a benefit. In the main run D always had one instance.
13. **What happens if a worker dies in the middle of a chunk?**
    The rows and the "done" mark are in one transaction, so both disappear and the chunk becomes free. In five local tests no row was lost or stored twice. On AWS the message returns after 300 s, and a test covers repeated delivery. We did not kill an AWS instance.
14. **Can I reproduce your results?**
    The local ones: harness, protocol, raw runs and excluded runs are in the repository. The AWS ones, not exactly: the runner is there, but the program that created the instances and the coordinator is missing, because CloudFormation failed and direct calls were used.
15. **How do you know the shuffled-label test proves there is no leakage?**
    It does not. It shows that the procedure learns nothing when labels are random, which excludes errors such as an encoding that sees validation labels. An input that reveals the label would pass this test, because shuffling breaks that link too.
