# Notes for the group

Not part of the report. The numbers in the answers come from the result files.

## Rebuild the report

From the repository root, with a Python that has numpy, pandas, scipy and matplotlib:

    export PYTHONPATH=experiments/.work/runtime/site
    PY=experiments/.work/runtime/python/bin/python3.12
    $PY report/paper/fill_values.py --results . --out report/paper/generated
    $PY report/paper/make_plots.py  --results . --out report/paper/generated/plots
    cd report/paper && latexmk -g -pdf main.tex   # -g: latexmk does not notice new values by itself

To change a table, edit `make_tables.py` and run it; it also rewrites `values.csv`.
`test_fill_values.py` checks the statistics with made-up numbers. `sample_results.py` makes a fake `results/` folder.

The results are final. Do not score the test set again. The check of repeated test rows reads the saved scores:

    PYTHONPATH=$PYTHONPATH:backend $PY experiments/posthoc.py --out results/local-20261224/models --test-repeats

## Screenshots

`figures/screenshots/` holds the pictures of the report, taken on the laptop on 2026-12-25 in a 900-pixel window without the sidebar. The results page and the lower part of the monitoring page are left out, because they read `results/suite-20261210-*`, which come from another computer. That includes the *Model evaluation* tab: it reads the stored `evaluation.csv` of that suite when one exists.

## Sources read only as abstract or record

Every work in the related-work table was read in full text. Not accessible to us, and cited only for what the abstract states: Sharma et al. 2016, Mao and Humphrey 2012. Cited for a formula or method from the bibliographic record: Leys 2013, Amdahl 1967, Karp and Flatt 1990, Mann and Whitney 1947, Cliff 1993. Get these through the library before the defence.

## Metrics the harness did not record

- AWS: exact version of the Python package, time per stage, queue waiting time, queue depth, message age, repeated deliveries, start-up and deployment time, CPU credits or bursts, latency per chunk, kernel version, database CPU and memory.
- AWS: scaling with new instances at work (none came into service), recovery of a failed instance, dead-letter messages (no such queue exists).
- Local: clock frequency of the busy cores (the samples cover fixed cores, some idle), processor time of the QEMU I/O threads (the counter loses threads that end, 8 of 40 values were negative), a fair start-up time of Docker against native (the image has no compiled Python files of the packages).
- Local: drive operations and latency per container (only counters of the whole drive), energy, cost, failure of the database or network, several hosts.
- Service: time-outs as a separate count (k6 reports them only if there are any; failed requests are recorded), load with pauses between requests, load on `/ingest`.
- Models: an interval for the scores on the test rows that repeat no training row, fraud rate of the training months, precision at 5% and 10% in the seed runs on project data (4% was recorded), ablation over several seeds, probability calibration.

## Ten main findings

1. Four worker processes instead of one cut the time for 2,000,000 rows from 20.6 s to 6.1 s.
2. Four small containers and one container with four processes showed no difference in time (p = 0.79).
3. At 500,000 rows Docker was 1.4% slower than native execution [0.7, 2.1] and KVM 3.0% [2.3, 3.7]. KVM also used 10.5% more processor time.
4. Four workers reached 84% of ideal scaling on the laptop and 85% on AWS at 500,000 rows.
5. No row was lost or stored twice in five tests with a killed worker. Its chunk was finished within 0.1 s.
6. On AWS, one worker took 48% longer with the queue than with polling. The cause was not measured.
7. Automatic scaling came too late: new instances were seen after 386 s of a 460 s run and none did any work.
8. On the project data the simple z-score beat the Isolation Forest (F1 0.786 against 0.533).
9. On the Jeong data, boosting reached a precision of 0.965 at 5% and 0.903 at 10% inspection. But 83.0% of the test rows repeat a training row. On the other 1,446 rows precision is 0.250 and 0.269, with a fraud rate of 0.205, and PR-AUC falls from 0.783 to 0.244.
10. On the Jeong data the Isolation Forest ranked worse than random at both rates. For the z-score no difference from random was shown at 5% and 10%, but its ROC-AUC is below 0.5.

## Fifteen hard questions

1. **Your review queue is sorted by the weaker detector. Why?**
   The Isolation Forest was planned as the main model and the z-score as its baseline. On the held-out data the z-score was better (F1 0.786 against 0.533). We report that and list a new order as future work. We did not change the application after seeing the test result.
2. **Is 96.5% precision at 5% inspection believable?**
   Not as fraud detection. 83.0% of the test rows repeat the product code, mass and price of a training row, and 96.8% of those have the most frequent label of their match. On the other 1,446 rows, precision at 5% is 0.250 and PR-AUC 0.244, with a fraud rate of 0.205. The validation months show the same (83.4% repeated, PR-AUC 0.800 to 0.248). The model mostly recognises repeated records.
3. **You looked at the test months again. Is the test set not used up?**
   We trained nothing, scored nothing and changed no model or threshold. We split the saved test scores into repeated and other rows, and we call this post hoc. It makes our result look worse, not better. Removing the repeats and training a new model would need a new test set; we propose a split that keeps repeated records together.
4. **Do you beat Jeong et al.?**
   We do not claim that. Inputs, encoding and tuning differ, and question 2 limits what our values mean. The table shows the values side by side and says that it is not a ranking.
5. **Your unsupervised detectors are worse than random. Is there a bug?**
   We found none. The same code ranks well on the project data (ROC-AUC 0.937 and 0.959). On the Jeong data ROC-AUC is about 0.45: declarations with an unusual price or mass are less often labelled as fraud. We did not invert the scores, because choosing the direction from the labels is no longer unsupervised. This holds for that synthetic data only.
6. **Your simulator injects exactly what your features measure. Is that not circular?**
   Partly, yes. The features use the simulator's reference prices and freight formula, and the threshold uses its anomaly rate. The project data can test the pipeline and compare detectors. They cannot predict results on real fraud.
7. **Can you trust a 1.4% overhead measured on a laptop?**
   With care. The order was random, there were ten repetitions, and the interval [0.7, 2.1] excludes zero. But the frequency of the busy cores was not reliably measured, so it cannot be ruled out as a cause. The result is for one laptop and this workload.
8. **Docker needs 2.3 s to start and native 0.8 s. Why do you not report that as overhead?**
   Because it is not a fair comparison. The native copy had compiled Python files of the libraries and the image did not. That is a likely cause, but we have no recorded measurement of its effect. The timed runs are not affected: they begin after the start and a warm-up.
9. **Did you prove that four containers equal one container with four processes?**
   No. We showed no difference (p = 0.79, means 6.096 and 6.087 s). A large p-value is not proof of equality. Memory differed: 439 against 547 MiB on average, which we did not test.
10. **B is 4.7% slower than A with p = 0.008. Is that not the cost of Docker on AWS?**
    We cannot say so. C1 and D had the same capacity and still differed by 9.9%, also with p = 0.008. The scenarios ran one after the other, so time and instance effects can be larger than 4.7%. Different Python builds are not a likely cause: the set-up scripts give both the Python 3.12 package of Ubuntu 24.04 and the same library versions, but the exact package version was not recorded. Both also run inside a virtual machine, so this pair says nothing about containers against VMs.
11. **The queue made one worker 48% slower. Why use it, and why is it slower?**
    It delivers a message again if a worker fails, and it gives the metric for scaling. We do not know the cause of the delay: sending, waiting and deleting were not timed separately. We did not test polling with several instances, so we cannot say whether the queue pays off there.
12. **Did automatic scaling work?**
    The policy started instances, but none was in service before the work ended. D took 460 s and cost more than the fixed group C3 with 114 s. It is one run each. We measured the delay of scaling, not its benefit. Do not compare these runs with the main run: C3 did 70,090 rows/s here and 173,769 there, and used 15.0 instead of 8.4 s of processor time per million rows. The cause was not measured; the smaller chunks (500 instead of 2,500 rows) are one possibility.
13. **What happens if a worker dies in the middle of a chunk?**
    The rows and the "done" mark are in one transaction, so both disappear and the chunk becomes free. Five local tests lost and duplicated nothing. On AWS the message returns after 300 s, and an automated test covers repeated delivery. We did not kill an AWS instance or the database.
14. **Can I reproduce your results?**
    The local ones: harness, protocol, raw runs and excluded runs are in the repository. The AWS ones not exactly: the program that created the instances and the coordinator is missing.
15. **Your service stops at about 210 requests/s. What limits it?**
    We do not know. The backend used 138% of a 200% limit and the database 156% of four threads, so neither reached its limit. The backend is one Python process, which is a likely candidate, but we did not test several.
