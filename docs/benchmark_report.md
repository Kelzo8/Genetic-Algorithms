# TSP GP test and benchmark report

## The result, simply

We asked whether GP learns better TSP rules when its training maps include
clustered maps as well as uniform maps.

**We did not find an overall improvement from mixed training.** Both training
setups usually beat nearest neighbour on the unseen test maps. Mixed training
did better on one group: clustered maps with 50 cities. We cannot say from
these results that it is better overall.

The main score is the GP tour length divided by the nearest-neighbour tour
length. A score of **0.94** means the GP tour was about **6% shorter** than the
nearest-neighbour tour. A score below 1 is better than nearest neighbour.
Lower is better. The table shows the median (middle) score of the 30 runs.

| Test maps | Uniform-only training (median) | Mixed training (median) | What we found |
| --- | ---: | ---: | --- |
| All 60 maps | 0.945 | 0.943 | No reliable overall difference |
| Clustered, 50 cities | 0.965 | 0.955 | Mixed training did better |

The clustered 50-city result passes our statistical check (adjusted p = 0.0067)
with a large effect (A12 = 0.75 [3]). The all-map result and the other five
test groups do not.

## What the best individual rules looked like

Each run produced one rule. The rule scores every unvisited city, and the
constructor chooses the city with the highest score. The diagrams show the
best individual run in each condition when averaged over the 60 generated test
maps. The rule in each run was selected using validation maps before it was
tested. We use the test results here only to describe the best observed runs,
not to choose the rules used in the experiment.

| Training setup | Run | Mean test GP/nearest-neighbour ratio |
| --- | ---: | ---: |
| Uniform-only | 23 | 0.925 |
| Uniform and clustered | 14 | 0.928 |

Both rules beat nearest neighbour on average in their test maps. These are
individual runs, not evidence that uniform-only training is better. Across
all 30 runs, mixed training was slightly better on average, but the overall
difference was not statistically significant.

Green nodes are GP functions, blue nodes are distance features, and yellow
nodes are constants. `D_cn` is the current-to-candidate distance, `D_in` is
the start-to-candidate distance, and `D_c` is the distance from the current
city to the centroid of the other unvisited cities.

### Uniform-only training, run 23

![Best observed uniform-only rule, run 23](../results/layout_diversity-993d1b8/best_rule_A_uniform_only_seed_23.png)

```text
(((min0(min((D_cn - 1.0), min0((0.8 - D_cn)))) / D_c)
  + (D_c + min0(((max0(max0(D_in)) - 0.2) - D_cn))))
 / max(min(((0.8 + (D_c + min0((D_in - D_cn))))
            / max(min(D_in, (D_in - 0.4)), sqrt(D_cn))),
           ((0.7 - max0(D_c)) - max0(D_c))),
       sqrt(D_c)))
```

**How it works:** for every city it could visit next, the rule combines the
three distances using the operations shown above. The constructor visits the
city with the highest score, then calculates new distances for the next step.

### Uniform and clustered training, run 14

![Best observed mixed-training rule, run 14](../results/layout_diversity-993d1b8/best_rule_B_mixed_seed_14.png)

```text
((D_c + (0.2 - ((min0(D_in) - max(D_cn, (D_c - 1.0))) + D_cn)))
 + (D_in + ((D_c - max(neg(max(D_cn, 0.4)), sqrt(D_cn)))
            + ((D_c - max(min0(0.9), max(D_cn, 0.4)))
               + (D_c + (D_c + (0.2 - sqrt(D_cn))))))))
```

**How it works:** it does the same job, but the evolved calculation is
different. It scores each possible next city from its distances and visits the
highest-scoring one. In both rules, a higher score means the GP prefers that
city next, not that the whole tour is guaranteed to be optimal.

The exact expressions and run measurements are recorded in
[`runs.jsonl`](../results/layout_diversity-993d1b8/runs.jsonl).

## Related work and our choice of benchmarks

**Classic heuristics.** Johnson and McGeoch [5] give the standard experimental
study of TSP heuristics. They tested on three kinds of problem: random uniform
maps, random clustered maps, and TSPLIB [2]. They measured tour quality as the
average percentage above the Held-Karp lower bound, which is just below the
optimum. Nearest neighbour's tours settle at about 23% above the bound on large
uniform maps. Every heuristic does clearly worse on clustered maps, and TSPLIB
results lie between the two [5, Fig. 1.6].

**Evolved heuristics.** Gil-Gala et al. [1] used GP to evolve next-city scoring
rules from three distance inputs, then combined rules into ensembles. They
trained on 49 Euclidean TSPLIB problems and tested on 21 others (51 to 1,889
cities), with 30 runs per setup. They reported tour length and the gap to the
best known tour, against nearest neighbour and nearest insertion. Their best
rule beat both on 20 of the 21 test problems. Training on fewer, smaller
problems gave their worst test results.

**Statistics.** Arcuri and Briand [6] advise comparing randomised algorithms
over many independent runs with the Mann–Whitney U test, which does not assume
normally distributed results, and the Vargha–Delaney A12 effect size [3].

**How this shaped our choices.** Our three problems follow Johnson and
McGeoch's three classes. Clustered maps are known to be harder, so they test
whether a rule generalises. TSPLIB gives published optima and lets us compare
with Gil-Gala et al. We use their method, inputs and baselines. Our generated
maps have no known optimum, so we score them against nearest neighbour instead.
On TSPLIB we report the gap to the optimum, as they did. Their finding that
the training data matters supports our research question about the choice of
training maps. Our nearest-neighbour tours
average 25.7% above the TSPLIB optima, in line with Johnson and McGeoch's
figures, which suggests our baseline is implemented correctly.

## What we ran

We ran each setup 30 times. Each run trained one GP rule and selected its
final rule using shared validation maps. We tested the selected rules on the
same 60 unseen generated maps.

| Setup | Training maps |
| --- | --- |
| A: uniform-only | 10 uniform maps |
| B: mixed | 5 uniform maps and 5 clustered maps |

Training map sizes were random from 20 to 50 cities. We tested on three
problems with different characteristics: uniform maps (cities spread evenly)
and clustered maps (cities in tight groups with large gaps between them), each
with 50, 100 and 200 cities, and 12 TSPLIB problems with 51 to 280 cities.
TSPLIB is an established external benchmark with published optimal tours.

We used the GP settings from our design: population 200, 100 generations,
crossover 1.0, mutation 0.02, and maximum depth 8. GP run seeds were 0 to 29.
Map seeds are fixed in `experiments/configs.py`, so every run sees the same
validation and test maps.

## What the graphs show

### Convergence graphs

![Layout experiment convergence](../results/layout_diversity-993d1b8/convergence.png)

The horizontal axis is the generation. The vertical axis is the score of the
best rule in that generation on the training maps, so it can rise slightly.
Lower is better. The solid line is the middle result across the 30 runs. The
shaded band shows the middle half of the runs.

This graph shows that GP improved its rules while training. It does **not**
show which setup is better on unseen maps, because A and B trained on different
maps. Use the test graph below for that comparison.

### Generated-map test graph

![Layout experiment test results](../results/layout_diversity-993d1b8/test_ratios.png)

The horizontal axis groups the unseen maps by layout and city count. The
vertical axis is the GP/nearest-neighbour score. Each coloured box summarises
the 30 runs. Its dark line is the middle run. The box covers the middle half
of runs. Dots show unusually high or low runs. The grey dashed line at 1 is
nearest neighbour. The dotted line is nearest insertion. A box below a line
means GP usually made shorter tours than that baseline in that group.

The boxes for A and B overlap in most groups. For clustered 50-city maps, B's
middle score is lower than A's, matching the statistical result. For all maps,
the middle scores are close, so the graph does not support a clear overall
winner.

## TSPLIB results

TSPLIB [2] is a standard library of TSP problems with published optimal tour
lengths. On its 12 problems we used, uniform-only GP's median result was an
18.5% gap above the published optimum (best run 10.7%, worst 21.8%), against
25.7% for nearest neighbour and 18.6% for nearest insertion. Mixed training's
median gap was 16.8%, but no single problem showed a reliable difference.

**Where GP fails.** On the 10 problems up to 150 cities, most runs beat nearest
neighbour. On the two largest, tsp225 and a280, only 5 of 30 runs beat it. Our
rules were trained on maps of 20 to 50 cities and do not scale well to much
larger problems.

![TSPLIB tour gaps](../results/gp_study/tsplib_gaps.png)

This graph shows the gap above the published best tour for each TSPLIB problem.
Lower is better. Each coloured box summarises 30 runs of one method or GP
setting. The dashed line is nearest neighbour and the dotted line is nearest
insertion. The graph shows why results should be checked problem by problem:
GP is competitive overall, but it does not beat both baselines on every
problem.

## Random search and parameter checks

We compared GP with random search using the same budget of 14,480 distinct
rules per run. On generated test maps, GP's middle score was 0.945 and random
search's was 0.949. The difference was not reliable after accounting for the
several comparisons we made. On TSPLIB, GP had a lower middle gap than random
search, 18.5% versus 19.6%, and that difference passed the statistical check
(adjusted p = 0.036, A12 = 0.28).

We also changed the population size, mutation rate, maximum depth, and fitness
one at a time. None of these changes produced a reliable improvement on the
generated test maps. Population 100 had similar results to population 200,
but this study does not show that it is better.

![GP study convergence](../results/gp_study/convergence.png)

This convergence graph uses training evaluations on the horizontal axis.
It shows the best training score found so far for each setting. It shows
training progress, not the final test comparison. The raw mean-length fitness
setting is left out because its score uses a different scale.

## What “adjusted p” means

We compared the two setups across seven test groups. When many comparisons are
made, a result can look meaningful by chance. The adjusted p-value (Holm's
method [4]) accounts for making these seven checks. Smaller values mean
stronger evidence of a real difference. We used 0.05 as the cut-off.

For clustered 50-city maps, the adjusted p-value is **0.0067**, which is below
0.05. For all maps, it is **0.8118**, which is above 0.05. This does not prove
the setups are identical. It means we found evidence of a difference in the
first case, but not in the second. An adjusted p-value is not the probability
that our conclusion is wrong.

## Baselines, tests, and source of results

Nearest neighbour is the main baseline. Random search is the search-method
baseline. Nearest insertion is also shown in the saved analysis as an extra
reference.

The tables give full statistics over the 30 runs of each configuration. On
generated maps the score is the GP/nearest-neighbour ratio averaged over the
60 test maps. On TSPLIB it is the gap above the optimum averaged over the 12
problems. Lower is better. "Beat NN" and "Beat NI" count the runs that beat
nearest neighbour and nearest insertion on that average.

**Generated test maps (GP/nearest-neighbour ratio)**

| Configuration | Best | Worst | Mean | Median | SD | Beat NN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: uniform-only (default) | 0.925 | 0.974 | 0.946 | 0.945 | 0.010 | 30/30 |
| B: mixed | 0.928 | 0.973 | 0.943 | 0.943 | 0.011 | 30/30 |
| Random search | 0.929 | 0.977 | 0.952 | 0.949 | 0.011 | 30/30 |
| Population 100 | 0.930 | 0.980 | 0.946 | 0.945 | 0.011 | 30/30 |
| Population 400 | 0.935 | 0.967 | 0.949 | 0.948 | 0.008 | 30/30 |
| Mutation 0.1 | 0.930 | 0.979 | 0.947 | 0.945 | 0.009 | 30/30 |
| Maximum depth 17 | 0.929 | 0.965 | 0.944 | 0.944 | 0.008 | 30/30 |
| Mean-length fitness | 0.934 | 0.971 | 0.948 | 0.945 | 0.010 | 30/30 |

**TSPLIB (gap above the optimum)**

| Configuration | Best | Worst | Mean | Median | SD (pts) | Beat NN | Beat NI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: uniform-only (default) | 10.7% | 21.8% | 18.0% | 18.5% | 2.3 | 30/30 | 15/30 |
| B: mixed | 13.6% | 26.0% | 17.6% | 16.8% | 2.8 | 29/30 | 21/30 |
| Random search | 13.9% | 25.2% | 19.6% | 19.6% | 1.9 | 30/30 | 4/30 |
| Population 100 | 13.0% | 22.1% | 17.5% | 18.0% | 2.3 | 30/30 | 18/30 |
| Population 400 | 14.3% | 21.6% | 18.4% | 18.8% | 1.8 | 30/30 | 14/30 |
| Mutation 0.1 | 13.8% | 21.6% | 17.9% | 18.4% | 1.8 | 30/30 | 15/30 |
| Maximum depth 17 | 12.6% | 21.9% | 17.5% | 18.0% | 2.1 | 30/30 | 19/30 |
| Mean-length fitness | 12.8% | 23.7% | 18.2% | 18.7% | 2.2 | 30/30 | 14/30 |

Every configuration beats nearest neighbour, so the success rate does not
separate them. Beating nearest insertion does: only 4 of 30 random-search
runs manage it, against 15 of 30 default GP runs. Per-group statistics are in
each folder's `summary.csv` and `tsplib_summary.csv`.

The result folders contain all run records and tables:

- [`layout_diversity-993d1b8`](../results/layout_diversity-993d1b8/): main
  uniform-only versus mixed-training experiment
- [`gp_study`](../results/gp_study/): random search, parameter checks,
  fitness comparison, and TSPLIB results

The summary tables include Mann–Whitney U comparisons, adjusted p-values, and
the A12 effect size. Each run's seed is in `runs.jsonl`, and the code version
is in `metadata.json`.

All **229 unit tests pass** (`python -m pytest`) on the current code. The
smoke experiment (`python -m experiments.run smoke`) also runs the whole
pipeline successfully.

## Comparison with published results

We compare with Gil-Gala et al. [1]. Our rules use the same three inputs and a
similar budget (about 15,000 distinct rules per run). Unlike the paper, we
train on generated maps rather than TSPLIB, and use GP/nearest-neighbour
fitness rather than inverse mean tour length.

Two problems, eil51 and ch130, are in both test sets. The table gives the gap
above the optimal tour (their figures are from their Table 8).

| Method | eil51 | ch130 |
| --- | ---: | ---: |
| Their nearest neighbour | 32.0% | 25.7% |
| Their best GP rule | 12.5% | 9.1% |
| Our nearest neighbour | 20.0% | 24.0% |
| Our median GP run | 8.9% | 11.3% |

Our median run beats their best rule on eil51, and loses on ch130. Their
nearest-neighbour tours are longer than ours, probably from a different start
city or distance rounding, so the gaps are only roughly comparable. Their
rules were also trained on TSPLIB problems of up to thousands of cities, which
likely explains why ours stop beating nearest neighbour on large problems.

The generated-map result applies to our map generator and tested city sizes.
It does not prove mixed training will help for every TSP map. Our parameter
checks changed one setting at a time, so they do not test combinations of
settings.

## References

1. F. J. Gil-Gala, M. Durasević, M. R. Sierra, and R. Varela, “Evolving
   ensembles of heuristics for the travelling salesman problem,” *Natural
   Computing*, vol. 22, pp. 671–684, 2023.
   [doi:10.1007/s11047-023-09968-9](https://doi.org/10.1007/s11047-023-09968-9).
2. G. Reinelt, “TSPLIB—A Traveling Salesman Problem Library,” *ORSA Journal
   on Computing*, vol. 3, no. 4, pp. 376–384, 1991.
   [doi:10.1287/ijoc.3.4.376](https://doi.org/10.1287/ijoc.3.4.376).
3. A. Vargha and H. D. Delaney, “A critique and improvement of the CL common
   language effect size statistics,” *Journal of Educational and Behavioral
   Statistics*, vol. 25, no. 2, pp. 101–132, 2000.
4. S. Holm, “A simple sequentially rejective multiple test procedure,”
   *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.
5. D. S. Johnson and L. A. McGeoch, “Experimental analysis of heuristics for
   the STSP,” in *The Traveling Salesman Problem and Its Variations*, G. Gutin
   and A. P. Punnen, Eds. Boston, MA, USA: Kluwer, 2002, pp. 369–443.
6. A. Arcuri and L. Briand, “A practical guide for using statistical tests to
   assess randomized algorithms in software engineering,” in *Proc. 33rd Int.
   Conf. Software Engineering (ICSE)*, 2011, pp. 1–10.
   [doi:10.1145/1985793.1985795](https://doi.org/10.1145/1985793.1985795).
