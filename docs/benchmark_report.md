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
nearest-neighbour tour on average. A score below 1 is better than nearest
neighbour. Lower is better.

| Test maps | Uniform-only training | Mixed training | What we found |
| --- | ---: | ---: | --- |
| All 60 maps | 0.945 | 0.943 | No reliable overall difference |
| Clustered, 50 cities | 0.965 | 0.955 | Mixed training did better |

The clustered 50-city result passes our statistical check. The all-map result
does not. The other five test groups also show no reliable difference.

## What we ran

We ran each setup 30 times. Each run trained one GP rule and selected its
final rule using shared validation maps. We tested the selected rules on the
same 60 unseen generated maps.

| Setup | Training maps |
| --- | --- |
| A: uniform-only | 10 uniform maps |
| B: mixed | 5 uniform maps and 5 clustered maps |

Training map sizes were random from 20 to 50 cities. Test maps covered
uniform and clustered layouts with 50, 100, and 200 cities. We also tested the
rules on 12 TSPLIB problems with 51 to 280 cities. These use published best
tour lengths as a reference.

We used the GP settings from our design: population 200, 100 generations,
crossover 1.0, mutation 0.02, and maximum depth 8. GP run seeds were 0 to 29.
Map seeds, settings, and the code version are recorded in the result folders'
`metadata.json` files.

## What the graphs show

### Convergence graphs

![Layout experiment convergence](../results/layout_diversity-993d1b8/convergence.png)

The horizontal axis is the generation. The vertical axis is the best
GP/nearest-neighbour score found so far on the training maps. Lower is better.
The solid line is the middle result across the 30 runs. The shaded band shows
the middle half of the runs.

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

On the 12 TSPLIB problems, default GP's middle result was an 18.5% gap above
the published optimum. The mean gap was 18.0%. The best run's gap was 10.7%,
and the worst run's gap was 21.8%. GP beat nearest neighbour on all 30 overall
run results. It beat nearest insertion on 15 of 30.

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
search, 18.5% versus 19.6%, and that difference passed the statistical check.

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
made, a result can look meaningful by chance. The adjusted p-value accounts
for making these seven checks. Smaller values mean stronger evidence of a real
difference. We used 0.05 as the cut-off.

For clustered 50-city maps, the adjusted p-value is **0.0067**, which is below
0.05. For all maps, it is **0.8118**, which is above 0.05. This does not prove
the setups are identical. It means we found evidence of a difference in the
first case, but not in the second. An adjusted p-value is not the probability
that our conclusion is wrong.

## Baselines, tests, and source of results

Nearest neighbour is the main baseline. Random search is the search-method
baseline. Nearest insertion is also shown in the saved analysis as an extra
reference. We report the best, worst, mean, middle value, and standard
deviation across runs. We also report the share of runs that beat nearest
neighbour.

The result folders contain all run records and tables:

- [`layout_diversity-993d1b8`](../results/layout_diversity-993d1b8/): main
  uniform-only versus mixed-training experiment
- [`gp_study`](../results/gp_study/): random search, parameter checks,
  fitness comparison, and TSPLIB results

The summary tables include Mann–Whitney U comparisons, adjusted p-values, and
the A12 effect size. The full seed and code-version records are in each
folder's `metadata.json`.

The saved test run reported **219 tests passed** at commit `84ec2e4`. The GP
pipeline smoke check also completed successfully. We did not rerun tests to
write this report.

## How this relates to published work

Gil-Gala et al. [1] evolved TSP next-city rules and tested them on 70 Euclidean
TSPLIB problems, using 49 for training and 21 for testing. They reported tour
quality over 30 executions and compared with nearest neighbour, nearest
insertion, other GP rules, and known solutions. They found evolved rules
outperformed classic heuristics on parts of their test set. Their competitive
ensembles did better still, with extra computation.

Our GP rules use the same general idea of evolving a next-city scoring rule.
We use one rule at a time, generated maps for the main study, and
GP/nearest-neighbour fitness. The paper used TSPLIB maps for training and
testing and inverse mean tour length as fitness. We therefore cannot make a
direct numerical comparison with its reported results. Our TSPLIB results
instead compare our tours with published optimum lengths on the same named
problems.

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
