# TSP GP design and architecture

## Project aim

The system evolves one rule for choosing the next city in a TSP tour. The rule
is an expression tree. At each step, it scores every unvisited city. The
constructor visits the highest-scoring city, recalculates the features, and
continues until every city has been visited. It then returns to city 0.

The experiment asks whether including clustered maps in the training set
improves the performance of evolved rules on unseen maps, compared with
training only on uniform maps.

## Experimental setup

| Condition | Training maps per run |
| --- | --- |
| A | 10 uniform maps |
| B | 5 uniform maps and 5 clustered maps |

Each training map has a random city count from 20 to 50. Both conditions use
the same 10 validation maps, balanced between uniform and clustered layouts,
and the same 60 test maps. The test set has 10 maps for each combination of
layout (uniform or clustered) and city count (50, 100, or 200). Each condition
has 30 runs with seeds 0 to 29. Map seeds are fixed formulas in
`experiments/configs.py`, so every run sees the same validation and test maps.

## Programming language

We used Python 3.13. Our results were produced with Python 3.13.3 and 3.13.18.
NumPy lets us score every candidate city in one step, which keeps the many
tour constructions fast enough for 30 runs per condition. SciPy provides the
Mann–Whitney U test, and matplotlib draws the charts. No evolutionary
computation framework is used; all GP parts are written in this repository.
The exact library versions are pinned in `requirements.txt`, and the README
gives the setup commands.

## Module and component structure

![Module and component structure](diagrams/module_structure.png)

| Component | Main files | Responsibility |
| --- | --- | --- |
| Experiment setup and runner | `experiments/configs.py`, `experiments/run.py` | Define conditions, settings, seeds and maps, run each condition, save results |
| TSP search | `tsp/gp.py`, `tsp/random_search.py` | Run the pair-breeding loop on the training maps, select the final rule on the validation maps, provide random-search comparison |
| TSP rule evaluation | `tsp/fitness.py`, `tsp/constructor.py`, `tsp/features.py`, `tsp/primitives.py` | Score a rule, construct tours, calculate features and evaluate the expression tree |
| TSP maps and distances | `tsp/instance.py`, `tsp/datasets.py`, `tsp/tsplib.py` | Represent maps, generate uniform and clustered maps, read TSPLIB instances |
| Baselines | `tsp/baselines.py` | Construct nearest-neighbour and nearest-insertion tours |
| GP engine (problem-independent) | `GP/pair_breeding.py`, `GP/algorithm.py`, `GP/initialisation.py`, `GP/tree.py`, `GP/variation.py`, `GP/selection.py` | Provide the two search loops (Gil-Gala et al.'s pair breeding, and a generic loop), tree creation and operations, crossover, mutation, and tournament selection |
| Results and analysis | `experiments/results.py`, `experiments/analyse.py`, `experiments/stats.py`, `experiments/plots.py`, `experiments/tsplib_eval.py` | Save and read results, calculate statistics, create charts, evaluate TSPLIB tours |

The `GP/` engine has two search loops, and neither contains any TSP code.
`GP/pair_breeding.py` is Gil-Gala et al.'s loop: random pairing, crossover
then mutation, and their survivor rule. The TSP uses it through `tsp/gp.py`,
which adds only the TSP fitness and the validation step. `GP/algorithm.py` is
a generic loop with tournament selection and elitism. The two loops need
different settings classes, because crossover and mutation mean different
things in each: in the generic loop they are alternative ways to make a child,
so their rates must add up to at most 1; in pair breeding every pair is
crossed over and each child may then also be mutated.

A new problem supplies only its terminals, function set and fitness function,
and can use either loop without touching `tsp/`. The symbolic regression
example in `symreg/` shows this, and a test checks that `GP/` and `symreg/`
never load TSP code. The README's "Adding a new problem" section gives the
steps.

## Flow of one GP run

![Flow of one GP run](diagrams/algorithm_flow.png)

![How a rule constructs and scores a tour](diagrams/tour_construction.png)

The experiment runner creates training and validation maps from their
configuration and seeds. GP only uses those maps. It returns one final rule,
selected on validation performance. The runner then uses that rule on the
separate test maps and saves the results. Test maps do not affect training or
final-rule selection.

## Representation and tour construction

Each individual is a tree made of function and terminal nodes. The tree is
stored as nested tuples, for example `("+", "D_cn", 0.5)`. The terminal names
are replaced by values for the candidate cities. NumPy evaluates the rule for
all candidates at once.

| Terminal | Meaning |
| --- | --- |
| `D_cn` | Distance from the current city to a candidate |
| `D_in` | Distance from the start city to a candidate |
| `D_c` | Distance from the current city to the centroid of the other unvisited cities, excluding the candidate |
| `0.1` to `1.0` | Numeric constants in steps of 0.1 |

When one city remains, `D_c` is 0.0 because no other unvisited cities remain
to form a centroid. The function set is:

| Arity | Functions |
| --- | --- |
| Binary | `+`, `-`, protected `/`, `max`, `min` |
| Unary | negation, square, protected square root, exponential, protected natural logarithm, `max0`, `min0` |

Protected division returns 1 when the denominator is near zero. Protected
square root uses the square root of the absolute input. Protected logarithm
uses the log of the absolute input with a small positive floor. Exponential
input is clipped to avoid overflow.

Every tour starts at city 0. The constructor scores all unvisited cities,
selects the highest priority, marks it visited, and recalculates the features.
It repeats until every city has been visited and appends city 0 to close the
tour. This makes a closed tour that visits every city once. If priorities
tie, the city with the lowest index is selected.

## Fitness

The main training fitness is:

```text
mean over training maps of:
    GP tour length / nearest-neighbour tour length
```

Fitness is minimised. A ratio below 1 means the GP rule made a shorter tour
than nearest neighbour on average. Nearest-neighbour tour lengths are
calculated once and cached for the training maps. Fitness is also cached for
each distinct tree, since the same rule on the same maps always has the same
score. Invalid tours and non-finite lengths receive infinite fitness.

Nearest neighbour is the main tour-construction baseline. It is simple,
deterministic, and its tour length gives an easy reference for interpreting
the GP score.

The main layout experiment uses this NN-normalised fitness. The separate
`fitness_mean_length` setting is an ablation that uses raw mean tour length.

## Initialisation

The run starts with 200 randomly generated rules. Ramped half-and-half [2]
creates them using both Full and Grow trees.

## Selection, variation, and survival

### Parent pairing

At the start of each generation, the 200 rules are shuffled. The shuffled
list is split into pairs. These are the parents for that round. The parents
are paired at random, not selected by tournament.

### Crossover and mutation

For each pair:

1. One-point crossover is applied first with probability 1.0. One random
   subtree from each parent is exchanged to make two children.
2. Each child is considered separately for subtree mutation with probability
   0.02. Mutation replaces a random subtree with a newly grown tree of depth 2.
3. If an operation would make a tree deeper than 8, the operation is rejected
   and the original tree is kept.

Mutation is applied after crossover. The two probabilities are not competing
choices.

### Survival

Each pair of parents is replaced by two survivors, so the population stays at
200:

1. The child with the better fitness always survives.
2. The second survivor is chosen by a size-2 tournament among both parents and
   the other child.

The better child keeps the search moving forward. The tournament lets a good
parent survive when the other child is worse.

## Termination and parameter settings

Every run completes 100 generations. There is no fitness-threshold early
stopping. Generation 0 is the initial population, followed by 100 rounds of
breeding. The random seed is passed to a run-local random number generator so
the run can be reproduced. Using the full generation budget keeps the
computational effort consistent across runs.

| Setting | Main value | Rationale |
| --- | ---: | --- |
| Population size | 200 | Gil-Gala et al.'s value [1]. It gives about 15,000 distinct rules per run, a similar budget to theirs |
| Generations | 100 | Gil-Gala et al.'s value [1]. Most of the improvement comes in the first 25 generations, and later gains are small (see the convergence graphs in the benchmark report) |
| Crossover rate | 1.0 | Gil-Gala et al.'s value [1]. Every pair is crossed over; mutation then adds small changes |
| Mutation rate | 0.02 per child | Gil-Gala et al.'s value [1, Table 3]. A low rate, because crossover already changes every pair |
| Maximum tree depth | 8 | Close to Gil-Gala et al.'s limit of 255 nodes [1], which is the size of a full binary tree of depth 8. Small rules are also easier to read |
| Initial tree depths | 2 to 4 | Ramped half-and-half over several depths gives varied starting shapes [2, 3] while keeping first rules small |
| Grow terminal probability | 0.3 | Lets Grow trees stop early, so they differ in shape from Full trees |
| Mutation subtree depth | Up to 2 | Keeps mutation a small change, so it does not undo what crossover has built |
| Survivor tournament size | 2 | A small tournament: a weak parent or child can still survive, which keeps some variety in the population |
| Runs per condition | 30 | The minimum the assignment brief requires. Independent seeds show how much results vary from run to run |

We checked the main settings with a sensitivity study (see the benchmark
report). Population sizes 100 and 400, mutation rate 0.1, and maximum depth 17
(a common limit since Koza [2]) gave no reliable improvement on the generated
test maps. Population 100 did about as well as 200 with half the evaluations.
So the default settings are a reasonable choice, though not proven to be the
best.

## Validation and final-rule selection

The best rule from each generation is saved as a candidate. This gives 101
candidates, including generation 0 and generation 100. Once evolution ends,
each candidate is scored on the shared validation maps using the same
NN-normalised fitness. The candidate with the lowest validation fitness is
returned as the final rule for that run.

Test maps are evaluated only after this selection. They are not used to train
the GP, select the final rule, or tune its settings.

## Links to the literature

Gil-Gala et al. [1] evolve TSP next-city priority rules as expression trees.
Their method uses the same three distance features, constants and function
types, ramped half-and-half initialisation, one-point crossover, subtree
mutation, and survivor process. Our implementation follows their single-rule
approach and does not implement their ensemble methods.

Koza [2] describes expression-tree GP, Full and Grow tree construction, and
ramped half-and-half initialisation. We use these methods to represent rules
and create a varied starting population. Ryan and Azad [3] discuss varied
initial tree shapes, which supports our use of both Full and Grow methods.

The main difference from Gil-Gala et al. is fitness. Their method minimises
inverse average tour length. We minimise the average GP-to-nearest-neighbour
ratio so that scores can be interpreted relative to a simple baseline. The
benchmark report describes the results and the limits of comparing our study
with the published experiments.

## Changes from the earlier project design

Our first idea was to evolve a Flappy Bird controller. We changed the project
to a TSP construction heuristic because tour length gives us a clear measure
of performance, nearest neighbour gives us a simple baseline, and unseen maps
let us test whether a rule generalises.

The first TSP question was whether GP could beat nearest neighbour and work on
larger unseen maps. After reviewing the related work, we narrowed it to the
controlled comparison of uniform-only training against mixed-layout training.
That makes the effect of clustered training maps the focus of the experiment.

The GP settings shown above match the presentation design. The use of
NN-normalised fitness is the documented adaptation from Gil-Gala et al.'s
inverse mean-tour-length fitness. The validation set makes final-rule
selection separate from test evaluation. We report this protocol explicitly
so test maps remain held out.

After submission, we were asked whether adding symbolic regression would be
easy or would interfere with the TSP code. In response, we moved the
pair-breeding loop from `tsp/gp.py` into `GP/pair_breeding.py`, so any
problem can use it. We confirmed that this left the results unchanged: rerun
runs match the saved records exactly.

## References

1. F. J. Gil-Gala, M. Durasević, M. R. Sierra, and R. Varela, “Evolving
   ensembles of heuristics for the travelling salesman problem,” *Natural
   Computing*, vol. 22, pp. 671–684, 2023.
   [doi:10.1007/s11047-023-09968-9](https://doi.org/10.1007/s11047-023-09968-9).
2. J. R. Koza, *Genetic Programming: On the Programming of Computers by Means
   of Natural Selection*. Cambridge, MA: MIT Press, 1992.
3. C. Ryan and R. M. A. Azad, “Sensible initialisation in Chorus,” in
   *Proceedings of the European Conference on Genetic Programming*, Lecture
   Notes in Computer Science, vol. 2610, 2003, pp. 394–403.
