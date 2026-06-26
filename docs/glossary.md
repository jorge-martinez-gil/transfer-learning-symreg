# Glossary

Short definitions of the key terms used in this repository. See
[`concepts.md`](concepts.md) for the full explanations.

**Base measure.** One of the four input similarity scores (`a, b, c, d`) that the
evolved formula combines. In the data files these are columns 1–4; column 0 is
the human gold score.

**Chromosome.** A candidate solution: a fixed-length vector of 15 integer genes
that decodes into an arithmetic expression. The portable artefact that gets
transferred.

**Convergence.** How the best fitness improves over generations. Warm-start
transfer typically converges faster (see the convergence figure).

**Cross-corpus generalisation (Mode 2).** Applying a source-trained formula to a
target benchmark with no further training.

**Elitism.** Carrying the best individual of a generation unchanged into the next,
so the best-so-far fitness never decreases.

**Evolutionary computation.** Optimisation by maintaining a population and
iterating selection, crossover and mutation.

**Fitness.** The objective the GA maximises — here the Pearson correlation between
predicted and human similarity scores on the training set.

**Formula.** The interpretable expression decoded from a chromosome, exportable to
text, LaTeX, Python and Java.

**Generation.** One iteration of the GA loop (evaluate → select → recombine →
mutate).

**Genetic algorithm (GA).** The population-based search driving symbolic
regression here (tournament selection, uniform crossover, point mutation,
elitism).

**Genetic programming (GP).** Evolutionary search over programs/expressions,
classically represented as trees.

**Grammatical evolution (GE).** Evolving a linear integer chromosome that a
grammar decodes into an expression — the encoding style used here.

**Gold score.** The human-annotated similarity value used as ground truth
(column 0 of each data file), normalised to `[0, 1]`.

**Interpretability.** The property that a model can be read and understood by a
human; symbolic formulas are interpretable, unlike neural weight matrices.

**MC-30.** Miller & Charles (1991) 30-pair word-similarity benchmark.

**MSE (mean squared error).** Average squared difference between prediction and
gold; scale-sensitive, so large for unscaled formulas even at high correlation.

**Mutation.** Random alteration of genes that maintains diversity; here each gene
is replaced with probability 0.2.

**Negative transfer.** When reusing the source makes the target *worse* than
training from scratch (`transfer_gain < 0`).

**Pearson correlation.** Strength of the linear relationship between two score
vectors; the fitness metric here.

**Population.** The set of chromosomes evolved together (default size 25).

**RG-65.** Rubenstein & Goodenough (1965) 65-pair word-similarity benchmark.

**Relatedness vs. similarity.** *car/road* are related; *car/automobile* are
similar. Benchmarks differ in which they capture, which drives negative transfer.

**Seed.** Initialiser of the random number generator; fixing it makes a run
reproducible.

**SimLex-999.** Hill et al. (2015) 999-pair benchmark measuring *genuine*
similarity (penalising mere relatedness).

**Spearman correlation.** Pearson computed on ranks; measures monotone agreement
and ranking quality.

**Symbolic regression (SR).** Searching over functional forms to discover a
formula that fits data — structure and constants together.

**Tournament selection.** Picking the fittest of a small random subset (size 5) as
a parent.

**Transfer gain.** `transfer_fitness − target_only_fitness`; positive means
transfer helped.

**Transfer learning.** Reusing knowledge from a source task to improve a target
task. Here a symbolic formula is transferred, not neural weights.

**Warm start (Mode 1).** Seeding the target population with the source's best
chromosome so the search begins from a good solution.

**WS-353.** Finkelstein et al. (2001) 353-pair benchmark mixing similarity and
relatedness.
