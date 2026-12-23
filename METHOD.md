# The method, and where it lives in the code

This page walks through the paper's three ideas with its figures, and says for each where the code computes it.
The paper, [arXiv:2612.32783](https://arxiv.org/abs/2612.32783), holds the proofs, the experiments and the related work.
Paths are under `src/vephormer/`, and the configuration fields are those of `configs/published/`.

Throughout, $`G`$ is the graph, $`A`$ its adjacency matrix, $`d_x`$ the degree of $`x`$, and $`P = D^{-1} A`$ its random-walk operator, so that $`(P^k)_{xy}`$ is the probability that a walk of $`k`$ steps from $`x`$ is at $`y`$.
A query is a pair $`(u, v)`$ scored as a candidate edge, the query edge $`e_{uv}`$, and $`G^{+}`$ is $`G`$ with the query edge added.

## Why walk encodings do not work for links as they are

The random-walk positional encoding (RWPE) of a vertex $`x`$ is its sequence of returns, $`((P^k)_{xx})_k`$.
It has two gaps for link prediction.
First, an edge has none, since a walk on $`G`$ visits vertices only.
Second, read on the training graph, the encodings reveal whether the query edge is present: $`P_{uv}`$ is nonzero exactly when $`(u, v)`$ is an edge, and the deeper walks change with it too.
A model then reads the answer off its input, drives its training loss to nearly zero, and scores lower on held-out pairs.

![A five-vertex graph with the query edge between u and v](assets/figures/leak.svg)

## Incidence RWPE: one walk for vertices and edges

On the directed incidence graph, each edge $`\{a, b\}`$ becomes two arcs, $`(a \to b)`$ and $`(b \to a)`$, each a state of the walk.
A walk at a vertex moves to one of its outgoing arcs uniformly, and a walk at an arc moves on to its head, so two of its steps are exactly one step of $`P`$.

![A path graph a-b-c, its walk operator P, and its directed incidence graph with the transition probabilities](assets/figures/directed_incidence.svg)

So the incidence walk never has to be run, since every entry of its powers is an entry of a power of $`P`$.
A token's encoding has two kinds of coordinate over a window of depths $`k`$: its return, and its relative walk probability to each endpoint $`t \in \{u, v\}`$.

| token             | return $`r_k`$                    | relative to an endpoint $`t`$, $`\rho_k`$        |
| ----------------- | --------------------------------- | ------------------------------------------------ |
| vertex $`x`$      | $`(P^k)_{xx}`$, the standard RWPE | $`(P^k)_{xt}`$                                   |
| edge $`\{a, b\}`$ | $`(P^k)_{ab} / d_b`$              | $`\frac{1}{2}\big((P^k)_{at} + (P^k)_{bt}\big)`$ |

An edge's return is a walk between its endpoints, so the query edge's own token already carries resource allocation, $`\mathrm{RA}(u, v) = r_2(e_{uv}) / r_1(e_{uv})`$, and where the token set keeps the common neighbours, the context tokens carry the other common-neighbour heuristics term by term.

**In the code.**

- A configuration lists each token class's encodings under `model.features.v` and `model.features.e`.
  Each entry is a walk on `operator: "P"`, from a `signal` read by a `sensor`, over `exponents: [a, b]`, the depths $`a \le k < b`$.
  In the published configurations a vertex's return is `signal: "self.mean", sensor: "self.mean"`, an edge's is `signal: "self.v/d", sensor: "self.u"`, and the relative encodings are `signal: "query.pair"`.
- `link_prediction/features/spec.py` names every such encoding and refuses one that no kernel computes.
- `link_prediction/features/propagation.py` computes the powers of $`P`$ from the query's endpoints, and `link_prediction/features/factored.py` reads each encoding off them.

## Editable RWPE: every encoding on $`G^{+}`$, at little cost

To remove the leak, every query's encodings are read on $`G^{+}`$, whether or not $`G`$ holds the query edge, so a training positive and the same pair held out read the same graph.
Recomputing the walks on each query's own $`G^{+}`$ would cost a walk from every token of every query.
Instead, adding one edge changes only the rows $`u`$ and $`v`$ of $`P`$, and a rank-two correction carries the walks on $`G`$ onto $`G^{+}`$ exactly.
With $`\Delta = P^{+} - P`$,

```math
\big((P^{+})^{k}\big)_{xy} = (P^{k})_{xy} + \sum_{j=0}^{k-1} \sum_{t \in \{u, v\}} \big((P^{+})^{k-1-j}\big)_{xt}\, (\Delta P^{j})_{ty},
\qquad
(\Delta P^{j})_{ty} = \frac{(P^{j})_{\bar{t} y} - (P^{j+1})_{ty}}{d_t + 1},
```

where $`\bar{t}`$ is the other endpoint.
So every corrected entry of a pair through depth $`K`$ costs $`O(K^2)`$ arithmetic, given walks on $`G`$ that are computed once for the whole graph.
On ogbl-ppa this divides the cost of exact encodings by more than 10,000.

**In the code.**

- `model.canonical: "plus"` reads every encoding on $`G^{+}`$ (`link_prediction/features/canonical.Canonical`).
- `link_prediction/features/corrections.py` holds the corrections, the rank-two one on $`P`$ among them.
- `link_prediction/context_tables.py` evaluates each context token's encodings once on $`G`$ and carries them onto each query's $`G^{+}`$, and `link_prediction/tokenize.py` assembles the query tokens' own.

## Vephormer: a standard transformer over vertices and edges

A query's tokens are the vertices and edges of $`G^{+}`$ near the query edge: within a distance $`\delta`$ of it in the incidence graph, and inside the one-hop ball around $`u`$ and $`v`$.
As $`\delta`$ grows, they add the edges at $`u`$ and $`v`$, then the neighbours, then the edges among the neighbours.

Each token's input is a class embedding, one for vertices and one for edges, plus a projection of its encodings, and of its attributes where the dataset has them.
The trunk is a stack of standard transformer blocks, unmasked, with no message passing and no vertex identifiers, and the score is read at the query edge's own token.
The figures below draw the whole ball around a query from ogbl-ppa.

![A query from ogbl-ppa, its incidence graph, and what a vertex token and an edge token read](assets/figures/ppa_query.svg)

![The query's tokens, each the sum of its walk probabilities, its attributes and its class embedding, fed to a transformer that scores the query edge's token](assets/figures/ppa_tokens.svg)

Where the ball holds more vertices than a budget, they are ranked by walk mass, the probability of the short walks out of an endpoint through the vertex and back.
This ranks common neighbours first, and the others by resource allocation.
Evaluation keeps the top of the ranking, and training samples from it.

**In the code.**

- `model.extent` is $`2\delta`$, so the published 4 keeps the query tokens and the edges at $`u`$ and $`v`$, while 6 adds the neighbours and 8 the edges among them.
  `model.context_cap` is the budget of the ball's vertices kept, which decides which of those edges stay.
- `subgraph_tokens.py` draws the ball (`sample_ball`), ranks it by walk mass (`return_mass`), and lays the tokens out (`assemble_tokens`).
- `subgraph_transformer.SubgraphVephormer` is the model, and `transformer.py` its blocks, whose attention (`VarlenSelfAttention`) runs over each query's own tokens.
  `model.layer_stack: "A^4"` is four unmasked blocks, of width `model.hidden_dim` with `model.num_heads` heads.
- `link_prediction/train.run_vephormer` trains and evaluates one run, and `link_prediction/cli.py` is `train-link`.
