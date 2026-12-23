# Split decomposition

A *split* of a graph is a cut with at least two qubits on each side whose edges
join every qubit of some subset of one side to every qubit of some subset of the
other. Cutting a graph along its splits gives a tree of small graphs. Each one is
a clique, a star, or a *prime* graph, which has no split of its own. Cutting along
the *strong* splits, the ones that no other split crosses, makes this tree unique
(Cunningham).

For a graph state, the two sides of a split share one ebit at most, and local
complementation keeps the splits ([LC classes](/states/lc-classes.md)). So the
tree describes how the entanglement of the whole class is laid out.
{cite:t}`connolly2026efficient` use it to prepare graph states from small pieces
([arXiv:2603.23892](https://arxiv.org/abs/2603.23892)), and
{cite:t}`connolly2026local` to count LC classes
([arXiv:2602.23825](https://arxiv.org/abs/2602.23825)). Their code is at
[Optimizing_complete_multipartite_and_clique_star_graphs](https://github.com/Nicholas-Connolly/Optimizing_complete_multipartite_and_clique_star_graphs).
GraphSim's is written separately.

## Decompose a register

{py:obj}`split_decomposition() <graphsim.GraphRegister.split_decomposition>`
reads the graph of a register. It ignores the VOPs and does not change the
register. A line of four qubits is cut in the middle, into two stars:

```python
>>> import graphsim

>>> def graph(n, edges):
...     reg = graphsim.GraphRegister(n)
...     for v in range(n):
...         reg.H(v)
...     for a, b in edges:
...         reg.CZ(a, b)
...     return reg
>>> line = graph(4, [(0, 1), (1, 2), (2, 3)])
>>> d = line.split_decomposition()
>>> d
<SplitDecomposition of 4 qubits: 0 clique, 2 star, 0 prime>
>>> d.nodes
[<SplitNode star [0, 1, 4] center 1>, <SplitNode star [2, 3, 5] center 2>]
>>> d.marker_pairs
[(4, 5)]
>>> d.splits()
[{0, 1}]
```

The numbers 4 and 5 are *markers*. A marker stands for everything beyond one edge
of the tree. Qubits keep their numbers, 0 to $n-1$, and the markers of tree edge
$k$ are $n+2k$ and $n+2k+1$. Here, marker 4 is where the first star sees the
second.

| On the decomposition | Gives |
| --- | --- |
| `nodes` | the nodes of the tree |
| `marker_pairs` | the edges of the tree |
| `splits()` | the smaller side of each strong split |
| `is_prime` | whether the graph is prime: connected, with 5 or more qubits and no split |
| `is_distance_hereditary` | whether no node is prime |
| `recompose()` | a register with the original graph and identity VOPs |

| On a node | Gives |
| --- | --- |
| `kind` | `"clique"`, `"star"`, `"prime"`, or `"single"` for an isolated qubit |
| `vertices`, `edges` | its qubits and markers, and the edges between them |
| `center` | the center of a star, otherwise `None` |
| `register()` | its own graph state; qubit `i` stands for `vertices[i]` |

A graph with several connected components gets a tree for each. Two joined qubits
count as a clique. The numbering depends only on the graph.

## Read the result

To get the edges of the graph back, start with the edges inside each node that
join two qubits: 0–1 and 2–3 in the line above. Across a marker pair, everything
joined to one marker is joined to everything joined to the other. Marker 4 is
joined to 1 and marker 5 to 2, which gives the edge 1–2.

A longer line has more splits, and each one adds a node. Set $k$ of `splits()` is
the cut at pair $k$ of `marker_pairs`:

```python
>>> d = graph(6, [(v, v + 1) for v in range(5)]).split_decomposition()
>>> d.splits()
[{0, 1}, {0, 1, 2}, {4, 5}]
>>> d.marker_pairs
[(6, 7), (8, 9), (10, 11)]
>>> [node.vertices for node in d.nodes]
[[0, 1, 6], [2, 7, 8], [3, 9, 10], [4, 5, 11]]
```

Splits that cross each other are not listed. A star with center 0 and leaves 1, 2
and 3 has the splits {0, 1} | {2, 3} and {0, 2} | {1, 3}, and cutting along one
rules out the other. So a star or a clique stays whole, and a graph that is one
has nothing to cut:

```python
>>> graph(4, [(0, 1), (0, 2), (0, 3)]).split_decomposition().splits()
[]
```

## Prime graphs

A ring of five or more qubits is prime. A leaf or a pair of twins (two qubits with
the same neighbors, apart from each other) always makes a split:

```python
>>> ring = graph(5, [(v, (v + 1) % 5) for v in range(5)])
>>> ring.split_decomposition().is_prime
True
>>> ring.add_edge(0, 5)  # a leaf on qubit 0
>>> d = ring.split_decomposition()
>>> d.is_prime
False
>>> d.nodes
[<SplitNode star [0, 5, 6] center 0>, <SplitNode prime [1, 2, 3, 4, 7]>]
```

## Splits and LC classes

LC-equivalent graphs have the same splits. The kinds can change, because a local
complementation turns a star into a clique and back:

```python
>>> other = line.copy()
>>> other.local_complement(1)
>>> other.split_decomposition().splits()
[{0, 1}]
>>> [node.kind for node in other.split_decomposition().nodes]
['clique', 'star']
```

Different splits therefore prove that two graphs are not LC equivalent. The same
splits do not prove that they are, so use
{py:obj}`lc_equivalent() <graphsim.GraphRegister.lc_equivalent>` for that.

## Put the pieces together

`recompose()` gives the graph back. The same can be done with qubits: prepare each
node as its own graph state, with a qubit for each marker, then apply a CZ and
measure both qubits in $X$ for each marker pair. What is left is the original
state, up to Paulis:

```python
>>> d = line.split_decomposition()
>>> d.recompose().adjacency_list() == line.adjacency_list()
True
>>> pieces = graph(6, [e for node in d.nodes for e in node.edges])
>>> for a, b in d.marker_pairs:
...     pieces.CZ(a, b)
...     outcomes = pieces.measure(a, "X", force=0), pieces.measure(b, "X", force=0)
>>> [s[:5] for s in pieces.canonical_stabilizers()][:4]
['+XIXZ', '+ZXIX', '+IZXZ', '+IIZX']
>>> line.canonical_stabilizers()
['+XIXZ', '+ZXIX', '+IZXZ', '+IIZX']
```

## How it is computed

There are two algorithms, which share only the final numbering. `method` picks
one, and the result is the same.

**`"incremental"`**, the default, is the algorithm of {cite:t}`gioan2012`
([arXiv:1104.3283](https://arxiv.org/abs/1104.3283)). It inserts the qubits one at a time into the tree, in lexicographic breadth-first
order. For each one it visits only the smallest part of the tree that spans its
neighbors. The new qubit joins a node, goes on an edge of the tree, or merges the
visited nodes into one prime node. The paper proves a bound of
$O((n+m)\,\alpha(n+m))$ for $n$ qubits and $m$ edges, where $\alpha$, the inverse
Ackermann function, is at most 4 in practice. GraphSim differs in its data
structures: a union-find over the nodes of the tree, and edges to removed markers
that are dropped when next read.

**`"edge_tests"`** looks for a split that separates the two ends of an edge
$a$–$b$. With $a$ on side $A$ and $b$ on side $B$, two other qubits $u$ in $A$ and
$v$ in $B$ must be joined exactly when $u$ is joined to $b$ and $v$ to $a$. Where
that fails, $u$ in $A$ forces $v$ in $A$. A split exists unless these rules tie
all the other qubits together, which two searches over bitset rows decide in
$n^2/64$ steps. A test that finds a split cuts the graph there. One that does not
puts $a$ and $b$ in one group for good. So there are fewer than $3n$ tests, and
$O(n^3/64)$ steps. At the end, neighboring cliques merge, and so do neighboring
stars joined center to leaf.

Times in seconds, for one run on one core of a cloud machine:

| Graph | Qubits | Edges | `"incremental"` | `"edge_tests"` |
| --- | --- | --- | --- | --- |
| Line | 1,000 | 999 | 0.0007 | 0.055 |
| Random, 6 neighbors on average | 1,000 | 2,969 | 0.0012 | 0.11 |
| Random, half of all edges | 1,000 | 249,754 | 0.041 | 0.11 |
| Line | 4,000 | 3,999 | 0.0023 | 3.4 |
| Random, 6 neighbors on average | 4,000 | 12,014 | 0.0040 | 6.9 |
| Random, half of all edges | 4,000 | 3,999,554 | 0.72 | 6.1 |
| Line | 128,000 | 127,999 | 0.084 | not run |
| Random, 6 neighbors on average | 128,000 | 383,964 | 0.34 | not run |

## How it is tested

`tests/core/test_split_decomposition.py` runs both algorithms on every graph.

- The strong splits match a search over every cut, on all graphs of up to 5
  qubits and on random ones of 6 to 10.
- Both algorithms give the same result on random graphs of up to 300 qubits.
- Every node is of the kind it claims, no two neighbors could be merged, and
  `recompose()` gives the graph back.
- Local complementations leave `splits()` as it was.
- Fusing the pieces gives the original state, up to Paulis.

## Where next

- [LC classes](/states/lc-classes.md) are the states that local Cliffords connect.
- [Drawing graphs](/states/drawing.md) draws a register, such as a node's `register()`.
