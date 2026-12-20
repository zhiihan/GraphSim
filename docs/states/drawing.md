# Drawing graphs

{py:func}`graphsim.draw` draws a register (or a [graph code](/codes/graph-codes.md), with
its inputs ringed) with matplotlib, in the colors and layouts of the
[graphsim-wasm app](https://github.com/zhiihan/graphsim-wasm). It needs
`pip install "graphstatesim[extra]"`.

```python
>>> import graphsim

>>> gr = graphsim.GraphRegister(3)
>>> for q in range(3):
...     gr.H(q)
...
>>> gr.CZ(0, 1)
>>> gr.CZ(1, 2)

>>> ax = graphsim.draw(gr)  # a matplotlib Axes; draw on your own with ax=...
>>> ax = graphsim.draw(gr, mode="zx", layout="circle")
```

There are three modes. `"vop"` (the default) fills each node with the color of
its vertex operator and writes its index and the operator's name (`labels="vop"`, `"index"` or `"none"` change that). `"stabilizer"` draws the stabilizer
graph of Elliott, Eastin and Caves: a solid or hollow node, a loop for $S$ and a
minus sign for $Z$. `"zx"` reads that graph as a ZX diagram, with green $Z$
spiders, red $X$ spiders, blue Hadamard edges and the phases written out. One
state in each:

![The same six-qubit state drawn with mode vop, stabilizer and zx](/images/graphregister/draw-modes.png)

The stabilizer and ZX drawings of a state whose vertex operators cannot be
drawn directly use another graph for the same state (found by local
complementations), so their edges can differ from the stored graph's. `layout`
is `"force"` (the default), `"circle"`, `"grid"`, `"tree"` or `"rings"`, or give
`positions`.
