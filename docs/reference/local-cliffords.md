# Local Clifford operators

```python
>>> import graphsim
```

There are 24 single-qubit Cliffords, up to global phase. GraphSim names each
one with two characters: a Pauli (`I`, `X`, `Y`, `Z`) and a letter `A` to `F`.
{class}`~graphsim.LocCliffOp` can be made from that name, from its index 0 to
23, or from the two parts:

```python
>>> h = graphsim.LocCliffOp("YC")    # the Hadamard
>>> h.op
10
>>> h.get_name()
'YC'
>>> h.get_matrix()  # a 2 x 2 complex NumPy array
array([[ 0.70710677+0.j,  0.70710677+0.j],
       [ 0.70710677+0.j, -0.70710677+0.j]], dtype=complex64)
>>> graphsim.LocCliffOp(2, 2).get_name()  # Pauli Y (2), letter C (2)
'YC'

>>> gr = graphsim.GraphRegister(1)
>>> gr.VOP(0, graphsim.LocCliffOp("YB"))  # apply S
>>> gr.vop_list()  # S after the starting H
['IF']
```

Each name equals a product of $H$ and $S$ matrices, up to global phase. In
the table, the rightmost letter acts first, so $HS$ means "apply $S$, then
$H$".

| Name | Gate | Name | Gate | Name | Gate | Name | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `IA` | $I$ | `XA` | $X$ | `YA` | $Y$ | `ZA` | $Z$ |
| `IB` | $HSSHS$ | `XB` | $S^\dagger$ ($SSS$) | `YB` | $S$ | `ZB` | $HSSHSSS$ |
| `IC` | $HSSHSSH$ | `XC` | $HSS$ | `YC` | $H$ | `ZC` | $SSH$ |
| `ID` | $SSSHS$ | `XD` | $SSHSH$ | `YD` | $SHS$ | `ZD` | $HSH$ |
| `IE` | $SHSH$ | `XE` | $SSHS$ | `YE` | $SSSHSH$ | `ZE` | $HS$ |
| `IF` | $SH$ | `XF` | $SSSH$ | `YF` | $SHSSHSSH$ | `ZF` | $SHSS$ |

`tests/core/test_local_clifford_mapping.py` checks this table against the
matrices.
