# Loss decoder: notes and limits


- With `method="enumerate"` the arbitrary-basis decoder enumerates the $2^{n+1}$
  elements of the register's stabilizer group, and a Pauli decoder the
  $2^{n-k}$ logical operators, so each extra qubit at least doubles the time and
  memory. `method="register"` avoids this (see [Choosing a method](/loss-decoding/methods.md)). The only
  hard limit is 63 code qubits (qubit sets are 64-bit masks). The decision tree
  is walked once and cached, so `success_probability` is a polynomial
  evaluation. Walking it is exponential for every method, so for large codes
  estimate the success probability with `sample`.
- Strategies that factor into stabilizers on disjoint supports are skipped, as in
  LTdecode, and in the arbitrary basis ties between equally good strategies go to
  the last one in a fixed order. LTdecode's order depends on its dictionary
  insertion order, so on graphs with ties the success probability can differ
  slightly from LTdecode's.
- Only integer arithmetic is used for the tree and plain multiplication for the
  powers, and `sample` draws from a fixed generator, so results are the same on
  every machine.
