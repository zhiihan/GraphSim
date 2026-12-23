"""
Pybind11 bindings for GraphSim
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__: list[str] = ['Circuit', 'CircuitInstruction', 'CircuitRepeatBlock', 'CompiledDetectorSampler', 'CompiledMeasurementSampler', 'ConcatenatedCode', 'ConcatenatedDecoder', 'FusionBasis', 'FusionDecoder', 'GateTarget', 'GraphCode', 'GraphRegister', 'LocCliffOp', 'LossDecoder', 'NoiseEvent', 'ShotResult', 'SplitDecomposition', 'SplitNode', 'StabilizerGraph', 'VopGraph', 'ZxGraph', 'default_fast_cphase', 'lco_H', 'lco_S', 'lco_X', 'lco_Y', 'lco_Z', 'repr_mode', 'set_default_fast_cphase', 'set_repr_mode', 'supported_gates', 'target_combiner', 'target_inv', 'target_pauli', 'target_rec', 'target_x', 'target_y', 'target_z']
class LocCliffOp:
    """
    Class representing a Local Clifford Operator.
    """
    @staticmethod
    def mult_phase(op1: LocCliffOp, op2: LocCliffOp) -> str:
        """
                    The phase of the product of two Paulis: ``op1 * op2 = phase * (op1 * op2 as a LocCliffOp)``.
        
                    Returns ``"+"``, ``" i"``, ``"-"`` or ``"-i"``. Both operators must be Paulis.
        """
    @typing.overload
    def __init__(self, op: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Construct by its assigned integer, in range(24).
        """
    @typing.overload
    def __init__(self, signsymb: typing.SupportsInt | typing.SupportsIndex, permsymb: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
                    Construct from Pauli and permutation integers.
        
                    Args:
                        signsymb (int): A Pauli integer representing "I", "X", "Y" or "Z" in the range [0, 3].
                        permsymb (int): A permutation integer in the range [0, 5].
        """
    @typing.overload
    def __init__(self, s: str) -> None:
        """
        Construct from string representation (e.g. 'IA').
        """
    def __repr__(self) -> str:
        ...
    def conjugate(self, other: LocCliffOp) -> tuple[LocCliffOp, str]:
        """
                    Conjugate this Pauli by a local Clifford: ``other * self * other^dagger``.
        
                    Returns ``(image, sign)``: the Pauli it becomes, and ``"+"`` or ``"-"``.
                    ``self`` must be a Pauli and is not changed.
        """
    def get_matrix(self) -> numpy.typing.NDArray[numpy.complex64]:
        """
        Get the matrix representation of the operator.
        """
    def get_name(self) -> str:
        """
        Get the string representation of the operator.
        """
    def herm_adjoint(self) -> LocCliffOp:
        """
        Get the Hermitian adjoint of the operator.
        """
    def isXY(self) -> bool:
        """
        Check if the operator is X or Y type.
        """
    def is_diagonal(self) -> bool:
        """
        Check if the operator is diagonal.
        """
    @property
    def op(self) -> int:
        """
        The operator's index, in range(24).
        """
    @op.setter
    def op(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class SplitNode:
    """
            One node of a SplitDecomposition: a clique, a star or a prime graph.
    
            Its vertices are qubits and markers. For an n-qubit register, a number
            below n is a qubit and one from n up is a marker, which stands for the
            rest of the graph beyond one edge of the tree.
            
    """
    def __repr__(self) -> str:
        ...
    def register(self) -> GraphRegister:
        """
        The node's own graph state, with identity VOPs. Qubit i of it stands for ``vertices[i]``.
        """
    @property
    def center(self) -> int | None:
        """
        The center of a star, otherwise None.
        """
    @property
    def edges(self) -> list[tuple[int, int]]:
        """
        The edges between the node's vertices, as (a, b) with a < b.
        """
    @property
    def kind(self) -> str:
        """
        ``"clique"``, ``"star"``, ``"prime"``, or ``"single"`` for an isolated qubit. Two joined qubits are a clique.
        """
    @property
    def vertices(self) -> list[int]:
        """
        The qubits and markers of the node, ascending.
        """
class SplitDecomposition:
    """
            The split decomposition of a register's graph, from GraphRegister.split_decomposition().
    
            A tree (one per connected component) whose nodes are small graphs. It is
            unique, and it is numbered in a way that depends only on the graph.
            
    """
    def __repr__(self) -> str:
        ...
    def recompose(self) -> GraphRegister:
        """
        A register with the original graph and identity VOPs.
        """
    def splits(self) -> list[set[int]]:
        """
                    The strong splits, those that no other split crosses, one per marker pair.
        
                    Each is given by its smaller side within its connected component (the
                    side with the smallest qubit when they are equal). Local
                    complementation does not change them.
        """
    @property
    def is_distance_hereditary(self) -> bool:
        """
        Whether no node is prime: each component can be built by adding leaves and twins.
        """
    @property
    def is_prime(self) -> bool:
        """
        Whether the graph is prime: connected, with 5 or more qubits and no split.
        """
    @property
    def marker_pairs(self) -> list[tuple[int, int]]:
        """
        The edges of the tree, as pairs of markers: pair k is (num_qubits + 2k, num_qubits + 2k + 1).
        """
    @property
    def nodes(self) -> list[SplitNode]:
        """
        The nodes of the tree.
        """
    @property
    def num_qubits(self) -> int:
        """
        The number of qubits of the register.
        """
class VopGraph:
    """
            The graph and vertex operators of a register, from GraphRegister.vop_graph().
    
            Its ``repr`` lists each vertex's operator and neighbors. It does not
            follow later changes to the register.
            
    """
    def __repr__(self) -> str:
        ...
    @property
    def adjacency(self) -> list[set[int]]:
        """
        The set of neighbors of each vertex.
        """
    @property
    def vops(self) -> list[str]:
        """
        The name of each vertex operator, as in GraphRegister.vop_list().
        """
class StabilizerGraph:
    """
            A state as a stabilizer graph, from GraphRegister.stabilizer_graph().
    
            The graph of Elliott, Eastin and Caves (quant-ph/0703278). It stands for
            :math:`|+\\rangle` on every qubit, CZ on every edge, then on each qubit Z
            (a minus sign), S (a loop) and H (a hollow node), in that order. Its
            ``repr`` lists each vertex's markings and neighbors. It does not follow
            later changes to the register.
            
    """
    def __repr__(self) -> str:
        ...
    @property
    def adjacency(self) -> list[set[int]]:
        """
        The set of neighbors of each vertex.
        """
    @property
    def hollow(self) -> list[bool]:
        """
        Whether each node is hollow (H) instead of solid.
        """
    @property
    def loop(self) -> list[bool]:
        """
        Whether each node has a loop (S).
        """
    @property
    def negative(self) -> list[bool]:
        """
        Whether each node has a minus sign (Z).
        """
class ZxGraph:
    """
            A state as a ZX diagram, from GraphRegister.zx_graph().
    
            The stabilizer graph with each vertex as a spider with one output: a
            solid node is a green Z spider and a hollow node a red X spider, and the
            loop and sign become the phase. An edge between two spiders of the same kind is a
            Hadamard edge, and an edge between a Z and an X spider is a plain wire.
            Its ``repr`` lists each spider's phase and neighbors. It does not follow
            later changes to the register.
            
    """
    def __repr__(self) -> str:
        ...
    @property
    def adjacency(self) -> list[set[int]]:
        """
        The set of neighbors of each vertex.
        """
    @property
    def phases(self) -> list[int]:
        """
        The phase of each spider in units of :math:`\\pi/2`: 0, 1, 2 or 3.
        """
    @property
    def spiders(self) -> list[str]:
        """
        The kind of each spider, ``"Z"`` or ``"X"``.
        """
class GraphRegister:
    """
    A quantum register representing a graph state and local Clifford operators.
    """
    def CX(self, control: typing.SupportsInt | typing.SupportsIndex, target: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Controlled-NOT (CX) gate between control and target vertices.
        """
    def CZ(self, v1: typing.SupportsInt | typing.SupportsIndex, v2: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Controlled-Phase (CZ) gate between two vertices.
        """
    def H(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Hadamard gate to a vertex.
        """
    def I(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).
        """
    def Id(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).
        """
    def S(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Phase rotation (S gate) to a vertex.
        """
    def SQRT_X(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply a square root of X to a vertex, as Stim's SQRT_X.
        """
    def SQRT_X_DAG(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply the inverse of SQRT_X to a vertex.
        """
    def SQRT_Y(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply a square root of Y to a vertex, as Stim's SQRT_Y.
        """
    def SQRT_Y_DAG(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply the inverse of SQRT_Y to a vertex.
        """
    def S_DAG(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply the inverse of S to a vertex.
        """
    def VOP(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: LocCliffOp) -> None:
        """
        Apply a local Clifford operation to a vertex.
        """
    def X(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Bit flip (X gate) to a vertex.
        """
    def Y(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply a Pauli Y to a vertex.
        """
    def Z(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Phase flip (Z gate) to a vertex.
        """
    def __add__(self, other: GraphRegister) -> GraphRegister:
        """
        Syntactic sugar for merge: reg1 + reg2.
        """
    def __copy__(self) -> GraphRegister:
        ...
    def __deepcopy__(self, memo: dict) -> GraphRegister:
        ...
    def __init__(self, num_qubits: typing.SupportsInt | typing.SupportsIndex = 0, *, seed: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
                    Initialize a quantum register with 'num_qubits' qubits, all in :math:`|0\\rangle`.
        
                    Args:
                        num_qubits (int): The number of qubits.
                        seed (int | None): Seed for random measurement outcomes, in range(2**64).
                            The same seed gives the same outcomes on every run and platform.
                            None seeds from the operating system.
        """
    def __len__(self) -> int:
        """
        Return the number of qubits in the register.
        """
    def __repr__(self) -> str:
        """
        The state as text, in the form chosen with graphsim.set_repr_mode.
        """
    def add_edge(self, v1: typing.SupportsInt | typing.SupportsIndex, v2: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Add an edge between two vertices.
        """
    def adjacency_list(self) -> list[set[int]]:
        """
        Get the adjacency list of the graph.
        """
    def adjacency_matrix(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        Get the adjacency matrix of the graph as a NumPy array (entries are 0 or 1).
        """
    def canonical_form(self) -> GraphRegister:
        """
                    Return a copy of the register in canonical form. The state does not change.
        
                    Canonical form is reduced form in which every neighbor of a qubit
                    whose :math:`c` is :math:`H` has a higher index (Definition III.2 of arXiv:2109.10210).
                    It is unique: two registers hold the same state, up to global phase,
                    exactly when their canonical forms have the same edges and VOPs.
        """
    def canonical_key(self) -> tuple[tuple, tuple]:
        """
                    A hashable key for the state: (VOP names, sorted edges) of the canonical form.
        
                    Two registers have the same key exactly when they hold the same state,
                    up to global phase, so the key can be used to count states, e.g. with
                    collections.Counter.
        """
    def canonical_stabilizers(self) -> list[str]:
        """
                    The stabilizer generators in Stim's canonical form.
        
                    Same format as stabilizer_list(), and the same generators that Stim's
                    TableauSimulator.canonical_stabilizers() gives for the same state. The
                    list is unique to the state, so it can be compared directly.
        """
    def copy(self) -> GraphRegister:
        """
        Return an independent copy of the register, generator state included.
        """
    def del_edge(self, v1: typing.SupportsInt | typing.SupportsIndex, v2: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Delete an edge between two vertices.
        """
    def identity(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Apply Identity gate to a vertex (no-op, but resizes the register if out of bounds).
        """
    def is_canonical(self) -> bool:
        """
        Whether the register is in canonical form.
        """
    def is_reduced(self) -> bool:
        """
        Whether the register is in reduced form.
        """
    def lc_equivalent(self, other: GraphRegister) -> bool:
        """
        Whether the two states are related by local Cliffords on each qubit (labels kept). See lc_operation.
        """
    def lc_operation(self, other: GraphRegister) -> list[LocCliffOp] | None:
        """
                    Local Cliffords that turn this state into ``other``'s, or None.
        
                    Returns one LocCliffOp per qubit such that applying ``VOP(v, ops[v])``
                    to every qubit gives the state of ``other`` (same ``canonical_key``,
                    up to global phase). Returns None when no local Clifford does it, or
                    when the registers have different sizes. Qubit labels are kept, so
                    this does not look for relabellings (graph isomorphism).
        
                    Bouchet's test in the form of Van den Nest, Dehaene and De Moor,
                    Phys. Rev. A 70, 034302 (2004): polynomial, O(n^4).
        """
    def lc_rewrite(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
                    Rewrite the graph by local complementation about v, keeping the state.
        
                    The edges among v's neighbors are toggled and the VOPs of v and its neighbors
                    absorb the difference, so the state is the same: as a gate this is equivalent to
                    the identity. Only the representation (graph and VOPs) changes. Use it to move
                    between graphs of one state; local_complement changes the state.
        """
    def lc_sequence(self, other: GraphRegister) -> list[int] | None:
        """
                    Local complementations that turn this register's graph into ``other``'s, or None.
        
                    Returns vertices ``v1, v2, ...`` such that ``local_complement``
                    about each in turn gives ``other``'s edges. Use ``lc_rewrite``
                    instead to keep the state (it updates the VOPs); ``lc_operation``
                    then gives the local Cliffords that are left. Only the graphs are
                    compared, VOPs are ignored. Returns None when the graphs are not LC
                    equivalent or have different sizes. Labels are kept.
        
                    Built from the solution of Bouchet's test (see ``lc_operation``): at
                    most 2n local complementations (short, but not always the shortest),
                    found in O(n^4).
        """
    def local_complement(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
                    Local complementation of the graph about v: toggle every edge between v's neighbors.
        
                    The VOPs are left alone, so the state changes (to one LC-equivalent to it). This is
                    equivalent to the app's ``LC v`` command. lc_rewrite does the same to the graph but
                    keeps the state.
        """
    def measure(self, vertex: typing.SupportsInt | typing.SupportsIndex, basis: str = 'Z', *, force: typing.SupportsInt | typing.SupportsIndex | None = None) -> int:
        """
                        Measure a qubit in ``basis`` ("X", "Y" or "Z"): 0 for the +1 eigenvalue, 1 for -1.
        
                        ``force`` (0 or 1) picks the outcome when it is random, and is ignored when the
                        state determines it.
        """
    def merge(self, other: GraphRegister) -> GraphRegister:
        """
        Merge another GraphRegister with this one, returning a new combined register.
        """
    def num_qubits(self) -> int:
        """
        Get the number of qubits in the register.
        """
    def print_adjacency_list(self) -> str:
        """
        Return the adjacency list as a string.
        """
    def reduced_form(self) -> GraphRegister:
        """
                    Return a copy of the register in reduced form. The state does not change.
        
                    In reduced form every VOP is :math:`cz`, with :math:`c \\in \\{I, S, H\\}`
                    and :math:`z \\in \\{I, Z\\}` (:math:`z` applied first), and no edge joins
                    two qubits whose :math:`c` is :math:`H`
                    (Definition III.1 of arXiv:2109.10210). A state has many reduced forms.
        """
    def split_decomposition(self, method: str = 'incremental') -> SplitDecomposition:
        """
                    The split decomposition of the graph: its unique tree of cliques, stars and prime graphs.
        
                    A split is a cut with at least two qubits on each side whose edges join
                    every qubit of some subset of one side to every qubit of some subset of
                    the other. VOPs are ignored, and the register does not change. Each
                    connected component gets its own tree.
        
                    ``method`` picks the algorithm, not the result. ``"incremental"``
                    inserts the qubits one by one (Gioan, Paul, Tedder and Corneil,
                    arXiv:1104.3283) and is almost linear in qubits plus edges.
                    ``"edge_tests"`` looks for a split across one edge at a time, in
                    O(n^3/64), and is there to check the other.
        """
    def stabilizer_graph(self) -> StabilizerGraph:
        """
                    The state as a stabilizer graph, whatever ``repr_mode()`` is.
        
                    Shows the same text as the register's own ``repr`` in ``"stabilizer"``
                    mode, and is the graph that ``graphsim.draw(reg, mode="stabilizer")``
                    draws. A vertex operator that cannot be written as a loop, a sign and
                    a hollow node is removed by local complementations on a copy, so the
                    edges can differ from adjacency_list(). The register does not change.
        """
    def stabilizer_list(self) -> list[str]:
        """
        Get the list of stabilizer generators.
        """
    def toggle_edge(self, v1: typing.SupportsInt | typing.SupportsIndex, v2: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Toggle an edge between two vertices.
        """
    def vop_graph(self) -> VopGraph:
        """
                    The stored graph and vertex operators, whatever ``repr_mode()`` is.
        
                    Shows the same text as the register's own ``repr`` in ``"vop"`` mode.
        """
    def vop_list(self) -> list[str]:
        """
        Get the list of local Clifford operators.
        """
    def zx_graph(self) -> ZxGraph:
        """
                    The state as a ZX diagram, whatever ``repr_mode()`` is.
        
                    The graph of stabilizer_graph() with the loops and signs written as
                    phases. Shows the same text as the register's own ``repr`` in ``"zx"``
                    mode, and is what ``graphsim.draw(reg, mode="zx")`` draws.
        """
    @property
    def fast_cphase(self) -> bool:
        """
                    Use the :math:`O(d)` CZ update rules of Hu and Khesin (arXiv:2109.10210).
        
                    If True, CZ (and CX) use the paper's rules whenever one operand's
                    vertex operator maps :math:`Z` to :math:`\\pm Z`, with :math:`d` the operands' degree. In the
                    other cases they use the original algorithm. The state is the same
                    either way, but the graph and vertex operators can differ. A new
                    register starts with graphsim.default_fast_cphase() (False unless
                    changed). Copies and merged registers keep their setting.
        """
    @fast_cphase.setter
    def fast_cphase(self, arg0: bool) -> None:
        ...
class GateTarget:
    """
    A target of a circuit instruction: a qubit, an inverted qubit, a Pauli on a qubit, a measurement record lookback such as rec[-1], or the '*' combiner.
    """
    def __eq__(self, arg0: typing.Any) -> bool:
        ...
    def __hash__(self) -> int:
        ...
    def __init__(self, value: typing.Any) -> None:
        """
        Make a target from a qubit index, a GateTarget, or target text such as '!3', 'X2' or 'rec[-1]'.
        """
    def __repr__(self) -> str:
        ...
    def __str__(self) -> str:
        ...
    @property
    def is_combiner(self) -> bool:
        ...
    @property
    def is_inverted_result_target(self) -> bool:
        ...
    @property
    def is_measurement_record_target(self) -> bool:
        ...
    @property
    def is_qubit_target(self) -> bool:
        ...
    @property
    def is_x_target(self) -> bool:
        ...
    @property
    def is_y_target(self) -> bool:
        ...
    @property
    def is_z_target(self) -> bool:
        ...
    @property
    def pauli_type(self) -> str:
        ...
    @property
    def qubit_value(self) -> int | None:
        ...
    @property
    def value(self) -> int:
        """
        The qubit index, or the (negative) record lookback.
        """
class CircuitInstruction:
    """
    One instruction of a circuit.
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: typing.Any) -> bool:
        ...
    def __init__(self, name: str, targets: typing.Any = (), gate_args: typing.Any = (), *, tag: str = '') -> None:
        ...
    def __repr__(self) -> str:
        ...
    def __str__(self) -> str:
        ...
    def gate_args_copy(self) -> list[float]:
        ...
    def targets_copy(self) -> list[GateTarget]:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def tag(self) -> str:
        ...
class Circuit:
    """
    A circuit in a subset of Stim's circuit language, run on a GraphRegister.
    
    Every circuit GraphSim accepts is also a valid stim.Circuit: stim.Circuit(str(c)) round-trips.
    """
    __hash__: typing.ClassVar[None] = None
    def __add__(self, arg0: Circuit) -> Circuit:
        ...
    def __eq__(self, arg0: typing.Any) -> bool:
        ...
    def __getitem__(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> typing.Any:
        ...
    def __iadd__(self, arg0: Circuit) -> Circuit:
        ...
    def __init__(self, stim_program_text: str = '') -> None:
        ...
    def __iter__(self) -> collections.abc.Iterator:
        ...
    def __len__(self) -> int:
        ...
    def __mul__(self, repetitions: typing.SupportsInt | typing.SupportsIndex) -> Circuit:
        ...
    def __ne__(self, arg0: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __rmul__(self, repetitions: typing.SupportsInt | typing.SupportsIndex) -> Circuit:
        ...
    def __str__(self) -> str:
        ...
    def append(self, name: typing.Any, targets: typing.Any = (), arg: typing.Any = None, *, tag: str = '') -> None:
        """
        Append an instruction by name, targets and parens arguments, or append a CircuitInstruction, CircuitRepeatBlock or Circuit.
        """
    def append_from_stim_program_text(self, stim_program_text: str) -> None:
        ...
    def clear(self) -> None:
        ...
    def compile_detector_sampler(self, *, seed: typing.SupportsInt | typing.SupportsIndex | None = None) -> CompiledDetectorSampler:
        """
        Return a Pauli-frame sampler of detection events and observable flips.
        """
    def compile_sampler(self, *, seed: typing.SupportsInt | typing.SupportsIndex | None = None) -> CompiledMeasurementSampler:
        """
        Return a Pauli-frame sampler of measurement records. It follows the same distribution as simulate_shot, and a seed gives the same samples on every machine and for any batch size.
        """
    def copy(self) -> Circuit:
        ...
    def simulate_shot(self, seed: typing.SupportsInt | typing.SupportsIndex | None = None) -> ShotResult:
        """
        Run one noisy shot on a GraphRegister. Returns the measurement record, detection events, observable flips and the final register. The same seed gives the same shot.
        """
    def transmission(self) -> list[float]:
        """
                    The probability that each qubit is still there at the end of the circuit, one per qubit.
        
                    The product of (1 - p) over the HERALDED_ERASE(p) applied to the qubit since it was last
                    reset (R, RX, RY, MR, MRX, MRY), following SWAPs, with REPEAT blocks unrolled. For a code
                    prepared by GraphCode.encoder_circuit() followed by erasures, pass the entries of the code
                    qubits to LossDecoder as its transmission.
        """
    @property
    def num_detectors(self) -> int:
        ...
    @property
    def num_measurements(self) -> int:
        ...
    @property
    def num_observables(self) -> int:
        ...
    @property
    def num_qubits(self) -> int:
        ...
class CircuitRepeatBlock:
    """
    A REPEAT block of a circuit.
    """
    def __init__(self, repeat_count: typing.SupportsInt | typing.SupportsIndex, body: Circuit, *, tag: str = '') -> None:
        ...
    def body_copy(self) -> Circuit:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def repeat_count(self) -> int:
        ...
    @property
    def tag(self) -> str:
        ...
class NoiseEvent:
    """
    One noise event that fired in a shot.
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: NoiseEvent) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def gate(self) -> str:
        """
        The instruction's name, e.g. 'Z_ERROR'.
        """
    @property
    def instruction(self) -> int:
        """
        Index of the instruction among those executed, REPEAT blocks unrolled.
        """
    @property
    def measurement(self) -> int | None:
        """
        The record entry it wrote (a herald bit) or flipped (a noisy measurement), or None for Pauli noise.
        """
    @property
    def paulis(self) -> str:
        """
        One Pauli per qubit, e.g. 'XZ'. Empty for a flipped measurement result.
        """
    @property
    def qubits(self) -> list[int]:
        """
        The qubits it acted on.
        """
class ShotResult:
    """
    The outcome of Circuit.simulate_shot.
    """
    @property
    def detectors(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        Detection events: each detector's parity XOR its noiseless value.
        """
    @property
    def erased(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        One flag per measurement record entry: True where a qubit of that measurement was lost (a HERALDED_ERASE fired on it) since it was last reset.
        """
    @property
    def errors(self) -> list[NoiseEvent]:
        """
        The noise events that fired, in order, as NoiseEvent objects.
        """
    @property
    def flipped(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        One flag per measurement record entry: True where noise flipped the result (a measurement flip, or Pauli noise that anticommutes with what was measured).
        """
    @property
    def frame(self) -> str:
        """
        The Pauli frame at the end of the shot: one of I, X, Y, Z per qubit, the Pauli noise the state carries relative to a noiseless shot.
        """
    @property
    def lost(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        One flag per qubit: True where the qubit was lost (a HERALDED_ERASE fired on it) and has not been reset since. Pass it to LossDecoder.run with the register.
        """
    @property
    def measurements(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        The measurement record, herald bits included.
        """
    @property
    def observables(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        Observable flips: each observable's parity XOR its noiseless value.
        """
    @property
    def register(self) -> GraphRegister:
        """
        A copy of the GraphRegister after the shot.
        """
class CompiledMeasurementSampler:
    """
    Samples measurement records from a circuit.
    """
    def sample(self, shots: typing.SupportsInt | typing.SupportsIndex, *, bit_packed: bool = False) -> numpy.ndarray:
        """
        Return a bool array of shape (shots, num_measurements). With bit_packed, a uint8 array of shape (shots, ceil(num_measurements / 8)) instead, 8 results per byte, first in the lowest bit, as in Stim.
        """
class CompiledDetectorSampler:
    """
    Samples detection events and observable flips.
    """
    def sample(self, shots: typing.SupportsInt | typing.SupportsIndex, *, append_observables: bool = False, separate_observables: bool = False, bit_packed: bool = False) -> typing.Any:
        """
        Return detection events of shape (shots, num_detectors), with observables appended or returned separately if asked. With bit_packed, each row is packed 8 bits per byte, first in the lowest bit, as in Stim.
        """
class GraphCode:
    """
            A quantum error-correcting code defined by a register and its input vertices.
    
            The register holds a stabilizer state on n + k qubits, k of which are
            inputs. Its state is (H ⊗ E)|Φ+>, where E encodes k logical qubits into
            the other n (code) qubits: each input is like a |+> joined to the code
            qubits by CZs. For a graph state this is the graph code of Schlingemann
            and Werner, and the logical Z of an input is Z on its neighbors (Hwang
            and Heo, arXiv:1511.05647); with VOPs, any stabilizer code can be
            written this way. The register is copied, so later changes to it don't change
            the code.
    
            Pauli strings are over the code qubits in the order of ``qubits``, with
            a sign, in the format of ``GraphRegister.stabilizer_list()``.
        
    """
    @staticmethod
    def from_circuit(circuit: Circuit, input: typing.SupportsInt | typing.SupportsIndex, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> GraphCode:
        """
                    The code of the state a Circuit prepares from |0...0>.
        
                    ``input`` is the progenitor qubit. Only one progenitor qubit is supported
                    for now, so the result is an [[n, 1, d]] code on the other qubits. The
                    circuit may use any gate the simulator supports, not only H and CZ.
        
                    The circuit is run once without noise, so noise channels and
                    HERALDED_ERASE are ignored. Measurements are allowed (their random
                    outcomes come from ``seed``), but the state afterwards must still have
                    the input maximally entangled with the other qubits.
        
                    Raises ValueError if the circuit has fewer than 2 qubits or the input
                    is out of range or not maximally entangled with the other qubits.
        """
    @staticmethod
    def from_edges(edges: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex]], input: typing.SupportsInt | typing.SupportsIndex, num_vertices: typing.SupportsInt | typing.SupportsIndex | None = None) -> GraphCode:
        """
                    The code of the graph state with the given edges ``[(i, j), ...]``.
        
                    ``input`` is the progenitor qubit, a vertex of the graph. Only one
                    progenitor qubit is supported for now, so the result is an [[n, 1, d]]
                    code on the other n vertices. The graph has ``num_vertices`` vertices
                    (default: one more than the largest vertex given), so isolated
                    vertices can be included.
        
                    Raises ValueError for a self-loop, a repeated edge, a vertex outside
                    ``num_vertices``, or an input that is not maximally entangled with the
                    other vertices.
        """
    def __init__(self, register: GraphRegister, inputs: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        """
                    The code of a register with the given input vertices.
        
                    Raises ValueError if there are no inputs, an input is repeated or
                    out of range, every vertex is an input, or the inputs are not
                    maximally entangled with the other qubits (then no code exists).
        """
    def __repr__(self) -> str:
        ...
    def canonical_logicals(self) -> tuple[list[str], list[str]]:
        """
                    The logical X and Z operators in canonical form, as a pair (logical_x, logical_z).
        
                    Each is reduced by the stabilizers (in their canonical form), so it
                    depends only on the code and its logical operators, not on the graph:
                    two registers that define the same code give the same strings, even
                    when logical_x() and logical_z() differ by stabilizers. These are the
                    same logical operators as logical_x() and logical_z(), but usually
                    not as light.
        """
    def distance(self, max_weight: typing.SupportsInt | typing.SupportsIndex | None = None) -> int | None:
        """
                    The code distance: the least weight of a logical operator that is not a stabilizer.
        
                    Exact. It searches Paulis by weight, or walks all 2^(n+k) elements of
                    the stabilizer group when that is cheaper, so it suits codes up to a
                    few dozen qubits, or larger codes of small distance. With max_weight,
                    returns None as soon as it knows the distance is larger.
        """
    def encoder_circuit(self) -> Circuit:
        """
                    A circuit that encodes the k logical qubits.
        
                    Logical qubit i starts on qubit inputs[i] and every code qubit starts
                    in any state (they are reset to |+>). The circuit applies H to the
                    inputs, the CZs of the graph, measures the inputs in X and fixes the outcomes with
                    classical feedback (``CZ rec[-1] 3``), then applies the code qubits'
                    VOPs. Afterwards X_i and Z_i of the input state are logical_x()[i] and
                    logical_z()[i] on the code qubits. Valid Stim.
        """
    def logical_x(self) -> list[str]:
        """
        The logical X operator of each logical qubit: the code part of the stabilizer element that is Z on its input.
        """
    def logical_z(self) -> list[str]:
        """
        The logical Z operator of each logical qubit: the code part of the stabilizer element that is X on its input
        (for a graph state, Z on the input's neighbors).
        """
    def min_weight_logical(self, max_weight: typing.SupportsInt | typing.SupportsIndex | None = None) -> str | None:
        """
        A nontrivial logical operator of least weight (its sign is +), or None if it weighs more than max_weight.
        """
    def stabilizers(self) -> list[str]:
        """
        The n - k stabilizer generators, in canonical (reduced row echelon) form.
        """
    @property
    def inputs(self) -> list[int]:
        """
        The input vertices, one per logical qubit.
        """
    @property
    def k(self) -> int:
        """
        Number of logical qubits (input vertices).
        """
    @property
    def n(self) -> int:
        """
        Number of code qubits.
        """
    @property
    def qubits(self) -> list[int]:
        """
        The code qubits: every vertex that is not an input, in increasing order.
        """
    @property
    def register(self) -> GraphRegister:
        """
        A copy of the register the code was made from.
        """
class LossDecoder:
    """
            Loss-tolerant measurement of a logical qubit of a graph code.
    
            A qubit may be lost, and is only found out to be lost when measured. The decoder measures
            code qubits one at a time and chooses the next from which earlier attempts succeeded
            (Bell, Pettersson and Paesani, PRX Quantum 4, 020328, Sec. II). Its choices depend only
            on the earlier outcomes, so the decision tree can be walked exactly.
    
            ``basis`` is 'X', 'Y' or 'Z' to measure that logical Pauli (Algorithm 1), or 'arbitrary'
            for a measurement in an arbitrary basis of a code with one logical qubit, by stabilizer
            pathfinding (Algorithm 2). The default method, 'greedy', needs no enumeration and a
            decoding costs polynomial time. method='enumerate' is the paper's policy: building it
            takes time and memory exponential in the number of code qubits (milliseconds at 7,
            doubling or worse with each qubit added). method='optimal' is the best possible policy
            for small codes. Walking the decision tree is exponential for every method. The hard
            limit is 63 code qubits.
    
            Once the code is prepared, the decoder only measures its qubits: ``initial_state`` gives
            a State to step through a decoding with any policy, ``decode`` replays the decoder's
            own, and ``run`` performs it on a register, such as the register of a
            Circuit shot whose qubits HERALDED_ERASE may have lost.
        
    """
    class Action:
        """
        A single-qubit measurement the decoder asks for: a vertex of the register and a basis.
        """
        def __eq__(self, arg0: LossDecoder.Action) -> bool:
            ...
        def __hash__(self) -> int:
            ...
        def __repr__(self) -> str:
            ...
        def instruction(self) -> CircuitInstruction | None:
            """
            The measurement as a CircuitInstruction (MX, MY or M), or None for an arbitrary-basis target.
            """
        @property
        def basis(self) -> str:
            """
            'X', 'Y' or 'Z' for a Pauli measurement, 'arbitrary' for the target qubit of an
            arbitrary-basis logical measurement.
            """
        @property
        def qubit(self) -> int:
            """
            The vertex of the register to measure.
            """
    class Strategy:
        """
                A way to teleport the logical qubit onto ``target`` by Pauli measurements (arbitrary-basis decoding).
        
                ``pattern`` maps each qubit to measure to 'X', 'Y' or 'Z'; it never includes the target.
                ``checks`` are the two stabilizers (Pauli strings over the code qubits, identity on the
                target) whose union is the pattern.
            
        """
        def __repr__(self) -> str:
            ...
        def pauli_string(self, qubits: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> str:
            """
            The pattern as a Pauli string over `qubits` (identity at the target).
            """
        @property
        def checks(self) -> tuple[str, str]:
            ...
        @property
        def pattern(self) -> dict:
            ...
        @property
        def target(self) -> int:
            ...
        @property
        def weight(self) -> int:
            ...
    class State:
        """
                Where a loss decoding has got to: which code qubits are lost, and which are measured in which basis.
        
                A value: measure, apply and step_round return a new State, so a decoding can be
                copied and branched from any point. Get the first from LossDecoder.initial_state().
                The caller chooses every attempt, from actions() or with a built-in policy
                (policy_action), and says whether its qubit arrived.
        
                A round is a batch of attempts decided together from the outcomes before it:
                measure and apply are one attempt each, a round of their own; step_round makes
                several at once. Loss does not depend on the round yet.
        
                Code qubits are vertices of the register; masks and arrays are indexed by position
                in code.qubits.
            
        """
        def __copy__(self) -> LossDecoder.State:
            ...
        def __deepcopy__(self, memo: dict) -> LossDecoder.State:
            ...
        def __repr__(self) -> str:
            ...
        def action_mask(self) -> numpy.typing.NDArray[numpy.bool]:
            """
                        actions() as a boolean array of shape (n, 4): row q is code.qubits[q], columns
                        X, Y, Z and arbitrary (always False for a Pauli decoder).
            """
        def actions(self) -> list[LossDecoder.Action]:
            """
                        The attempts worth making: each untouched code qubit in each basis after which,
                        if the qubit arrives, decoding is still possible. Empty once terminal. With Pauli
                        noise, after success: the attempts that are part of a check.
            """
        def apply(self, action: LossDecoder.Action, arrived: bool) -> LossDecoder.State:
            """
            The state after an Action (from actions() or policy_action()), one round; arrived says whether
            its qubit was there.
            """
        def circuit(self) -> Circuit:
            """
                        The measurements so far as a Circuit: MX, MY or M for each Pauli attempt whose qubit
                        arrived, in order, on the code qubits' vertices. Lost qubits and arbitrary-basis
                        attempts are not in it. Valid Stim.
            """
        def error_probability(self, results: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> float:
            """
                        On success: the probability that logical_outcome(results) is wrong all the same.
            
                        It depends on this shot's results and on the decoder's Pauli noise; 0 without noise. In
                        the arbitrary basis: the probability that the target has some Pauli error on top of
                        target_operators(results), its own noise included.
            """
        def key(self) -> tuple[int, int, int, int]:
            """
                        The state as a hashable tuple of four bit masks over code positions: lost,
                        arbitrary, and the X and Z parts of the Pauli measurements (Y sets both). Equal
                        keys mean equal states, whatever the order of the attempts. For memo tables.
            """
        def logical_operator(self) -> str | None:
            """
            Pauli, on success: a logical operator that is read out, as a signed Pauli string over the code
            qubits; else None.
            """
        def logical_outcome(self, results: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> int:
            """
                        Pauli, on success: the value of the logical measurement as a bit (0 for +1), from
                        the result bits of circuit()'s measurements, in order.
            
                        With Pauli noise, corrected by maximum likelihood from the checks that the results
                        complete; error_probability(results) says how sure it is.
            """
        def measure(self, qubit: typing.SupportsInt | typing.SupportsIndex, basis: str, *, arrived: bool = True) -> LossDecoder.State:
            """
                        The state after attempting code qubit ``qubit`` (a vertex) in ``basis``, one round.
            
                        ``basis`` is 'X', 'Y' or 'Z', or 'arbitrary' (an arbitrary-basis decoder's target).
                        ``arrived`` False means the qubit was found lost. Raises ValueError for a vertex that
                        is not a code qubit or was attempted already.
            """
        def observation(self) -> dict:
            """
                        The state as numpy arrays, for a learning agent: ``status`` (n,), ``action_mask``
                        (n, 4), ``adjacency`` (n, n), the code's graph on its qubits (the register's graph,
                        without VOPs), ``input_adjacency`` (n,), which code qubits neighbor an input, and
                        ``round``.
            """
        def policy_action(self, method: str = '') -> LossDecoder.Action | None:
            """
                        What a built-in policy attempts next, or None once it has finished.
            
                        ``method`` is '' (the decoder's own), 'enumerate' (only for a decoder built with it),
                        'greedy', or 'optimal' (needs the decoder's transmission and at most 8 code qubits). A
                        policy remembers the operator or strategy it is working on: it carries on with it
                        when the next step applies the Action this returned, and otherwise starts again
                        from the state. Following it from initial_state() is exactly what decode() replays.
            """
        def status(self) -> numpy.typing.NDArray[numpy.uint8]:
            """
                        Per code qubit (uint8 array, in the order of code.qubits): 0 not attempted, 1 lost,
                        2 X, 3 Y, 4 Z, 5 arbitrary.
            """
        def step_round(self, attempts: collections.abc.Iterable) -> LossDecoder.State:
            """
                        Several attempts on different qubits, decided together: one round.
            
                        Each entry is (Action, arrived) or (qubit, basis, arrived).
            """
        def strategy(self) -> LossDecoder.Strategy | None:
            """
            Arbitrary basis, on success: a complete Strategy; else None.
            """
        def target_operators(self, results: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> dict:
            """
                        Arbitrary basis, on success: where the logical Paulis are on the target.
            
                        The strategy teleports the logical qubit onto the qubit strategy().target. The dict maps
                        'X', 'Y' and 'Z' to a signed Pauli on it: {'X': '-Z', ...} says that measuring -Z there
                        measures the logical X. ``results`` are the result bits of circuit()'s measurements, in
                        order, corrected by maximum likelihood with Pauli noise.
            """
        @property
        def history(self) -> list:
            """
            The attempts so far, as (Action, arrived, round).
            """
        @property
        def lost(self) -> list[int]:
            """
            The code qubits found lost, in order.
            """
        @property
        def measured(self) -> list[LossDecoder.Action]:
            """
            The attempts whose qubit arrived, in order.
            """
        @property
        def possible(self) -> bool:
            """
                        Whether some way to finish could still succeed.
            
                        Exact for a Pauli. For the arbitrary basis it is a linear relaxation: False means no
                        strategy is left, True that one may be.
            """
        @property
        def round(self) -> int:
            """
            The number of rounds so far.
            """
        @property
        def success(self) -> bool:
            """
                        The measurements so far determine the logical measurement.
            
                        For a Pauli, a logical operator is fully measured (logical_operator() names one); for
                        the arbitrary basis, the logical qubit is teleported onto a target measured in the
                        arbitrary basis (strategy() gives one).
            """
        @property
        def terminal(self) -> bool:
            """
                        success, or not possible, or every code qubit attempted.
            
                        With Pauli noise, a success is not terminal while more checks can be completed. The
                        decoder's own policy may stop before that, when no check would help.
            """
    @staticmethod
    def shot_seed(seed: typing.SupportsInt | typing.SupportsIndex, shot: typing.SupportsInt | typing.SupportsIndex) -> int:
        """
        The seed that sample_shots(..., seed=seed) uses for shot number `shot`.
        """
    def __init__(self, code: GraphCode, basis: str, logical: typing.SupportsInt | typing.SupportsIndex = 0, *, transmission: typing.Any = None, method: str = 'greedy', pauli: typing.Any = None) -> None:
        """
                    A decoder for a logical measurement of logical qubit `logical` of the code, in `basis`.
        
                    `transmission`, a float or one probability per code qubit (in the order of
                    code.qubits), lets the decoder rank its choices by it: prefer the operator (or
                    strategy) whose remaining qubits are most likely all there, and for a Pauli,
                    optionally try the least reliable qubit first. These rankings are greedy and
                    not always better, so the decoder keeps whichever policy, the paper's included,
                    succeeds most often at this transmission (see ``policy``); a uniform transmission
                    keeps the paper's. Circuit.transmission() gives the transmission of a circuit.
        
                    `method` chooses how the decoder decides:
        
                    - 'greedy' (the default) lists nothing. Whether decoding has succeeded, and for a Pauli
                      whether it still can, are linear systems over GF(2) in the stabilizer
                      generators, solved in polynomial time; the operator to try next comes from a
                      seeded heuristic search. It is for codes too large to enumerate (up to 63
                      code qubits). In the arbitrary basis it gives up when its search finds no
                      strategy, which can happen while one is left.
                    - 'enumerate' lists every logical operator or strategy and ranks them as the
                      paper does (Bell et al.'s policy, for reproducing their numbers). Building it
                      costs 2^n, so it warns (RuntimeWarning) for codes of more than 9 code qubits.
                    - 'optimal' is the best adaptive policy at `transmission` (required), by
                      dynamic programming over the measured and lost qubits. Its cost grows as 5^n
                      (6^n for the arbitrary basis), so it takes at most 8 code qubits. It is the
                      reference to measure the other two against.
        
                    `pauli` is the Pauli noise on each code qubit before it is measured: (px, py, pz)
                    for every code qubit, or a list with one per code qubit. An outcome in X is then wrong with probability py + pz, and so on. The
                    decoder goes on after a logical operator is measured, to complete checks
                    (stabilizers) that reveal flips, and State.logical_outcome corrects the outcome by
                    maximum likelihood. 'optimal' then maximizes the chance that the logical outcome is
                    there and right; the other two secure the logical operator first. In the arbitrary
                    basis the corrected results are the signs in State.target_operators, and an error on the
                    target itself can't be corrected.
        """
    def __repr__(self) -> str:
        ...
    def branches(self, state: LossDecoder.State, action: LossDecoder.Action, transmission: typing.Any = None) -> list[tuple[float, LossDecoder.State]]:
        """
                    What can come of ``action`` from ``state``: a list of (probability, State).
        
                    The qubit arrives, with its transmission, or is lost. The probabilities sum to 1; an
                    outcome of probability 0 is left out. ``transmission`` is a float or one per code
                    qubit, in the order of code.qubits (default: the decoder's own, or 1).
        """
    def break_even_loss(self) -> float | None:
        """
        The physical loss rate below which the logical loss rate is lower, or None if there is none.
        """
    def decode(self, outcomes: collections.abc.Sequence[bool] = []) -> LossDecoder.State:
        """
                    Replay the decoder's own policy from the outcomes of its attempts so far, as a State.
        
                    outcomes[i] says whether the qubit of the i-th attempt the decoder asked for was there
                    (True) or lost (False). next_action of the State says what to attempt next, or None
                    once decoding has ended.
        """
    def fault_probability(self, transmission: typing.Any = None) -> float:
        """
                    Exact probability that the logical measurement fails: lost, or wrong after correction.
        
                    In the arbitrary basis any Pauli error left on the logical qubit is wrong.
        
                    Uses the decoder's Pauli noise. Without noise it is 1 - success_probability. It walks
                    the decision tree, so it is for small codes; sample_faults estimates it for others.
                    ``transmission`` is as in success_probability.
        """
    def initial_state(self) -> LossDecoder.State:
        """
        The State before any attempt: nothing measured, nothing lost, round 0.
        """
    def logical_operators(self) -> list[str]:
        """
        Pauli bases: the logical operators that measure the Pauli, it times each stabilizer, as signed Pauli strings.
        """
    def loss_distance(self, max_losses: typing.SupportsInt | typing.SupportsIndex | None = None) -> int | None:
        """
                    The loss distance of this decoder: the fewest lost qubits that can make it fail.
        
                    Any ``loss_distance() - 1`` losses are always tolerated, whichever qubits they hit.
                    It belongs to the decoder, so to its basis and its policy (its method), not to the
                    code. It is not GraphCode.distance, the least weight of a logical operator (the d
                    of [[n, k, d]]). A code can tolerate more losses when measuring one logical Pauli
                    than its distance suggests, and a different number for X, Y, Z and the arbitrary
                    basis.
        
                    With max_losses, returns None as soon as it knows the decoder survives every
                    pattern of that many losses. It searches the decision tree with at most t losses
                    for t = 0, 1, ..., about n^t decodings, so it is cheap when the answer is small.
        """
    def next_action(self, state: LossDecoder.State) -> LossDecoder.Action | None:
        """
        What this decoder's own policy attempts next from ``state`` (state.policy_action()), or None
        once it has finished.
        """
    def outcome_counts(self) -> dict[tuple[int, int], int]:
        """
        The successful leaves of the decision tree: {(successes, losses): number of leaves}.
        """
    def run(self, register: GraphRegister, lost: typing.Any, *, state: LossDecoder.State | None = None, max_attempts: typing.SupportsInt | typing.SupportsIndex | None = None) -> tuple[LossDecoder.State, list[int]]:
        """
                    Decode on a register, measuring its code qubits, and return (state, results).
        
                    ``lost[v]`` says whether vertex v was lost, as ``ShotResult.lost`` reports it; a lost
                    qubit is not measured. The register is changed: the qubits the decoder measures are
                    measured. ``results`` are the result bits (0 for +1) of the measurements in
                    ``state.circuit()``, so after a successful Pauli decoding
                    ``state.logical_outcome(results)`` is the logical value. An arbitrary-basis target is
                    not measured: it succeeds when it is not lost, and is left for you to measure in the
                    arbitrary basis.
        
                    Typically: ``shot = circuit.simulate_shot(seed)`` for a circuit of the encoder and
                    HERALDED_ERASE, then ``decoder.run(shot.register, shot.lost)``. ``max_attempts``
                    stops after that many attempts. Pass ``state`` to carry on from a State reached on
                    the same register; ``results`` then has only the new measurements.
        """
    def sample(self, transmission: typing.Any = None, *, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> LossDecoder.State:
        """
        Decode once, each qubit there with probability `transmission` (a float or one per code qubit;
        None: the decoder's own, or 1), and return the final State. Reproducible from the seed.
        """
    def sample_faults(self, transmission: typing.Any, shots: typing.SupportsInt | typing.SupportsIndex, *, seed: typing.SupportsInt | typing.SupportsIndex = 0, first_shot: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.uint8]:
        """
                    Monte Carlo with loss and the decoder's Pauli noise.
        
                    Returns a uint8 array with one entry per shot: 0 if the logical outcome is right, 1 if
                    it is lost, 2 if it is there but wrong after correction (in the
                    arbitrary basis: any Pauli error is left on the logical qubit). The shots are those of
                    sample_shots, which returns False exactly where this returns 1.
        """
    def sample_shots(self, transmission: typing.Any, shots: typing.SupportsInt | typing.SupportsIndex, *, seed: typing.SupportsInt | typing.SupportsIndex = 0, first_shot: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.bool]:
        """
                    Monte Carlo: decode ``shots`` independent shots and return which succeeded, as a bool array.
        
                    Each shot costs one decoding, polynomial in the number of code qubits for
                    method='greedy', so this estimates the success probability of a code whose
                    decision tree is too large to walk. The standard error is sqrt(p (1 - p) / shots).
        
                    Shot i is ``sample(transmission, seed=LossDecoder.shot_seed(seed, first_shot + i))``,
                    so splitting a run into batches with ``first_shot`` gives exactly the same shots, on
                    every machine.
        """
    def strategies(self) -> list[LossDecoder.Strategy]:
        """
        Arbitrary basis: every strategy of the code, by target and then by weight.
        """
    def success_leaves(self) -> list[tuple[list[int], list[int]]]:
        """
        The successful leaves of the decision tree, as (succeeded, lost) lists of code-qubit vertices.
        """
    def success_polynomial(self) -> dict:
        """
                    The probability of success as a multilinear polynomial in the per-qubit transmissions.
        
                    Returns {monomial: coefficient}, where a monomial is a tuple of the code-qubit vertices
                    whose transmissions it multiplies (the empty tuple is the constant term). Setting every
                    transmission to eta gives success_probability(eta).
        """
    def success_probability(self, transmission: typing.Any = None) -> float:
        """
                    Exact probability of a successful logical measurement.
        
                    `transmission` is the probability that a qubit is there: a float for every code
                    qubit, or one per code qubit (in the order of code.qubits). Default: the decoder's own,
                    or 1 (no loss) if it was built without one.
        """
    @property
    def basis(self) -> str:
        ...
    @property
    def code(self) -> GraphCode:
        ...
    @property
    def logical(self) -> int:
        ...
    @property
    def method(self) -> str:
        """
        'enumerate', 'greedy' or 'optimal'.
        """
    @property
    def pauli(self) -> typing.Any:
        """
        The Pauli noise the decoder was built for, one (px, py, pz) per code qubit, or None.
        """
    @property
    def policy(self) -> str:
        """
        How the decoder chooses: 'paper', 'ranked' or 'ranked, least reliable first' for
        method 'enumerate', else the method.
        """
    @property
    def transmission(self) -> typing.Any:
        """
        The per-qubit transmission the decoder was built for, or None.
        """
class ConcatenatedCode:
    """
            A concatenated graph code: every code qubit of a layer is encoded in a block of the next.
    
            ``layers`` are GraphCodes with one logical qubit each, the outermost first. A Pauli on a
            qubit of a layer is that logical Pauli of its block.
        
    """
    def __init__(self, layers: collections.abc.Sequence[GraphCode]) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def flatten(self) -> GraphCode:
        """
                    The same code as one GraphCode, for example to draw it or to simulate its encoder.
        
                    Its input is vertex 0 and physical qubit i is vertex i + 1. The physical qubits of an
                    innermost block are consecutive, as are the blocks of a larger block.
        """
    @property
    def layers(self) -> list[GraphCode]:
        """
        The code of each layer, the outermost first.
        """
    @property
    def n(self) -> int:
        """
        The number of physical qubits.
        """
class ConcatenatedDecoder:
    """
            Loss- and error-tolerant measurement of the logical qubit of a concatenated code.
    
            A LossDecoder runs on every block. When it asks for a qubit in some basis, the block
            below measures that logical Pauli, down to the physical qubits. A block that fails is a
            lost qubit to the layer above (Bell, Pettersson and Paesani, PRX Quantum 4, 020328,
            Sec. IV B).
    
            A block that succeeds passes up its corrected outcome and how likely that is wrong.
            With messages='shot' this is the probability given the block's results in this shot;
            with 'average' it is the block's average error rate, as in the paper.
        
    """
    class Result:
        """
        The result of a logical measurement.
        """
        def __repr__(self) -> str:
            ...
        @property
        def error_probability(self) -> float | None:
            """
            The probability that the outcome is wrong all the same (arbitrary basis: that the target
            has a Pauli error on top of target_operators), or None if it is lost. It is
            computed from the messages, so it is exact for messages='shot' only.
            """
        @property
        def outcome(self) -> int | None:
            """
            The corrected logical outcome as a bit (0 for +1), or None if it is lost or the basis is
            arbitrary.
            """
        @property
        def success(self) -> bool:
            """
            Whether the logical qubit was measured (False: it is lost).
            """
        @property
        def target(self) -> int | None:
            """
            Arbitrary basis: the physical qubit that the logical one was teleported onto, else None.
            """
        @property
        def target_operators(self) -> typing.Any:
            """
            Arbitrary basis: where the logical Paulis are on the target, as in
            LossDecoder.State.target_operators, else None.
            """
    def __init__(self, code: ConcatenatedCode, basis: str, *, transmission: typing.SupportsFloat | typing.SupportsIndex = 1.0, pauli: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None, method: str = 'greedy', messages: str = 'shot') -> None:
        """
                    A decoder for the logical ``basis``, 'X', 'Y', 'Z' or 'arbitrary'.
        
                    ``transmission`` and ``pauli``, (px, py, pz) or None, are the noise on every physical
                    qubit, as in LossDecoder. ``method`` is the LossDecoder method of every block. The
                    decision tree of a block is walked in every layer but the outermost, so those
                    layers need small codes (up to about 14 qubits).
        """
    def __repr__(self) -> str:
        ...
    def decode(self, measure: collections.abc.Callable[[int, str], typing.SupportsInt | typing.SupportsIndex | None]) -> ConcatenatedDecoder.Result:
        """
                    Decode once. ``measure(i, basis)`` is called for each physical qubit the decoder wants.
        
                    It returns the outcome bit (0 for +1) of measuring physical qubit i in 'X', 'Y' or 'Z',
                    or None if the qubit is lost. For a decoder of the arbitrary basis, the basis can be
                    'arbitrary': return anything but None if the qubit is there, and leave it unmeasured. In the flattened code, qubit i is vertex i + 1.
        """
    def fault_probability(self) -> float:
        """
                    Exact probability that the logical outcome is lost or wrong, for messages='average'.
        
                    With messages='shot' (and more than one layer) estimate it with sample_faults.
        """
    def sample_faults(self, shots: typing.SupportsInt | typing.SupportsIndex, *, seed: typing.SupportsInt | typing.SupportsIndex = 0, first_shot: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.uint8]:
        """
                    Monte Carlo at the decoder's noise: 0 if the logical outcome is right, 1 lost, 2 wrong.
        
                    Every physical qubit the decoder asks for is simulated. Reproducible from the seed; a run
                    split into batches with ``first_shot`` gives the same shots.
        """
    def success_probability(self) -> float:
        """
        Exact probability that the logical measurement is not lost.
        """
    @property
    def basis(self) -> str:
        ...
    @property
    def code(self) -> ConcatenatedCode:
        ...
    @property
    def messages(self) -> str:
        ...
    @property
    def method(self) -> str:
        ...
    @property
    def pauli(self) -> tuple[float, float, float]:
        ...
    @property
    def transmission(self) -> float:
        ...
class FusionBasis:
    """
            A rotated Bell basis for a physical fusion: it measures P_a P_b and Q_a Q_b.
    
            Named "PaPb/QaQb": "XX/ZZ" is the usual type-II fusion, "XZ/ZX" measures
            X_a Z_b and Z_a X_b. A local Clifford before the fusion on each side turns one
            basis into another, so there are 6 x 6 = 36. Bases with the same pairing of
            Paulis (P_a with P_b, Q_a with Q_b, the third with the third) read the same
            parities; they differ in what a failure reads and which parity can flip.
        
    """
    @staticmethod
    def all() -> list[str]:
        """
        The names of the 36 bases, starting with 'XX/ZZ'.
        """
    def __eq__(self, arg0: FusionBasis) -> bool:
        ...
    def __hash__(self) -> int:
        ...
    def __init__(self, name: str) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def __str__(self) -> str:
        ...
    def partner(self, pauli: str) -> str:
        """
        The Pauli on b that this basis pairs with `pauli` on a.
        """
    @property
    def name(self) -> str:
        ...
    @property
    def pa(self) -> str:
        ...
    @property
    def pb(self) -> str:
        ...
    @property
    def qa(self) -> str:
        ...
    @property
    def qb(self) -> str:
        ...
class FusionDecoder:
    """
            Loss-tolerant logical fusion of two graph codes: a logical Bell measurement.
    
            The goal is both logical parities X_a X_b and Z_a Z_b of the logical qubits of
            code_a and code_b, from physical fusions between their code qubits and
            single-qubit measurements, as in Bell, Pettersson and Paesani, PRX Quantum 4,
            020328 (2023), Sec. V. A physical fusion of a (in A) with b (in B) in a
            FusionBasis "PaPb/QaQb" can
    
            - succeed: both parities P_a P_b and Q_a Q_b are read;
            - fail (p_fail): the failure basis, chosen before the attempt, is read on each
              qubit: P_a and P_b (failure 'P') or Q_a and Q_b ('Q');
            - be erased (p_erase, or an ancilla photon of a boosted fusion lost), or lose a photon
              on either side (1 - eta_a eta_b): both qubits are gone;
            - flip (p_flip): both parities are read but the one the failure basis does not
              read is wrong (failure in Z leaves only XX exposed).
    
            A parity is known once the parity times a stabilizer of the two codes is a
            product of what was measured: a GF(2) solve in the stabilizer generators,
            polynomial in the number of qubits. Flips are errors, not losses: they do not
            change which parities are known. A stabilizer of the two codes that was measured
            is a check on them, and the readout corrects the most likely flips given the
            checks. ``flip_weight`` makes the policy look for checks and reject doubtful results.
    
            Qubits are named by block and vertex: fusions take a vertex of code_a and one of
            code_b, measurements a block ('A' or 'B') and a vertex. Transmissions are one per
            code qubit, code_a's (in the order of code_a.qubits) then code_b's, or one float.
        
    """
    class Action:
        """
        A fusion of two code qubits, or a single-qubit measurement.
        """
        @staticmethod
        def fuse(a: typing.SupportsInt | typing.SupportsIndex, b: typing.SupportsInt | typing.SupportsIndex, basis: typing.Any = 'XX/ZZ', failure: str = 'P', boost: typing.SupportsInt | typing.SupportsIndex = 0) -> FusionDecoder.Action:
            ...
        @staticmethod
        def measure(block: typing.Any, qubit: typing.SupportsInt | typing.SupportsIndex, pauli: str) -> FusionDecoder.Action:
            ...
        def __eq__(self, arg0: FusionDecoder.Action) -> bool:
            ...
        def __hash__(self) -> int:
            ...
        def __repr__(self) -> str:
            ...
        @property
        def a(self) -> typing.Any:
            """
            Fusion: the vertex of code A.
            """
        @property
        def b(self) -> typing.Any:
            """
            Fusion: the vertex of code B.
            """
        @property
        def basis(self) -> typing.Any:
            """
            Fusion: the FusionBasis.
            """
        @property
        def block(self) -> typing.Any:
            """
            Measurement: 'A' or 'B'.
            """
        @property
        def boost(self) -> typing.Any:
            """
            Fusion: the boost level, 0 for no ancilla photons.
            """
        @property
        def failure(self) -> typing.Any:
            """
            Fusion: the Paulis a failure reads on a and b, e.g. 'ZZ'.
            """
        @property
        def flippable(self) -> typing.Any:
            """
            Fusion: the parity a flip makes wrong (the one a failure does not read), e.g. 'XX'.
            """
        @property
        def is_fusion(self) -> bool:
            ...
        @property
        def pauli(self) -> typing.Any:
            """
            Measurement: 'X', 'Y' or 'Z'.
            """
        @property
        def qubit(self) -> typing.Any:
            """
            Measurement: the vertex.
            """
    class State:
        """
                Where a fusion decoding has got to: which code qubits are lost, measured or fused.
        
                A value: fuse, measure and apply return a new State. Get the first from
                FusionDecoder.initial_state().
            
        """
        def __repr__(self) -> str:
            ...
        def actions(self) -> list[FusionDecoder.Action]:
            """
                        Every action allowed here: each untouched qubit in X, Y and Z, and each pair of
                        untouched qubits (a in A, b in B) in each of the decoder's bases and failure bases
                        (one per distinct pairing and failure), at each of its boost levels. Empty once terminal.
            """
        def apply(self, action: FusionDecoder.Action, outcome: typing.Any, *, flipped: bool = False) -> FusionDecoder.State:
            """
            The state after an Action: outcome 'success', 'fail', 'erased' or 'lost' (or True/False for a
            measurement).
            """
        def checks(self) -> list[str]:
            """
                        After success: the checks on flips, as signed Pauli strings over the code qubits of A then B.
            
                        Each is a stabilizer of the two codes that was measured and that some flip could
                        change, so it must read +1. They are independent; at most 12 are used.
            """
        def circuit(self, offset_b: typing.SupportsInt | typing.SupportsIndex | None = None) -> Circuit:
            """
                        The decoding's measurements as a Circuit (valid Stim).
            
                        Each successful fusion is one MPP of P_a P_b then Q_a Q_b, each failed fusion and
                        each measurement an MX, MY or M; lost qubits are not measured. Vertex v of code A is
                        qubit v and vertex v of code B is qubit offset_b + v (default: the number of vertices
                        of code A's register). Noiseless: flips are not in it.
            """
        def confidence(self, results: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] | None = None) -> float:
            """
                        After success: the probability that the corrected parities are right, given the checks.
            
                        The checks' values come from ``results``, the result bits of circuit()'s
                        measurements, or without them from the flips marked in this state.
            """
        def fuse(self, a: typing.SupportsInt | typing.SupportsIndex, b: typing.SupportsInt | typing.SupportsIndex, basis: typing.Any = 'XX/ZZ', failure: str = 'P', *, outcome: str = 'success', flipped: bool = False, boost: typing.SupportsInt | typing.SupportsIndex | None = None) -> FusionDecoder.State:
            """
                        The state after fusing vertex a of code A with vertex b of code B.
            
                        ``failure`` is 'P' or 'Q', or the Paulis it reads ('ZZ', or 'Z' when both are Z); ``outcome`` is
                        'success', 'fail', 'erased' or 'lost'; ``flipped`` marks a successful fusion
                        whose flippable parity was read wrong; ``boost`` is one of the decoder's boost
                        levels (default: its lowest).
            """
        def key(self) -> tuple[int, int, int, tuple]:
            """
                        The state as a hashable tuple: bit masks over the code qubits of A then B (lost, and
                        the X and Z parts of the single-qubit measurements), then the fused pairs, each with
                        the pairing of its basis, the Pauli a failure would have read on a (0, 1, 2 for X, Y,
                        Z), whether it flipped, and its boost level (0 if fusions never flip, as the level then
                        makes no difference). Equal keys mean equal states, whatever the order of the actions. For memo tables.
            """
        def logical_operators(self) -> tuple[str, str]:
            """
            After success: the operators read for X_a X_b and Z_a Z_b, each the parity times a stabilizer,
            over the code qubits of A then B.
            """
        def logical_outcomes(self, results: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> tuple[int, int]:
            """
                        After success: the logical parities (X_a X_b, Z_a Z_b) as bits (0 for +1).
            
                        ``results`` are the result bits of circuit()'s measurements, in record order. The
                        most likely flips given the checks are corrected.
            """
        def measure(self, block: typing.Any, qubit: typing.SupportsInt | typing.SupportsIndex, pauli: str, *, arrived: bool = True) -> FusionDecoder.State:
            """
            The state after measuring a code qubit ('A' or 'B', vertex) in a Pauli, or finding it lost.
            """
        @property
        def accepted(self) -> bool:
            """
            success, and confidence() is at least w / (1 + w) for the decoder's flip_weight w.
            """
        @property
        def history(self) -> list:
            """
            The actions so far, as (Action, outcome, flipped).
            """
        @property
        def logical_error(self) -> bool:
            """
            After success: whether the corrected parities are still wrong, given the flips marked in this state.
            """
        @property
        def lost(self) -> list:
            """
            The code qubits found lost or erased, as ('A' or 'B', vertex).
            """
        @property
        def num_fusions(self) -> int:
            """
            The number of successful fusions.
            """
        @property
        def possible(self) -> bool:
            """
            Whether some way to finish could still succeed. False means no policy can succeed from here.
            """
        @property
        def success(self) -> bool:
            """
            Both X_a X_b and Z_a Z_b are known: the logical fusion succeeded.
            """
        @property
        def terminal(self) -> bool:
            """
            success, or not possible: nothing is left to decide. With a flip_weight (and p_flip > 0), a
            success is terminal only once every qubit is used, as more fusions can add checks.
            """
        @property
        def xx_recovered(self) -> bool:
            """
            X_a X_b is known.
            """
        @property
        def zz_recovered(self) -> bool:
            """
            Z_a Z_b is known.
            """
    @staticmethod
    def shot_seed(seed: typing.SupportsInt | typing.SupportsIndex, shot: typing.SupportsInt | typing.SupportsIndex) -> int:
        ...
    def __init__(self, code_a: GraphCode, code_b: GraphCode | None = None, *, p_fail: typing.SupportsFloat | typing.SupportsIndex | collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None = None, p_erase: typing.SupportsFloat | typing.SupportsIndex = 0.0, p_flip: typing.SupportsFloat | typing.SupportsIndex | collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = 0.0, transmission: typing.Any = None, method: str = 'greedy', bases: collections.abc.Sequence[str] | None = None, pairs: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex]] | None = None, flip_weight: typing.SupportsFloat | typing.SupportsIndex = 0.0, boost: typing.SupportsInt | typing.SupportsIndex | collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = 0, ancilla_transmission: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        """
                    A decoder for the logical fusion of code_a with code_b (default: a copy of code_a).
        
                    p_fail, p_erase and p_flip are the probabilities that an attempt whose photons
                    all arrive fails, is erased or flips. ``transmission`` is what the decoder plans
                    for (greedy ranks by it; transversal and optimal are optimized at it; default 1).
        
                    ``boost`` is the boost level k of every fusion, or a list of levels, such as [0, 1], from
                    which the policy chooses for each fusion. With a list, ``p_fail`` and ``p_flip`` can be
                    lists too, one per level. At k > 0 a fusion takes 2^(k+1) - 2 ancilla photons, and is
                    erased if any of them is lost. ``p_fail`` defaults to the ideal
                    2^-(k+1): 0.5 without boosting, 0.25 at level 1 (two ancillas), 0.125 at level 2 (six).
                    ``ancilla_transmission`` is the transmission of each ancilla photon. By default it
                    follows the two photons being fused (their geometric mean), at whatever transmission a
                    method is called with.
        
                    ``method``:
        
                    - 'greedy' (default): look for the most likely way to finish, one more fusion
                      of any pair in any allowed basis plus single-qubit measurements; fuse first,
                      then measure, and plan again after every loss or failure. The failure basis
                      of each fusion is the one whose failure leaves the best plan.
                    - 'bell_fixed_pair': Bell et al.'s adaptive fusion. Only the pairs in ``pairs``
                      (default: the i-th code qubit of A with the i-th of B) are fused, in XX/ZZ,
                      and a failure leaves X, Y or Z on both; a plan's cost is the number of qubits
                      left to measure, a new fusion counting one.
                    - 'transversal': Bell et al.'s non-adaptive fusion: fuse every pair, with the
                      failure basis of each chosen in advance (exhaustive search) to maximize the
                      success probability at ``transmission``.
                    - 'optimal': the best adaptive policy at ``transmission``, by dynamic
                      programming. Exponential: at most 8 code qubits in the two codes together.
        
                    ``bases`` restricts the fusion bases, by name (default: all 36 for greedy and
                    optimal, ['XX/ZZ', 'YY/XX'] for bell_fixed_pair and transversal, which lets a
                    failure read X, Y or Z on both qubits).
        
                    ``flip_weight`` is how many correct logical fusions one wrong one costs. At 0
                    (default) the policy plans for losses alone. At w > 0 it plans for
                    P(correct) - w P(wrong): it spends spare qubits on checks and rejects a result whose
                    confidence is below w / (1 + w). 'transversal' and 'optimal' maximize that exactly;
                    'greedy' and 'bell_fixed_pair' look one step ahead.
        """
    def __repr__(self) -> str:
        ...
    def branches(self, state: FusionDecoder.State, action: FusionDecoder.Action, transmission: typing.Any = None) -> list[tuple[float, FusionDecoder.State]]:
        """
                    What can come of ``action`` from ``state``: a list of (probability, State).
        
                    The probabilities sum to 1; an outcome of probability 0 is left out. A fusion
                    succeeds, flips, fails, is erased (also by a lost ancilla) or loses a photon, at the
                    decoder's p_fail, p_erase and p_flip; a measurement finds its qubit or not. ``transmission`` is a float or one
                    per code qubit, A's then B's (default: the decoder's own, or 1).
        """
    def initial_state(self) -> FusionDecoder.State:
        """
        The state before any attempt.
        """
    def next_action(self, state: FusionDecoder.State) -> FusionDecoder.Action | None:
        """
        What the policy does next from `state`, or None when the decoding has ended.
        """
    def probabilities(self, transmission: typing.Any = None) -> dict:
        """
                    Exact probabilities, by walking the policy's decision tree.
        
                    Returns {'success': both parities known, 'correct': accepted with the right parities,
                    'wrong': accepted with a wrong one, 'xx': X_a X_b known at the end, 'zz': Z_a Z_b
                    known at the end}; success - correct - wrong is rejected. The cost grows
                    exponentially with the number of qubits; use sample_shots for large codes.
        """
    def sample(self, transmission: typing.Any = None, *, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> FusionDecoder.State:
        """
        Decode once with random outcomes, and return the final State. Reproducible from the seed.
        """
    def sample_shots(self, transmission: typing.Any, shots: typing.SupportsInt | typing.SupportsIndex, *, seed: typing.SupportsInt | typing.SupportsIndex = 0, first_shot: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.uint8]:
        """
                    Monte Carlo: per shot 0 (failed), 1 (succeeded), 2 (succeeded, but a parity is
                    wrong even after correction) or 3 (rejected: see State.accepted), as a uint8 array.
        
                    Shot i is ``sample(transmission, seed=FusionDecoder.shot_seed(seed, first_shot + i))``,
                    so batches split with ``first_shot`` give the same shots, on every machine.
        """
    def success_probability(self, transmission: typing.Any = None) -> float:
        """
        probabilities(transmission)['success'].
        """
    def transversal_fusions(self) -> list[FusionDecoder.Action]:
        """
        Transversal: the fusion of each pair, with the failure basis the search chose.
        """
    @property
    def ancilla_transmission(self) -> float | None:
        """
        The transmission of each ancilla photon, or None if it follows the fused photons.
        """
    @property
    def bases(self) -> list[str]:
        """
        The allowed fusion bases, by name.
        """
    @property
    def boost(self) -> typing.Any:
        """
        The boost level of every fusion, or a tuple of the levels the policy chooses from.
        """
    @property
    def code_a(self) -> GraphCode:
        ...
    @property
    def code_b(self) -> GraphCode:
        ...
    @property
    def flip_weight(self) -> float:
        ...
    @property
    def method(self) -> str:
        ...
    @property
    def p_erase(self) -> float:
        ...
    @property
    def p_fail(self) -> typing.Any:
        """
        A float, or with several boost levels a tuple with one per level.
        """
    @property
    def p_flip(self) -> typing.Any:
        """
        A float, or with several boost levels a tuple with one per level.
        """
    @property
    def pairs(self) -> list[tuple[int, int]]:
        """
        The pairs bell_fixed_pair and transversal fuse, as (vertex of A, vertex of B).
        """
    @property
    def transmission(self) -> typing.Any:
        """
        The transmission the decoder was built for, or None.
        """
def default_fast_cphase() -> bool:
    """
    Whether new registers use the :math:`O(d)` CZ rules. See set_default_fast_cphase.
    """
def repr_mode() -> str:
    """
    What ``repr`` shows for a GraphRegister: ``"vop"``, ``"stabilizer"`` or ``"zx"``. See set_repr_mode.
    """
def set_default_fast_cphase(on: bool) -> None:
    """
              Set whether new registers use the :math:`O(d)` CZ rules (GraphRegister.fast_cphase).
    
              Applies to every GraphRegister created afterwards, including the ones
              Circuit simulates on. Existing registers and copies keep their own
              setting. Default False.
    """
def set_repr_mode(mode: str) -> None:
    """
              Set what ``repr`` shows for every GraphRegister, existing ones included.
    
              ``"vop"`` (the default) shows the stored graph and vertex operators, as
              GraphRegister.vop_graph() does. ``"stabilizer"`` shows the stabilizer
              graph, as GraphRegister.stabilizer_graph() does. ``"zx"`` shows that
              graph as a ZX diagram, as GraphRegister.zx_graph() does. Only the text
              changes, not the registers.
    """
def supported_gates() -> list[str]:
    """
    Canonical names of every instruction graphsim.Circuit accepts.
    """
def target_combiner() -> GateTarget:
    """
    The '*' that joins Paulis into a product in MPP.
    """
def target_inv(qubit: typing.Any) -> GateTarget:
    """
    An inverted-result target, e.g. target_inv(3) for !3.
    """
def target_pauli(qubit_index: typing.SupportsInt | typing.SupportsIndex, pauli: str, invert: bool = False) -> GateTarget:
    """
    A Pauli target.
    """
def target_rec(lookback_index: typing.SupportsInt | typing.SupportsIndex) -> GateTarget:
    """
    A measurement record target, e.g. target_rec(-1) for rec[-1].
    """
def target_x(qubit: typing.SupportsInt | typing.SupportsIndex, invert: bool = False) -> GateTarget:
    """
    An X Pauli target, e.g. for MPP or E.
    """
def target_y(qubit: typing.SupportsInt | typing.SupportsIndex, invert: bool = False) -> GateTarget:
    """
    A Y Pauli target, e.g. for MPP or E.
    """
def target_z(qubit: typing.SupportsInt | typing.SupportsIndex, invert: bool = False) -> GateTarget:
    """
    A Z Pauli target, e.g. for MPP or E.
    """
lco_H: LocCliffOp
lco_S: LocCliffOp
lco_X: LocCliffOp
lco_Y: LocCliffOp
lco_Z: LocCliffOp
