"""Check the names of the 24 local Clifford operators against H/S gate strings.

Each gate string is read as a matrix product from left to right, so
``"HS"`` means the matrix ``H @ S``. In a circuit that is "apply S, then H":
the rightmost letter acts first. Equality is up to a global phase.

Here ``S = diag(1, i)`` and ``H`` is the usual Hadamard, matching
GraphSim's ``lco_S`` (``YB``) and ``lco_H`` (``YC``).
"""

import numpy as np
import pytest

import graphsim
from graphsim._core import lco_H, lco_S

LOCAL_CLIFFORD = {
    "IA": "I",
    "XA": "X",  # HSSH
    "YA": "Y",  # SSHSSH
    "ZA": "Z",  # SS
    "IB": "HSSHS",
    "XB": "SSS",
    "YB": "S",
    # The original table had "HSSHSS" here, which is X*Z ~ Y, i.e. YA.
    # "HSSHSSS" (= X*S^3) is ZB; the shortest H/S word for ZB is "SHSSH".
    "ZB": "HSSHSSS",
    "IC": "HSSHSSH",
    "XC": "HSS",
    "YC": "H",
    "ZC": "SSH",
    "ID": "SSSHS",
    "XD": "SSHSH",
    "YD": "SHS",
    "ZD": "HSH",
    "IE": "SHSH",
    "XE": "SSHS",
    "YE": "SSSHSH",
    "ZE": "HS",
    "IF": "SH",
    "YF": "SHSSHSSH",
    "XF": "SSSH",
    "ZF": "SHSS",
}

# The commented-out alternatives for the Paulis.
PAULI_AS_HS = {"XA": "HSSH", "YA": "SSHSSH", "ZA": "SS"}

GATES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
    "H": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "S": np.diag([1, 1j]),
}


def word_matrix(word: str) -> np.ndarray:
    m = np.eye(2, dtype=complex)
    for c in word:
        m = m @ GATES[c]
    return m


def equal_up_to_phase(a: np.ndarray, b: np.ndarray) -> bool:
    k = np.argmax(np.abs(b))
    phase = a.flat[k] / b.flat[k]
    return np.isclose(abs(phase), 1, atol=1e-5) and np.allclose(a, phase * b, atol=1e-5)


def name_of(word: str) -> list[str]:
    m = word_matrix(word)
    return [
        graphsim.LocCliffOp(i).get_name()
        for i in range(24)
        if equal_up_to_phase(m, graphsim.LocCliffOp(i).get_matrix())
    ]


def test_table_covers_all_24_operators():
    assert len(LOCAL_CLIFFORD) == 24
    assert set(LOCAL_CLIFFORD) == {graphsim.LocCliffOp(i).get_name() for i in range(24)}


def test_h_and_s_match_graphsim():
    assert lco_H.get_name() == "YC"
    assert lco_S.get_name() == "YB"
    assert equal_up_to_phase(GATES["H"], lco_H.get_matrix())
    assert equal_up_to_phase(GATES["S"], lco_S.get_matrix())


@pytest.mark.parametrize("name,word", LOCAL_CLIFFORD.items())
def test_word_matrix_matches_operator(name, word):
    """The H/S word equals the operator's matrix, and no other operator's."""
    assert name_of(word) == [name]


@pytest.mark.parametrize("name,word", PAULI_AS_HS.items())
def test_pauli_hs_words(name, word):
    assert name_of(word) == [name]


@pytest.mark.parametrize("name,word", LOCAL_CLIFFORD.items())
def test_word_in_simulator_gives_vop(name, word):
    """Apply the word to a qubit in the simulator and read back its VOP.

    This goes through GraphSim's own multiplication table, not the matrices.
    """
    gr = graphsim.GraphRegister(1)
    gr.H(0)  # a fresh qubit has VOP = H; H*H = I resets it to IA
    assert gr.vop_list()[0] == "IA"

    for c in reversed(word):  # rightmost factor acts first
        if c == "I":
            continue
        if c == "Y":
            gr.Z(0)
            gr.X(0)  # X*Z ~ Y
        else:
            getattr(gr, c)(0)

    assert gr.vop_list()[0] == name


def test_original_zb_entry_was_wrong():
    assert name_of("HSSHSS") == ["YA"]
    assert name_of("SHSSH") == ["ZB"]
