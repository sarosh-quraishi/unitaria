"""
Checks the numerical claims of the tutorial
``unitaria-tutorials/tutorials/intro_qsvt/intro_qsvt.ipynb``.

Every result is compared with an independent NumPy reference, both through
Unitaria's matrix arithmetic (``toarray``) and through circuit simulation
(``simulate``).
"""

from collections import Counter

import numpy as np
from numpy.polynomial import Chebyshev, Legendre
import pytest

import unitaria as ut

P3 = Legendre.basis(3).convert(kind=Chebyshev)


def legendre(degree, x):
    return np.polynomial.legendre.legval(x, np.eye(degree + 1)[degree])


def scalar_block_encoding(a):
    s = np.sqrt(1 - a**2)
    return (
        ut.Projection(ut.Subspace("#"), ut.Subspace("0"))
        @ ut.ConstantUnitary(np.array([[a, s], [s, -a]]))
        @ ut.Projection(ut.Subspace("0"), ut.Subspace("#"))
    )


def qsp_numpy(angles, a):
    def phase(phi):
        return np.diag([np.exp(1j * phi), np.exp(-1j * phi)])

    s = np.sqrt(1 - a**2)
    product = phase(angles[0])
    for phi in angles[1:]:
        product = product @ np.array([[a, s], [s, -a]]) @ phase(phi)
    return product[0, 0]


def test_scalar_block_encoding():
    A = scalar_block_encoding(0.3)
    np.testing.assert_allclose(A.toarray(), [0.3])
    assert A.normalization == 1
    assert A.circuit().n_qubits == 1
    # ConstantMatrix normalizes by the largest singular value instead
    assert np.isclose(ut.ConstantMatrix(np.array([[0.3]])).normalization, 0.3)


@pytest.mark.parametrize("a", np.linspace(-1, 1, 7))
def test_qsp_fixed_angles_give_t2(a):
    angles = np.array([-np.pi / 2, np.pi / 2, 0.0])
    reference = qsp_numpy(angles, a)
    np.testing.assert_allclose(reference, 2 * a**2 - 1, atol=1e-12)

    node = ut.QSVT(scalar_block_encoding(a), angles)
    np.testing.assert_allclose(node.toarray(), [reference], atol=1e-12)
    np.testing.assert_allclose(node.simulate(), [reference], atol=1e-12)


def test_qsp_fixed_angles_polynomial():
    angles = np.array([-np.pi / 2, np.pi / 2, 0.0])
    np.testing.assert_allclose(ut.QSVTCoefficients(angles, "angles").polynomial.coef, [0, 0, 1], atol=1e-12)


def test_legendre_coefficients():
    np.testing.assert_allclose(P3.coef, [0, 0.375, 0, 0.625])
    coefficients = ut.QSVTCoefficients(P3.coef, "chebyshev")
    assert len(coefficients.angles) == 4
    np.testing.assert_allclose(coefficients.angles, coefficients.angles[::-1])
    np.testing.assert_allclose(coefficients.output_normalization, 1, atol=1e-8)


@pytest.mark.parametrize("a", np.linspace(-1, 1, 9))
def test_scalar_legendre(a):
    node = ut.QSVT(scalar_block_encoding(a), P3)
    np.testing.assert_allclose(node.toarray(), [legendre(3, a)], atol=1e-12)
    np.testing.assert_allclose(node.simulate(), [legendre(3, a)], atol=1e-12)


def test_diagonal_matrix():
    eigenvalues = np.linspace(-1, 1, 16)
    node = ut.QSVT(ut.ConstantMatrix(np.diag(eigenvalues)), P3)
    assert node.normalization == pytest.approx(1)
    assert node.circuit().n_qubits == 6
    np.testing.assert_allclose(node.toarray(), np.diag(legendre(3, eigenvalues)), atol=1e-12)

    # Simulating the 16x16 example takes about a minute, so the circuit is checked on a smaller one
    eigenvalues = np.linspace(-1, 1, 4)
    node = ut.QSVT(ut.ConstantMatrix(np.diag(eigenvalues)), P3)
    np.testing.assert_allclose(node.simulate(), np.diag(legendre(3, eigenvalues)), atol=1e-12)


def nonsymmetric_matrix():
    rng = np.random.default_rng(7)
    M = rng.normal(size=(4, 4))
    M *= 0.8 / np.linalg.norm(M, 2)
    return M, rng


def test_general_square_matrix():
    M, _ = nonsymmetric_matrix()
    A = ut.ConstantMatrix(M)
    gamma = A.normalization
    assert gamma == pytest.approx(0.8)
    node = ut.QSVT(A, Legendre.basis(3).convert(kind=Chebyshev, domain=[-gamma, gamma]))

    W, sigma, Vh = np.linalg.svd(M)
    expected = W @ np.diag(legendre(3, sigma)) @ Vh
    np.testing.assert_allclose(node.toarray(), expected, atol=1e-12)
    np.testing.assert_allclose(node.simulate(), expected, atol=1e-12)

    # The normalization is the sup norm of P3 on [-gamma, gamma], attained at 1/sqrt(5)
    assert node.normalization == pytest.approx(1 / np.sqrt(5), rel=1e-4)
    assert node.normalization >= 1 / np.sqrt(5) - 1e-12
    assert np.linalg.norm(node.toarray() / node.normalization, 2) <= 1 + 1e-12

    ut.verify(node, reference=expected)


def test_rectangular_matrix():
    _, rng = nonsymmetric_matrix()
    B = rng.normal(size=(2, 3))
    B *= 0.9 / np.linalg.norm(B, 2)
    B_node = ut.ConstantMatrix(B)
    gamma = B_node.normalization
    assert (B_node.dimension_in, B_node.dimension_out) == (3, 2)

    odd = ut.QSVT(B_node, Legendre.basis(3).convert(kind=Chebyshev, domain=[-gamma, gamma]))
    even = ut.QSVT(B_node, Legendre.basis(2).convert(kind=Chebyshev, domain=[-gamma, gamma]))
    assert (odd.subspace_in.dimension, odd.subspace_out.dimension) == (3, 2)
    assert (even.subspace_in.dimension, even.subspace_out.dimension) == (3, 3)

    W, sigma, Vh = np.linalg.svd(B)
    expected_odd = W @ np.diag(legendre(3, sigma)) @ Vh[:2]
    expected_even = Vh.conj().T @ np.diag(legendre(2, np.append(sigma, 0.0))) @ Vh
    np.testing.assert_allclose(odd.toarray(), expected_odd, atol=1e-12)
    np.testing.assert_allclose(odd.simulate(), expected_odd, atol=1e-12)
    np.testing.assert_allclose(even.toarray(), expected_even, atol=1e-12)
    np.testing.assert_allclose(even.simulate(), expected_even, atol=1e-12)

    ut.verify([odd, even])


def test_resources_grow_linearly_with_degree():
    M, _ = nonsymmetric_matrix()
    A = ut.ConstantMatrix(M)
    gamma = A.normalization
    qubits = set()
    gates = []
    for degree in [1, 3, 5]:
        circuit = ut.QSVT(A, Legendre.basis(degree).convert(kind=Chebyshev, domain=[-gamma, gamma])).circuit()
        qubits.add(circuit.n_qubits)
        gates.append(sum(Counter(g.name for g in circuit._tq_circuit.gates if g.name != "GlobalPhase").values()))
    assert len(qubits) == 1
    assert gates[2] - gates[1] == gates[1] - gates[0] > 0
