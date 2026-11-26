import pytest
import numpy as np 
from src.cholesky_decomposition import cholesky_solve
from scipy.linalg import cholesky, cho_factor, cho_solve
from src.linear_system_solver import forward_substitution
from src.linear_system_solver import backwards_substitution
from src.cholesky_decomposition import cholesky_decomposition


def test_cholesky_decomposition_basic(): 
    L, L_T = cholesky_decomposition([[4, 2, 2], [2, 5, 3], [2, 3, 6]])
    np.testing.assert_allclose(L, np.array([[2, 0, 0], [1, 2, 0], [1, 1, 2]]))
    np.testing.assert_allclose(L_T, np.array([[2, 1, 1], [0, 2, 1], [0, 0, 2]]))

def test_cholesky_decomposition_negatives():
    with pytest.raises(ValueError):
        cholesky_decomposition([[-1, 0, 0], [0, -4, 0], [0, 0, -9]])

def test_cholesky_decomposition_decimals():
    L, L_T = cholesky_decomposition([[2.25, 1.5], [1.5, 2]])
    np.testing.assert_allclose(L, np.array([[1.5, 0], [1, 1]]))
    np.testing.assert_allclose(L_T, np.array([[1.5, 1], [0, 1]]))

def test_cholesky_decomposition_identity():
    L, L_T = cholesky_decomposition([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_allclose(L, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    np.testing.assert_allclose(L_T, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

def test_cholesky_decomposition_4x4():
    A = [[9, 3, -6, 3], [3, 5, 0, 1], [-6, 0, 14, -2], [3, 1, -2, 5]]
    L, L_T = cholesky_decomposition(A)
    np.testing.assert_allclose(L @ L_T, A)

def test_cholesky_decomposition_A_equals_LL_transpose():
    L, L_T = cholesky_decomposition([[9, 3, -6], [3, 5, 0], [-6, 0, 14]])
    np.testing.assert_allclose(L @ L_T, np.array([[9, 3, -6], [3, 5, 0], [-6, 0, 14]]))

def test_cholesky_decomposition_pivoting_required():
    with pytest.raises(ValueError):
        cholesky_decomposition([[0, 2], [2, 3]])

def test_cholesky_decomposition_zeros():
    with pytest.raises(ValueError):
        cholesky_decomposition([[0, 0, 0], [0, 0, 0], [0, 0, 0]])

def test_cholesky_decomposition_asymmetric_matrix(): 
    with pytest.raises(ValueError):
        cholesky_decomposition([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

def test_cholesky_decomposition_non_square():
    with pytest.raises(ValueError):
        cholesky_decomposition([[1, 2, 3], [4, 5, 6]])

def test_cholesky_decomposition_heterogenous(): 
    with pytest.raises(ValueError):
        cholesky_decomposition([[1, 2, 3], [4, 5], [6, 7, 8, 9]])

def test_cholesky_decomposition_single_element():
    L, L_T = cholesky_decomposition([[4]])
    np.testing.assert_allclose(L, np.array([[2]]))
    np.testing.assert_allclose(L_T, np.array([[2]]))

def test_cholesky_decomposition_empty_matrix(): 
    with pytest.raises(ValueError): 
        cholesky_decomposition([[], [], []])

def test_cholesky_decomposition_empty_matrix_single(): 
    with pytest.raises(ValueError): 
        cholesky_decomposition([[]])

def test_cholesky_decomposition_single_element_zero():
    with pytest.raises(ValueError):
        cholesky_decomposition([[0]])

def test_cholesky_decomposition_1d():
    with pytest.raises(ValueError):
        cholesky_decomposition([4])

def test_cholesky_decomposition_non_numeric():
    with pytest.raises(ValueError):
        cholesky_decomposition([[1, 2], ["a", "b"]])

def test_cholesky_solve_Ax_equals_b():
    x = cholesky_solve([[4, 2, 2], [2, 5, 3], [2, 3, 6]], [14, 21, 26])
    np.testing.assert_allclose(x, np.array([1, 2, 3]))

def test_cholesky_solve_incompatible_A_and_b():
    with pytest.raises(ValueError):
        cholesky_solve([[4, 2, 2], [2, 5, 3], [2, 3, 6]], [1, 2])

def test_cholesky_decomposition_matches_scipy():
    result = cholesky_decomposition([[25, 15, -5], [15, 18, 0], [-5, 0, 11]])
    L = cholesky([[25, 15, -5], [15, 18, 0], [-5, 0, 11]], lower=True)
    np.testing.assert_allclose(result[0] - L, np.zeros((3, 3)))
    np.testing.assert_allclose(result[1] - L.T , np.zeros((3, 3)))

def test_cholesky_solve_matches_scipy():
    A = np.array([[4, 2, 2], [2, 5, 3], [2, 3, 6]])
    c, low = cho_factor(A)
    x = cho_solve((c, low), [14, 21, 26])
    np.testing.assert_allclose(cholesky_solve(A, [14, 21, 26]) - x, np.zeros((3)))
