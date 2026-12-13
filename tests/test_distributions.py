# Pytest
import pytest

# NumPy
import numpy as np

# DR-LQG
from drlqg.distributions import Normal, Dirac, Uniform

def test_dirac():
    d_1 = Dirac(7)
    assert d_1.sample() == 7
    np.testing.assert_array_equal(d_1.sample(3), np.array([7, 7, 7]))
    np.testing.assert_array_equal(d_1.sample((3, 5)), np.full((3, 5), 7))

    d_2 = Dirac(np.array([7]))
    np.testing.assert_array_equal(d_2.sample(), np.array([7]))
    np.testing.assert_array_equal(d_2.sample(1), np.array([[7]]))
    np.testing.assert_array_equal(d_2.sample(3), np.array([[7], [7], [7]]))
    np.testing.assert_array_equal(d_2.sample((3, 5)), np.full((3, 5, 1), 7))

    d_3 = Dirac(np.array([1, 2, 3, 4]))
    np.testing.assert_array_equal(d_3.sample(), np.array([1, 2, 3, 4]))
    np.testing.assert_array_equal(d_3.sample(1), np.array([[1, 2, 3, 4]]))
    np.testing.assert_array_equal(d_3.sample(3), np.array([[1, 2, 3, 4],
                                                           [1, 2, 3, 4],
                                                           [1, 2, 3, 4]]))
    np.testing.assert_array_equal(d_3.sample((3, 5)),
                                  np.full((3, 5, 4), [1, 2, 3, 4]))

    with pytest.raises(Exception): Dirac(np.array([[1, 2], [3, 4]]))
    with pytest.raises(Exception): Dirac("cat") # type: ignore

def test_normal():

    with pytest.raises(Exception): Normal(5, np.array([[1, 2], [3, 4]]))
    with pytest.raises(Exception): Normal(np.array([[1, 1]]), 3)
    with pytest.raises(Exception): Normal("cat", 3)
    with pytest.raises(Exception): Normal(7, -2)
    with pytest.raises(Exception): Normal(np.zeros(8), -np.eye(8))
    with pytest.raises(Exception): Normal(np.zeros(8),
                                          np.arange(8**2).reshape(8, 8))
    with pytest.raises(Exception): Normal(np.zeros(8), np.zeros((4, 8)))
    with pytest.raises(Exception): Normal(np.zeros(2), np.zeros((4, 8, 3)))
    with pytest.raises(Exception): Normal(np.zeros((2, 2)), np.zeros((2, 2)))

    n_1 = Normal(0, 3)
    n_2 = Normal(np.array([0, 0]), np.eye(2))

    assert n_1.loc == 0
    assert n_1.cov == 3
    np.testing.assert_array_almost_equal(n_2.loc, np.array([0, 0]))
    np.testing.assert_array_almost_equal(n_2.cov, np.eye(2))

    assert n_1.dim == 0
    assert n_1.scalar == True
    assert n_2.dim == 2
    assert n_2.scalar == False

    assert isinstance(n_1.sample(), float)
    assert isinstance(n_2.sample(), np.ndarray)

    assert isinstance(n_1.sample(3), np.ndarray)
    assert n_1.sample(3).shape == (3,)
    assert isinstance(n_2.sample(3), np.ndarray)
    assert n_2.sample(3).shape == (3, 2)

    assert isinstance(n_1.sample((7, 3)), np.ndarray)
    assert n_1.sample((7, 3)).shape == (7, 3)
    assert isinstance(n_2.sample((7, 3)), np.ndarray)
    assert n_2.sample((7, 3)).shape == (7, 3, 2)

def test_uniform():
    u = Uniform()
    assert u.a == 0
    assert u.b == 1

    u = Uniform(3, 9)
    assert u.loc == 6
    assert u.mean == 6
    assert u.mode == 6
    assert u.width == 6

    s = u.sample()
    assert isinstance(s, float)
    assert 3 <= s <= 9

    s = u.sample((43, 53, 23))
    assert np.all(s >= 3) and np.all(s <= 9)

    with pytest.raises(Exception): Uniform(-7, -8)
    with pytest.raises(Exception): Uniform(1, -1)
    with pytest.raises(Exception): Uniform(0, 1, loc=3)
    with pytest.raises(Exception): Uniform(0, 1, width=3)
    with pytest.raises(Exception): Uniform(width=3, loc=3, a=3)
    with pytest.raises(Exception): Uniform(loc=3, a=3)
    with pytest.raises(Exception): Uniform(loc=3, b=3)

    u = Uniform(loc=3, width=4)
    assert u.a == 1
    assert u.b == 5
    assert u.loc == 3
    assert u.width == 4

    s = u.sample(99)
    assert np.all(s >= 1) and np.all(s <= 5)

    with pytest.raises(Exception): u = Uniform(loc=3, width=-3)
