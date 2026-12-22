import os, sys
import numpy as np
import pytest
import scipy.special

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

from analyzing_the_model import benchmark_witnesses_over_seeds as bw

SHOTS = 20000
rng = np.random.default_rng(0)

@pytest.fixture(autouse=True)
def _reset_rng():
    """ every test sees the same random numbers, independent of which tests are run """
    global rng
    rng = np.random.default_rng(0)

# --------------------------------------------------------------------------
# states, shape (1, modes, shots)  (first axis = number of states)
# --------------------------------------------------------------------------
def poisson(mean=1.0, modes=1, shots=SHOTS):          # coherent state: classical
    return rng.poisson(mean, size=(1, modes, shots))

def thermal(mean=1.0, modes=1, shots=SHOTS):          # thermal state: classical, geometric distribution
    return rng.geometric(1/(1 + mean), size=(1, modes, shots)) - 1

def fock(n, modes=1, shots=SHOTS):                    # Fock state: nonclassical
    return np.full((1, modes, shots), n)

def binomial(N=8, q=0.3, shots=SHOTS):                # click statistics of a coherent state: classical boundary
    return rng.binomial(N, q, size=(1, 1, shots))

# --------------------------------------------------------------------------
# reference implementations: literal loops following the formulas in the notebook
# --------------------------------------------------------------------------
def ref_mandel(x):
    return min((np.mean(n**2) - np.mean(n)**2)/np.mean(n) - 1 for n in x)

def ref_order3(x):
    return min(np.mean(n)*np.mean(n**3) - np.mean(n)*np.mean(n**2) + np.mean(n)**2 - np.mean(n**2)**2 for n in x)

def ref_klyshko(x):
    D = []
    for n in x:
        p = np.histogram(n, bins=np.arange(int(np.max(n) + 2)), density=True)[0]
        if np.max(n) == 0:   D.append(1.0)
        elif np.max(n) == 1: D.append(np.sqrt(p[0]*(2 - p[0])) - p[0] - p[1])
        elif np.max(n) == 2: D.append(2*p[0]*p[2] - p[1]**2)
        else:                D.append(min((k + 2)*p[k]*p[k + 2] - (k + 1)*p[k + 1]**2 for k in range(int(np.max(n)) - 2)))
    return min(D)

def ref_binomial(x, N):
    return min(np.var(c) - np.mean(c) + np.mean(c)**2/N for c in x)

def ref_order3click(x, N):
    out = []
    for c in x:
        t1 = (np.mean(c**3) - 3*np.mean(c**2) + 2*np.mean(c))*np.mean(c)
        t2 = np.mean(c**2)**2 - 2*np.mean(c**2)*np.mean(c) + np.mean(c)**2
        out.append(t1 - (N - 2)/(N - 1)*t2)
    return min(out)

def ref_eig(rho, cutoff, N=None):
    """ notebook: MinEigenval_int / MinEigenval_half_int (and the click versions) with eigvals """
    vals = [1.0]
    b = (lambda j, k: scipy.special.binom(j + k, j)) if N is None else None
    def entry(j, k, r):
        return scipy.special.binom(j + k, j)*r if N is None else r/scipy.special.binom(N, j + k)
    if cutoff >= 3:
        d = int((cutoff + 1)/2)
        vals.append(np.min(np.linalg.eigvals(np.array([[entry(j, k, rho[j + k]) for k in range(d)] for j in range(d)])).real))
    if cutoff >= 4:
        d = int(cutoff/2)
        h = np.arange(0.5, d)
        vals.append(np.min(np.linalg.eigvals(np.array([[entry(j, k, rho[int(j + k)]) for k in h] for j in h])).real))
    return min(vals[1:]) if len(vals) > 1 else 1.0

def ref_gen_klyshko(x, N=None):
    out = []
    for c in x:
        nmax = int(np.max(c))
        p = np.histogram(c, bins=np.arange(nmax + 2), density=True)[0]
        out.append(ref_eig(p, nmax, N))
    return min(out)

# --------------------------------------------------------------------------
# Mandel Q:  Q = var/mean - 1
# --------------------------------------------------------------------------
def test_MandelQ_coherent_is_zero():
    assert abs(bw.MandelQ_scores(poisson(2.0))[0]) < 0.05

def test_MandelQ_thermal_is_mean():
    assert bw.MandelQ_scores(thermal(2.0))[0] == pytest.approx(2.0, abs=0.2)

def test_MandelQ_fock_is_minus_one():
    assert bw.MandelQ_scores(fock(3))[0] == pytest.approx(-1.0)

def test_MandelQ_vacuum_is_classical_not_nan():
    s = bw.MandelQ_scores(fock(0))
    assert np.isfinite(s[0]) and s[0] >= 0

def test_MandelQ_minimum_over_modes():
    x = np.concatenate([thermal(2.0), fock(3)], axis=1)          # one classical and one nonclassical mode
    assert bw.MandelQ_scores(x)[0] == pytest.approx(-1.0)

# --------------------------------------------------------------------------
# 3rd-order witness:  Q3 = <n><n^3> - <n><n^2> + <n>^2 - <n^2>^2
# --------------------------------------------------------------------------
def test_Order3_coherent_is_zero():
    assert abs(bw.Order3_scores(poisson(1.0))[0]) < 0.5

def test_Order3_fock2_value():
    assert bw.Order3_scores(fock(2))[0] == pytest.approx(-4.0)      # 2*8 - 2*4 + 4 - 16

def test_Order3_fock1_not_detected():
    assert bw.Order3_scores(fock(1))[0] == pytest.approx(0.0)       # normally ordered moments 2 and 3 vanish

def test_Order3_thermal_nonnegative():
    assert bw.Order3_scores(thermal(1.0))[0] > 0

# --------------------------------------------------------------------------
# Klyshko (photon numbers)
# --------------------------------------------------------------------------
def test_Klyshko_vacuum():
    assert bw.Klyshko_scores(fock(0))[0] == 1.0

def test_Klyshko_fock1_detected():
    assert bw.Klyshko_scores(fock(1))[0] == pytest.approx(-1.0)

def test_Klyshko_thermal_positive():
    assert bw.Klyshko_scores(thermal(1.0))[0] > -1e-3           # analytically > 0; rare tail bins add shot noise

def test_Klyshko_coherent_close_to_zero():
    assert bw.Klyshko_scores(poisson(1.0))[0] > -0.02             # classical boundary, only shot noise

# --------------------------------------------------------------------------
# agreement with the reference loops on random data (1 mode and 3 modes)
# --------------------------------------------------------------------------
@pytest.mark.parametrize('modes', [1, 3])
def test_photon_number_witnesses_match_reference(modes):
    states = np.concatenate([poisson(1.5, modes, 500), thermal(1.0, modes, 500), fock(2, modes, 500),
                             rng.binomial(6, 0.4, size=(1, modes, 500))])
    for fn, ref in [(bw.MandelQ_scores, ref_mandel), (bw.Order3_scores, ref_order3), (bw.Klyshko_scores, ref_klyshko)]:
        np.testing.assert_allclose(fn(states), [ref(s) for s in states], atol=1e-12, err_msg=fn.__name__)

# --------------------------------------------------------------------------
# click statistics, N detectors
# --------------------------------------------------------------------------
N = 8
def test_Binomial_boundary_and_nonclassical():
    assert abs(bw.Binomial_scores(binomial(N, 0.3), N)[0]) < 0.1     # binomial = classical boundary
    assert bw.Binomial_scores(fock(1), N)[0] == pytest.approx(-1 + 1/N)   # var 0, <c> = 1

def test_Order3Click_boundary_and_nonclassical():
    assert abs(bw.Order3Click_scores(binomial(N, 0.3), N)[0]) < 1.0
    assert bw.Order3Click_scores(fock(2), N)[0] == pytest.approx(-(N - 2)/(N - 1)*4)

def test_GeneralizedKlyshkoClick_detects_even_clicks_only():
    x = rng.choice([0, 2, 4], size=(1, 1, SHOTS))                    # p1 = p3 = 0 but p2 > 0 is impossible classically
    assert bw.GeneralizedKlyshkoClick_scores(x, N)[0] < -0.005
    assert bw.GeneralizedKlyshkoClick_scores(binomial(N, 0.3), N)[0] > -0.005

def test_click_witnesses_match_reference():
    states = np.concatenate([binomial(N, 0.3, 500), binomial(N, 0.7, 500), fock(2, shots=500),
                             rng.choice([0, 2, 4], size=(1, 1, 500))])
    np.testing.assert_allclose(bw.Binomial_scores(states, N), [ref_binomial(s, N) for s in states], atol=1e-12)
    np.testing.assert_allclose(bw.Order3Click_scores(states, N), [ref_order3click(s, N) for s in states], atol=1e-12)
    np.testing.assert_allclose(bw.GeneralizedKlyshkoClick_scores(states, N),
                               [ref_gen_klyshko(s, N) for s in states], atol=1e-12)

# --------------------------------------------------------------------------
# generalized Klyshko, single mode (matrices of probabilities)
# --------------------------------------------------------------------------
def test_GenKlyshko_single_mode_detects_even_photon_numbers():
    x = rng.choice([0, 2, 4], size=(1, 1, SHOTS))                    # p1 = p3 = 0 and p2 > 0
    assert bw.Gen_Klyshko_scores_1_mode(x)[0] < -0.05
    assert bw.Gen_Klyshko_scores_1_mode(poisson(1.0))[0] > -0.02

def test_GenKlyshko_single_mode_small_support_returns_one():
    assert bw.Gen_Klyshko_scores_1_mode(fock(1))[0] == 1.0      # no matrix exists for max photon number < 3

def test_GenKlyshko_single_mode_matches_reference():
    states = np.concatenate([poisson(2.0, 1, 500), thermal(1.5, 1, 500), rng.choice([0, 2, 4], size=(1, 1, 500))])
    np.testing.assert_allclose(bw.Gen_Klyshko_scores_1_mode(states), [ref_gen_klyshko(s) for s in states], atol=1e-12)

def test_GenKlyshko_single_mode_rejects_multimode():
    with pytest.raises(Exception):
        bw.Gen_Klyshko_scores_1_mode(poisson(1.0, modes=2))

# --------------------------------------------------------------------------
# generalized Klyshko, multi-index version
# --------------------------------------------------------------------------
def test_joint_probabilities_exclude_overflow_but_use_all_shots():
    x = np.array([[0, 1, 1, 5],                                       # modes x shots: (0,0) (1,2) (1,0) (5,7)
                  [0, 2, 0, 7]])
    p = bw._joint_probabilities(x, levels=4)
    assert p.shape == (4, 4)
    assert p[0, 0] == 0.25 and p[1, 2] == 0.25 and p[1, 0] == 0.25
    assert p.sum() == 0.75                                            # the (5,7) shot is the overflow bin

def test_GenKlyshko_multimode_one_mode_equals_single_mode_matrices_with_cutoff_4():
    states = np.concatenate([poisson(2.0, 1, 1000), rng.choice([0, 2, 4], size=(1, 1, 1000)), thermal(1.5, 1, 1000)])
    expected = []
    for s in states:
        p = np.histogram(s[0], bins=np.arange(int(s[0].max()) + 2), density=True)[0]
        expected.append(ref_eig(np.pad(p, (0, max(0, 4 - len(p))))[:4], 4))
    np.testing.assert_allclose(bw.Gen_Klyshko_scores_6_modes(states), expected, atol=1e-12)

def test_GenKlyshko_multimode_overflow_bin_is_ignored():
    x = rng.choice([0, 2, 4], size=(1, 1, SHOTS))
    y = x.copy(); y[y == 4] = 17                                      # move the 4+ shots to another overflow value
    np.testing.assert_allclose(bw.Gen_Klyshko_scores_6_modes(x), bw.Gen_Klyshko_scores_6_modes(y))

def test_GenKlyshko_6_modes_classical_vs_nonclassical():
    means = rng.uniform(0.2, 1.0, size=(6, 1))
    classical = rng.poisson(means, size=(6, SHOTS))
    nonclassical = classical.copy()
    nonclassical[2] = (rng.random(SHOTS) < 0.8).astype(int)           # sub-Poissonian mode
    s = bw.Gen_Klyshko_scores_6_modes(np.array([classical, nonclassical]))
    assert s[0] > -0.03                                               # only shot noise
    assert s[1] < -0.1

def test_GenKlyshko_6_modes_integer_block_is_never_smaller_than_full_score():
    x = np.array([rng.poisson(0.5, size=(6, 3000))])
    assert bw.Gen_Klyshko_scores_6_modes(x, include_half_int=True)[0] <= \
           bw.Gen_Klyshko_scores_6_modes(x, include_half_int=False)[0] + 1e-15

# --------------------------------------------------------------------------
# second-order witness, 6 modes: smallest eigenvalue of the matrix of moments
# --------------------------------------------------------------------------
def test_Second_order_6_mode_is_independent_of_other_states():
    """ the notebook version re-used the matrix between states, so the score of a state depended on the earlier ones """
    states = np.concatenate([rng.poisson(1.0, size=(1, 6, 300)) for _ in range(5)])
    alone = np.array([bw.Second_order_6_mode_scores(s[None])[0] for s in states])
    np.testing.assert_allclose(bw.Second_order_6_mode_scores(states), alone, atol=1e-12)
    np.testing.assert_allclose(bw.Second_order_6_mode_scores(states[::-1]), alone[::-1], atol=1e-12)


def test_Second_order_6_mode_classical_states():
    assert bw.Second_order_6_mode_scores(thermal(1.0, 6))[0] > 0.05      # strictly inside the classical set
    assert bw.Second_order_6_mode_scores(poisson(1.0, 6))[0] > -0.1       # classical boundary: only shot noise


def test_Second_order_6_mode_detects_fock_state():
    assert bw.Second_order_6_mode_scores(fock(1, modes=6))[0] < -0.1  # normally ordered: [[1,1],[1,0]] -> -0.618

# --------------------------------------------------------------------------
# threshold curves
# --------------------------------------------------------------------------
def test_accuracy_curve_runs_from_all_classical_to_all_nonclassical():
    scores = np.array([-1.0, -0.5, 0.2, 0.7])
    labels = np.array([1., 1., 0., 0.])
    thr = np.array([-2., 0., 2.])
    cl, ncl = bw.accuracy_curve(scores, labels, thr)
    np.testing.assert_allclose(cl,  [1., 1., 0.])
    np.testing.assert_allclose(ncl, [0., 1., 1.])
