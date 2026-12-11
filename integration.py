"""
integration.py  -  hand-written numerical methods for the heat duty calculator.

No library integrator or root finder is used.

Integration : trapezoid(), simpson13(), simpson38(), gauss_legendre() (any number of points)
Error       : richardson_error()  (error estimate that needs no exact answer)
Root finding: bisection()   (used to find an outlet temperature from a heat duty)
"""


def trapezoid(f, a, b, n):
    """Composite trapezoidal rule with n equal intervals.

    Each interval is replaced by a straight line between its two end points.
    Error is proportional to h^2  (h = interval width).
    """
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += 2.0 * f(a + i * h)
    return total * h / 2.0


def simpson13(f, a, b, n):
    """Composite Simpson's 1/3 rule. n must be even.

    Each PAIR of intervals is replaced by a parabola through three points.
    Weights: 1, 4, 2, 4, 2, ..., 4, 1.   Error is proportional to h^4.
    """
    if n % 2 != 0:
        raise ValueError("Simpson's 1/3 rule needs an even number of intervals")
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += (4.0 if i % 2 == 1 else 2.0) * f(a + i * h)
    return total * h / 3.0


def simpson38(f, a, b, n):
    """Composite Simpson's 3/8 rule. n must be a multiple of 3.

    Each group of THREE intervals is replaced by a cubic through four points.
    Weights: 1, 3, 3, 2, 3, 3, 2, ..., 3, 3, 1.   Error is proportional to h^4.
    """
    if n % 3 != 0:
        raise ValueError("Simpson's 3/8 rule needs a multiple of 3 intervals")
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += (2.0 if i % 3 == 0 else 3.0) * f(a + i * h)
    return total * 3.0 * h / 8.0


# Gauss-Legendre points and weights on the standard interval [-1, 1]
# 2- and 3-point rules are written out in closed form; any other number of
# points is computed by legendre_nodes() below.
_GL = {
    2: ((-1.0 / 3.0 ** 0.5, 1.0 / 3.0 ** 0.5), (1.0, 1.0)),
    3: ((-(0.6 ** 0.5), 0.0, 0.6 ** 0.5), (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)),
}


def legendre_nodes(m, tol=1e-15, maxit=100):
    """Nodes and weights of the m-point Gauss-Legendre rule on [-1, 1].

    The nodes are the roots of the Legendre polynomial P_m(t). Each root is
    found by Newton's method, with P_m evaluated by the recurrence
        (k+1) P_{k+1} = (2k+1) t P_k - k P_{k-1}
    and its derivative from
        P_m'(t) = m (t P_m - P_{m-1}) / (t^2 - 1).
    The weight belonging to a root t is  w = 2 / [(1 - t^2) P_m'(t)^2].
    The roots are symmetric about 0, so only half are computed.
    """
    import math
    nodes = [0.0] * m
    weights = [0.0] * m
    for i in range((m + 1) // 2):
        t = math.cos(math.pi * (i + 0.75) / (m + 0.5))      # good starting guess
        for _ in range(maxit):
            p0, p1 = 1.0, t                                  # P_0, P_1
            for k in range(1, m):
                p0, p1 = p1, ((2 * k + 1) * t * p1 - k * p0) / (k + 1)
            dp = m * (t * p1 - p0) / (t * t - 1.0)           # P_m'(t)
            dt = p1 / dp
            t -= dt
            if abs(dt) < tol:
                break
        p0, p1 = 1.0, t
        for k in range(1, m):
            p0, p1 = p1, ((2 * k + 1) * t * p1 - k * p0) / (k + 1)
        dp = m * (t * p1 - p0) / (t * t - 1.0)
        w = 2.0 / ((1.0 - t * t) * dp * dp)
        nodes[i], nodes[m - 1 - i] = -t, t
        weights[i] = weights[m - 1 - i] = w
    return tuple(nodes), tuple(weights)


def gauss_legendre(f, a, b, n, points=2):
    """Composite Gauss-Legendre quadrature with n equal intervals.

    Instead of sampling at the ends of each interval, the function is sampled
    at specially chosen interior points. With m points per interval the rule is
    exact for polynomials up to degree 2m - 1 and its error is proportional
    to h^(2m):
        2 points: exact to degree 3,  error ~ h^4
        3 points: exact to degree 5,  error ~ h^6
        4 points: exact to degree 7,  error ~ h^8
        5 points: exact to degree 9,  error ~ h^10
    Each interval [x0, x1] is mapped to [-1, 1] by  x = mid + half * t.
    """
    if points not in _GL:
        _GL[points] = legendre_nodes(points)
    nodes, weights = _GL[points]
    h = (b - a) / n
    half = h / 2.0
    total = 0.0
    for i in range(n):
        mid = a + (i + 0.5) * h
        for t, w in zip(nodes, weights):
            total += w * f(mid + half * t)
    return total * half


def gauss2(f, a, b, n):
    return gauss_legendre(f, a, b, n, points=2)


def gauss3(f, a, b, n):
    return gauss_legendre(f, a, b, n, points=3)


def gauss4(f, a, b, n):
    return gauss_legendre(f, a, b, n, points=4)


def gauss5(f, a, b, n):
    return gauss_legendre(f, a, b, n, points=5)


METHODS = {
    "Trapezoidal": trapezoid,
    "Simpson's 1/3": simpson13,
    "Simpson's 3/8": simpson38,
    "Gauss-Legendre 2-point": gauss2,
    "Gauss-Legendre 3-point": gauss3,
    "Gauss-Legendre 4-point": gauss4,
    "Gauss-Legendre 5-point": gauss5,
}

# theoretical order of accuracy p (error proportional to h^p)
ORDER = {
    "Trapezoidal": 2,
    "Simpson's 1/3": 4,
    "Simpson's 3/8": 4,
    "Gauss-Legendre 2-point": 4,
    "Gauss-Legendre 3-point": 6,
    "Gauss-Legendre 4-point": 8,
    "Gauss-Legendre 5-point": 10,
}


def evaluations(name, n):
    """Number of times the function is evaluated for n intervals."""
    if name.startswith("Gauss-Legendre"):
        return int(name.split("-point")[0][-1]) * n
    return n + 1


def richardson_error(I_n, I_2n, p):
    """Estimate of the error in I_2n, using only two numerical results.

    If the error is C*h^p, then  I_n = I + C h^p  and  I_2n = I + C (h/2)^p.
    Subtracting gives the error still left in I_2n:
        error(I_2n) = I_2n - I  ~  (I_n - I_2n) / (2^p - 1)
    Subtracting that estimate from I_2n gives an improved value
    (Richardson extrapolation).
    """
    return (I_n - I_2n) / (2 ** p - 1)


def bisection(f, lo, hi, tol=1e-8, maxit=200):
    """Root of f on [lo, hi] by interval halving.

    f(lo) and f(hi) must have opposite signs. Returns (root, history) where
    history is a list of (iteration, lo, hi, mid, f(mid)).
    """
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("Root is not bracketed")
    history = []
    mid = 0.5 * (lo + hi)
    for k in range(1, maxit + 1):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        history.append((k, lo, hi, mid, fm))
        if fm == 0.0 or (hi - lo) / 2.0 < tol:
            break
        if flo * fm < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return mid, history
