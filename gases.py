"""
gases.py  -  ideal-gas heat capacity data and the exact (analytical) integral.

Heat capacity form (Smith, Van Ness & Abbott, "Introduction to Chemical
Engineering Thermodynamics", Appendix C):

    Cp / R = A + B*T + C*T^2 + D*T^-2          T in kelvin

Each entry: (A, B, C, D, T_max) with the correlation valid from 298 K to T_max.
"""
R = 8.314  # J/(mol K)

GASES = {
    "Methane (CH4)":         (1.702,  9.081e-3, -2.164e-6,  0.0,      1500),
    "Ethane (C2H6)":         (1.131, 19.225e-3, -5.561e-6,  0.0,      1500),
    "Propane (C3H8)":        (1.213, 28.785e-3, -8.824e-6,  0.0,      1500),
    "Ethylene (C2H4)":       (1.424, 14.394e-3, -4.392e-6,  0.0,      1500),
    "Air":                   (3.355,  0.575e-3,  0.0,      -0.016e5,  2000),
    "Nitrogen (N2)":         (3.280,  0.593e-3,  0.0,       0.040e5,  2000),
    "Oxygen (O2)":           (3.639,  0.506e-3,  0.0,      -0.227e5,  2000),
    "Carbon dioxide (CO2)":  (5.457,  1.045e-3,  0.0,      -1.157e5,  2000),
    "Carbon monoxide (CO)":  (3.376,  0.557e-3,  0.0,      -0.031e5,  2500),
    "Hydrogen (H2)":         (3.249,  0.422e-3,  0.0,       0.083e5,  3000),
    "Water vapour (H2O)":    (3.470,  1.450e-3,  0.0,       0.121e5,  2000),
    "Ammonia (NH3)":         (3.578,  3.020e-3,  0.0,      -0.186e5,  1800),
    "Sulfur dioxide (SO2)":  (5.699,  0.801e-3,  0.0,      -1.015e5,  2000),
}
T_MIN = 298.0


def mixture_coefficients(names, fractions):
    """Mole-fraction-weighted coefficients. For an ideal-gas mixture
    Cp_mix = sum(y_i * Cp_i), so the mixture has the same polynomial form."""
    total = sum(fractions)
    A = B = C = D = 0.0
    for name, y in zip(names, fractions):
        a, b, c, d, _ = GASES[name]
        w = y / total
        A += w * a; B += w * b; C += w * c; D += w * d
    return A, B, C, D


def valid_range(names):
    """Temperature range over which every selected correlation is valid."""
    return T_MIN, min(GASES[n][4] for n in names)


def cp(T, coef):
    """Heat capacity in J/(mol K) at temperature T (K)."""
    A, B, C, D = coef
    return R * (A + B * T + C * T * T + D / (T * T))


def exact_enthalpy(T1, T2, coef):
    """Exact integral of Cp dT from T1 to T2, in J/mol (integrated by hand):

        R * [ A(T2-T1) + B/2 (T2^2-T1^2) + C/3 (T2^3-T1^3) - D (1/T2 - 1/T1) ]
    """
    A, B, C, D = coef
    return R * (A * (T2 - T1) + B / 2.0 * (T2**2 - T1**2)
                + C / 3.0 * (T2**3 - T1**3) - D * (1.0 / T2 - 1.0 / T1))
