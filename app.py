"""
Heat Duty Calculator with Temperature-Dependent Heat Capacity
Numerical Analysis for Chemical Engineers

Start with:   python run_app.py
"""
import math
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from integration import (METHODS, ORDER, evaluations, richardson_error, trapezoid, simpson13, simpson38,
                         gauss2, gauss3, gauss4, gauss5, legendre_nodes, bisection)
from gases import GASES, R, cp, exact_enthalpy, mixture_coefficients, valid_range

st.set_page_config(page_title="Heat Duty Calculator", page_icon="🔥", layout="wide")

COL = {"Trapezoidal": "#ea580c", "Simpson's 1/3": "#2563eb", "Simpson's 3/8": "#0f766e",
       "Gauss-Legendre 2-point": "#9333ea", "Gauss-Legendre 3-point": "#be123c",
       "Gauss-Legendre 4-point": "#ca8a04", "Gauss-Legendre 5-point": "#475569"}
DASH = {"Trapezoidal": "solid", "Simpson's 1/3": "solid", "Simpson's 3/8": "dash",
        "Gauss-Legendre 2-point": "solid", "Gauss-Legendre 3-point": "dash",
        "Gauss-Legendre 4-point": "dot", "Gauss-Legendre 5-point": "dashdot"}
C_CURVE, C_REF = "#111827", "#94a3b8"
W = dict(width="stretch")


def layout(fig, xt, yt, h=420):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), xaxis_title=xt, yaxis_title=yt,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def sci(v):
    return f"{v:.2e}"


# ----------------------------------------------------------------------------
# Sidebar - inputs
# ----------------------------------------------------------------------------
st.sidebar.title("Inputs")

st.sidebar.subheader("Gas")
names = st.sidebar.multiselect("Components", list(GASES), default=["Carbon dioxide (CO2)"])
if not names:
    st.info("Choose at least one gas in the sidebar.")
    st.stop()
fractions = []
if len(names) > 1:
    st.sidebar.caption("Mole fractions (normalised automatically)")
    for nm in names:
        fractions.append(st.sidebar.number_input(nm, 0.0, 1.0, round(1.0 / len(names), 3), 0.01, format="%.3f"))
    if sum(fractions) <= 0:
        st.error("At least one mole fraction must be greater than zero.")
        st.stop()
else:
    fractions = [1.0]
total = sum(fractions)
y = [f / total for f in fractions]
coef = mixture_coefficients(names, fractions)
T_lo, T_hi = valid_range(names)

st.sidebar.subheader("Process")
T1c = st.sidebar.number_input("Inlet temperature T₁ (°C)", -50.0, 2500.0, 25.0, 5.0)
T2c = st.sidebar.number_input("Outlet temperature T₂ (°C)", -50.0, 2500.0, 600.0, 5.0)
n_flow = st.sidebar.number_input("Molar flow rate (mol/s)", 0.01, 1e5, 10.0, 1.0)

st.sidebar.subheader("Numerical method")
n = st.sidebar.select_slider("Number of intervals n", options=[6, 12, 18, 24, 36, 48, 72, 96, 144, 192], value=6,
                             help="Multiples of 6, so that all three rules can use the same n "
                                  "(Simpson's 1/3 needs an even n, Simpson's 3/8 a multiple of 3).")

T1, T2 = T1c + 273.15, T2c + 273.15
f_cp = lambda T: cp(T, coef)

# ----------------------------------------------------------------------------
# Header and main result
# ----------------------------------------------------------------------------
st.title("Heat Duty Calculator")
st.caption("Heat needed to change the temperature of a gas stream when its heat capacity varies with "
           "temperature: Q = ṅ ∫ Cp(T) dT. The integral is evaluated with hand-written trapezoidal, Simpson's "
           "and Gauss–Legendre (2 to 5 point) rules and checked against the exact integral.")

if abs(T2 - T1) < 1e-9:
    st.info("Inlet and outlet temperatures are equal, so the heat duty is zero. Change one of them.")
    st.stop()
if min(T1, T2) < T_lo - 0.01 or max(T1, T2) > T_hi + 0.01:
    st.warning(f"The heat-capacity correlation for this gas is valid from {T_lo - 273.15:.0f} °C to "
               f"{T_hi - 273.15:.0f} °C. Outside that range the result is an extrapolation.")

exact = exact_enthalpy(T1, T2, coef)                       # J/mol
results = {nm: fn(f_cp, T1, T2, n) for nm, fn in METHODS.items()}
h = (T2 - T1) / n
to_kW = n_flow / 1000.0
cp_mean = exact / (T2 - T1)

m = st.columns(4)
m[0].metric("Heat duty Q (Simpson's 1/3)", f"{results["Simpson's 1/3"] * to_kW:,.2f} kW",
            help="Positive = heat must be supplied. Negative = heat must be removed.")
m[1].metric("Enthalpy change ΔH", f"{exact / 1000:,.3f} kJ/mol")
m[2].metric("Mean heat capacity", f"{cp_mean:.2f} J/(mol·K)", help="ΔH / (T₂ − T₁)")
m[3].metric("Interval width h", f"{abs(h):.2f} K")

tabs = st.tabs(["Heat duty", "Accuracy and convergence", "Error estimate", "Outlet temperature (bisection)",
                "Verification", "Theory"])

# ----------------------------------------------------------------------------
# Tab 1 - result
# ----------------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Heat capacity and the area being integrated")
        lo, hi = min(T1, T2), max(T1, T2)
        pad = 0.08 * (hi - lo)
        TT = np.linspace(max(lo - pad, 150.0), hi + pad, 400)
        fig = go.Figure()
        Tin = np.linspace(lo, hi, 300)
        fig.add_trace(go.Scatter(x=Tin - 273.15, y=[f_cp(t) for t in Tin], mode="lines", line=dict(width=0),
                                 fill="tozeroy", fillcolor="rgba(37,99,235,0.15)", name="Area = ΔH", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=TT - 273.15, y=[f_cp(t) for t in TT], mode="lines", name="Cp(T)",
                                 line=dict(color=C_CURVE, width=2.5)))
        if n <= 24:
            nodes = np.linspace(T1, T2, n + 1)
            fig.add_trace(go.Scatter(x=nodes - 273.15, y=[f_cp(t) for t in nodes], mode="lines+markers",
                                     name=f"Trapezoids (n = {n})", line=dict(color=COL["Trapezoidal"], width=1.5),
                                     marker=dict(size=6)))
            for t in nodes:
                fig.add_shape(type="line", x0=t - 273.15, x1=t - 273.15, y0=0, y1=f_cp(t),
                              line=dict(color=COL["Trapezoidal"], width=0.8, dash="dot"))
        layout(fig, "Temperature (°C)", "Cp, J/(mol·K)", h=440)
        ymin = min(f_cp(t) for t in TT); ymax = max(f_cp(t) for t in TT)
        fig.update_yaxes(range=[ymin - 0.6 * (ymax - ymin + 1e-9), ymax + 0.15 * (ymax - ymin + 1e-9)])
        st.plotly_chart(fig, **W)
        st.caption("The shaded area under the curve is the enthalpy change per mole. The numerical rules estimate "
                   "that area from Cp evaluated at equally spaced temperatures. The vertical axis does not start "
                   "at zero, so the curvature is easier to see.")
    with c2:
        st.subheader("Results")
        rows = "| Method | Q (kW) | Error (J/mol) | Relative error | Cp evaluations |\n|---|---|---|---|---|\n"
        for nm, val in results.items():
            err = val - exact
            rows += f"| {nm} | {val * to_kW:,.4f} | {err:+.2e} | {abs(err / exact):.1e} | {evaluations(nm, n)} |\n"
        rows += f"| **Exact integral** | **{exact * to_kW:,.4f}** | – | – | – |\n"
        st.markdown(rows)
        st.caption(f"n = {n} intervals, h = {abs(h):.3f} K. Q = ṅ × ΔH with ṅ = {n_flow:g} mol/s.")
        A, B, C, D = coef
        st.markdown("**Heat capacity used**")
        st.latex(r"\frac{C_p}{R} = A + BT + CT^2 + \frac{D}{T^2}")
        st.markdown(f"| A | B (K⁻¹) | C (K⁻²) | D (K²) |\n|---|---|---|---|\n"
                    f"| {A:.4f} | {B:.4e} | {C:.4e} | {D:.4e} |")
        if len(names) > 1:
            st.caption("Mixture coefficients are mole-fraction averages: "
                       + ", ".join(f"{nm.split(' (')[0]} {yi:.3f}" for nm, yi in zip(names, y)) + ".")
        if abs(D) < 1e-12:
            st.info("For this gas D = 0, so Cp is a quadratic in T. Simpson's rules integrate any polynomial up to "
                    "degree 3 exactly, and so do the Gauss–Legendre rules, so their error here is only round-off. "
                    "Add a gas with a D term "
                    "(CO₂, N₂, H₂O) to see a real Simpson error.")

    st.divider()
    st.subheader("Why a constant heat capacity is not good enough")
    q_const_in = f_cp(T1) * (T2 - T1)
    q_const_avg = 0.5 * (f_cp(T1) + f_cp(T2)) * (T2 - T1)
    st.markdown(
        f"| Assumption | ΔH (J/mol) | Error vs exact |\n|---|---|---|\n"
        f"| Cp constant at the inlet value, {f_cp(T1):.2f} J/(mol·K) | {q_const_in:,.1f} | {100 * (q_const_in - exact) / exact:+.2f} % |\n"
        f"| Average of inlet and outlet Cp (one trapezoid) | {q_const_avg:,.1f} | {100 * (q_const_avg - exact) / exact:+.2f} % |\n"
        f"| Exact integral of Cp(T) | {exact:,.1f} | – |")

# ----------------------------------------------------------------------------
# Tab 2 - convergence
# ----------------------------------------------------------------------------
with tabs[1]:
    st.subheader("How the error falls as the number of intervals increases")
    ns = [6, 12, 24, 48, 96, 192, 384]
    errs = {nm: [abs(fn(f_cp, T1, T2, k) - exact) for k in ns] for nm, fn in METHODS.items()}
    floor = 1e-12 * abs(exact)
    xmode = st.radio("Horizontal axis", ["Number of intervals n", "Number of Cp evaluations"], horizontal=True,
                     help="Gauss–Legendre uses 2 to 5 evaluations per interval, the other rules about 1. "
                          "Comparing by evaluations is the fair measure of work done.")
    by_evals = xmode.startswith("Number of Cp")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for nm in METHODS:
            xs = [evaluations(nm, k) for k in ns] if by_evals else ns
            pts = [(x_, e) for x_, e in zip(xs, errs[nm]) if e > floor]
            if len(pts) < len(ns):                       # show the first point that reached round-off, then stop
                pts.append((xs[len(pts)], floor))
            fig.add_trace(go.Scatter(x=[p_[0] for p_ in pts], y=[p_[1] for p_ in pts], mode="lines+markers", name=nm,
                                     line=dict(color=COL[nm], width=2.5, dash=DASH[nm])))
        if not by_evals:
            for p_, nm_ref, style in ((2, "Trapezoidal", "dot"), (4, "Simpson's 1/3", "dash"), (6, "Gauss-Legendre 3-point", "dashdot")):
                e0 = errs[nm_ref][0]
                if e0 > floor * 100:
                    ref = [(k, e0 * (ns[0] / k) ** p_) for k in ns if e0 * (ns[0] / k) ** p_ > floor]
                    fig.add_trace(go.Scatter(x=[r[0] for r in ref], y=[r[1] for r in ref], mode="lines",
                                             name=f"slope −{p_}", line=dict(color=C_REF, dash=style, width=1.2)))
        xr = [evaluations("Gauss-Legendre 5-point", ns[-1])] if by_evals else [ns[-1]]
        fig.add_trace(go.Scatter(x=[ns[0], xr[0]], y=[floor, floor], mode="lines", name="round-off level",
                                 line=dict(color="#dc2626", dash="dot", width=1)))
        layout(fig, xmode, "Absolute error in ΔH (J/mol)", h=460)
        fig.update_xaxes(type="log", tickvals=ns if not by_evals else None)
        fig.update_yaxes(type="log", exponentformat="e")
        st.plotly_chart(fig, **W)
    with c2:
        st.markdown("**Observed order of accuracy**")
        st.caption("Order p = log₂[ error(n) / error(2n) ]. Halving h should divide the error by 2ᵖ.")
        short = {"Trapezoidal": "Trap.", "Simpson's 1/3": "S 1/3", "Simpson's 3/8": "S 3/8",
                 "Gauss-Legendre 2-point": "GL-2", "Gauss-Legendre 3-point": "GL-3",
                 "Gauss-Legendre 4-point": "GL-4", "Gauss-Legendre 5-point": "GL-5"}
        tbl = "| n → 2n | " + " | ".join(short[k_] for k_ in METHODS) + " |\n|---|" + "---|" * len(METHODS) + "\n"
        for i in range(len(ns) - 1):
            cells = []
            for nm in METHODS:
                a, b = errs[nm][i], errs[nm][i + 1]
                cells.append(f"{math.log2(a / b):.2f}" if (a > floor * 50 and b > floor * 50) else "–")
            tbl += f"| {ns[i]} → {ns[i + 1]} | " + " | ".join(cells) + " |\n"
        st.markdown(tbl)
        st.caption("A dash means the error has reached round-off, so no order can be measured.")
        st.markdown("| Method | Order | Exact for polynomials up to | Error term |\n|---|---|---|---|\n"
                    "| Trapezoidal | 2 | degree 1 | (b−a)h² f″/12 |\n"
                    "| Simpson's 1/3 | 4 | degree 3 | (b−a)h⁴ f⁗/180 |\n"
                    "| Simpson's 3/8 | 4 | degree 3 | (b−a)h⁴ f⁗/80 |\n"
                    "| Gauss–Legendre 2-point | 4 | degree 3 | (b−a)h⁴ f⁗/4320 |\n"
                    "| Gauss–Legendre 3-point | 6 | degree 5 | (b−a)h⁶ f⁽⁶⁾/2016000 |\n"
                    "| Gauss–Legendre 4-point | 8 | degree 7 | (b−a)h⁸ f⁽⁸⁾/1.778×10⁹ |\n"
                    "| Gauss–Legendre 5-point | 10 | degree 9 | (b−a)h¹⁰ f⁽¹⁰⁾/2.535×10¹² |")
        st.caption("Error terms are magnitudes, with h the interval width. Simpson's rules and 2-point "
                   "Gauss–Legendre are all fourth order, but the Gauss constant is far smaller, "
                   "so it is more accurate at the same n.")

    st.divider()
    st.subheader("Intervals needed for a target accuracy")
    target_exp = st.slider("Target relative error, log10", -10, -2, -6)
    target = 10.0 ** target_exp
    out = "| Method | Smallest n (multiple of 6) | Cp evaluations |\n|---|---|---|\n"
    for nm, fn in METHODS.items():
        k, found = 6, None
        while k <= 60000:
            if abs(fn(f_cp, T1, T2, k) - exact) <= target * abs(exact):
                found = k
                break
            k = k + 6 if k < 120 else int(k * 1.25 // 6 + 1) * 6
        out += f"| {nm} | {found if found else 'more than 60 000'} | {evaluations(nm, found) if found else '–'} |\n"
    st.markdown(out)

# ----------------------------------------------------------------------------
# Tab 3 - error estimate without the exact answer
# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Estimating the error without knowing the exact answer")
    st.caption("In real problems (tabulated data, complicated functions) there is no exact integral to compare "
               "with. The error can still be estimated from two numerical results, one with n intervals and one "
               "with 2n. Here the exact integral is known, so the estimate itself can be checked.")
    st.latex(r"\text{error in } I_{2n} \;\approx\; \frac{I_n - I_{2n}}{2^p - 1}"
             r"\qquad\qquad I_{\text{improved}} = I_{2n} - \frac{I_n - I_{2n}}{2^p - 1}")
    st.caption(f"p is the order of the rule. Using n = {n} from the sidebar, so the pair is n = {n} and 2n = {2 * n}.")
    tb = ("| Method | p | I(n) (J/mol) | I(2n) (J/mol) | Estimated error | True error | Estimate / true | "
          "Error after improvement |\n|---|---|---|---|---|---|---|---|\n")
    est_rows = []
    for nm, fn in METHODS.items():
        I1, I2 = fn(f_cp, T1, T2, n), fn(f_cp, T1, T2, 2 * n)
        est = richardson_error(I1, I2, ORDER[nm])
        true = I2 - exact
        improved_err = (I2 - est) - exact
        at_roundoff = abs(true) < 50 * 1e-12 * abs(exact)
        ratio = "round-off" if at_roundoff else f"{est / true:.3f}"
        est_rows.append((nm, est, true, at_roundoff))
        tb += (f"| {nm} | {ORDER[nm]} | {I1:,.5f} | {I2:,.5f} | {est:+.2e} | {true:+.2e} | {ratio} | "
               f"{improved_err:+.1e} |\n")
    st.markdown(tb)
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        show = [r for r in est_rows if not r[3]]
        fig.add_trace(go.Bar(x=[r[0] for r in show], y=[abs(r[1]) for r in show], name="Estimated error",
                             marker_color="#2563eb"))
        fig.add_trace(go.Bar(x=[r[0] for r in show], y=[abs(r[2]) for r in show], name="True error",
                             marker_color="#94a3b8"))
        layout(fig, "", f"Absolute error in I(2n), J/mol", h=360)
        fig.update_layout(barmode="group")
        fig.update_yaxes(type="log", exponentformat="e")
        if show:
            st.plotly_chart(fig, **W)
        else:
            st.info("Every rule has already reached round-off for this gas and n, so there is no error left to estimate.")
    with c2:
        st.markdown(
            "**Where the formula comes from.** If the error is proportional to hᵖ, then\n\n"
            "- I(n) = I + C·hᵖ\n"
            "- I(2n) = I + C·(h/2)ᵖ\n\n"
            "Subtracting removes the unknown exact value I and leaves C·(h/2)ᵖ = [I(n) − I(2n)] / (2ᵖ − 1), "
            "which is the error still in I(2n).\n\n"
            "**Reading the table.** A ratio close to 1 means the estimate is reliable. Removing the estimated "
            "error from I(2n) gives a better value (Richardson extrapolation), as the last column shows. "
            "The ratio drifts from 1 when n is small, because the error is not yet exactly proportional to hᵖ.")

# ----------------------------------------------------------------------------
# Tab 4 - outlet temperature by bisection (extension)
# ----------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Find the outlet temperature for a given heat duty")
    st.caption("The reverse problem: the heater supplies a known Q, and the outlet temperature is unknown. "
               "T₂ appears as the upper limit of the integral, so it is found by root-finding on "
               "g(T₂) = ṅ ∫ Cp dT − Q, using bisection with Simpson's 1/3 rule inside.")
    c1, c2 = st.columns([2, 3])
    with c1:
        q_default = float(round(0.75 * exact * to_kW, 2)) if abs(exact * to_kW) > 0.01 else 100.0
        Q_target = st.number_input("Heat duty Q (kW), negative for cooling", -1e7, 1e7, q_default, 10.0)
        tol_exp = st.slider("Tolerance on T₂ (K), log10", -8, 0, -6)
        st.caption(f"Inlet temperature {T1c:.1f} °C and flow rate {n_flow:g} mol/s are taken from the sidebar.")
    g = lambda T: n_flow * simpson13(f_cp, T1, T, 600) / 1000.0 - Q_target
    if Q_target >= 0:
        blo, bhi = T1, max(3500.0, T1 + 500.0)
    else:
        blo, bhi = 150.0, T1
    try:
        root, hist = bisection(g, blo, bhi, tol=10.0 ** tol_exp)
        solved = True
    except ValueError:
        solved = False
    with c1:
        if solved:
            st.metric("Outlet temperature T₂", f"{root - 273.15:,.3f} °C", delta=f"{len(hist)} bisection steps",
                      delta_color="off")
            check = n_flow * exact_enthalpy(T1, root, coef) / 1000.0
            st.markdown(f"**Check with the exact integral:** heating from T₁ to this T₂ needs "
                        f"**{check:,.4f} kW**, against the target {Q_target:,.4f} kW "
                        f"(difference {abs(check - Q_target):.1e} kW).")
            if root < T_lo - 0.01 or root > T_hi + 0.01:
                st.warning(f"This outlet temperature is outside the range where the heat-capacity correlation "
                           f"is valid ({T_lo - 273.15:.0f} °C to {T_hi - 273.15:.0f} °C).")
            st.caption(f"Theory: steps needed = log₂[(b − a)/tolerance] = "
                       f"{math.ceil(math.log2((bhi - blo) / 10.0 ** tol_exp))}.")
        else:
            st.error(f"No outlet temperature between {blo - 273.15:.0f} °C and {bhi - 273.15:.0f} °C gives this "
                     "heat duty. Reduce |Q| or increase the flow rate.")
    with c2:
        if solved:
            fig = go.Figure()
            ks = [r[0] for r in hist]
            fig.add_trace(go.Scatter(x=ks, y=[r[2] - 273.15 for r in hist], mode="lines", name="Upper bound",
                                     line=dict(color=COL["Trapezoidal"], width=1.5)))
            fig.add_trace(go.Scatter(x=ks, y=[r[1] - 273.15 for r in hist], mode="lines", name="Lower bound",
                                     line=dict(color=COL["Simpson's 3/8"], width=1.5), fill="tonexty",
                                     fillcolor="rgba(148,163,184,0.2)"))
            fig.add_trace(go.Scatter(x=ks, y=[r[3] - 273.15 for r in hist], mode="lines+markers", name="Midpoint",
                                     line=dict(color=COL["Simpson's 1/3"], width=2)))
            layout(fig, "Bisection step", "Temperature (°C)", h=340)
            st.plotly_chart(fig, **W)
            tb = "| Step | Lower (°C) | Upper (°C) | Midpoint (°C) | g(mid) (kW) |\n|---|---|---|---|---|\n"
            for r in hist[:8]:
                tb += f"| {r[0]} | {r[1] - 273.15:.3f} | {r[2] - 273.15:.3f} | {r[3] - 273.15:.3f} | {r[4]:+.4f} |\n"
            st.markdown(tb)
            if len(hist) > 8:
                st.caption(f"First 8 of {len(hist)} steps shown. The bracket halves at every step.")

# ----------------------------------------------------------------------------
# Tab 5 - verification
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Checks on the numerical methods")
    checks = []
    fine = {nm: fn(f_cp, T1, T2, 600) for nm, fn in METHODS.items()}
    for nm, v in fine.items():
        lim = 1e-5 if nm == "Trapezoidal" else 1e-9
        checks.append((f"{nm}, n = 600, against the exact integral", abs(v - exact) / abs(exact), lim,
                       "The rule converges to the hand-integrated answer."))
    cubic = lambda x: 2 * x**3 - x**2 + 3 * x + 1
    cub_exact = (0.5 * 3**4 - 3**3 / 3 + 1.5 * 9 + 3)
    checks.append(("Simpson's 1/3 on a cubic, n = 6", abs(simpson13(cubic, 0, 3, 6) - cub_exact), 1e-11,
                   "Simpson's rule is exact for polynomials up to degree 3."))
    checks.append(("Simpson's 3/8 on a cubic, n = 6", abs(simpson38(cubic, 0, 3, 6) - cub_exact), 1e-11,
                   "Same property for the 3/8 rule."))
    checks.append(("Gauss–Legendre 2-point on a cubic, n = 1", abs(gauss2(cubic, 0, 3, 1) - cub_exact), 1e-11,
                   "Two points are exact to degree 3, using only 2 evaluations."))
    quintic = lambda x: x**5 - 2 * x**4 + x
    checks.append(("Gauss–Legendre 3-point on a quintic, n = 1", abs(gauss3(quintic, 0, 2, 1) - (64 / 6 - 64 / 5 + 2)), 1e-11,
                   "Three points are exact to degree 5, using only 3 evaluations."))
    septic = lambda x: x**7 - 3 * x**4 + x
    sep_exact = 2**8 / 8 - 3 * 2**5 / 5 + 2**2 / 2
    checks.append(("Gauss–Legendre 4-point on a degree-7 polynomial, n = 1", abs(gauss4(septic, 0, 2, 1) - sep_exact), 1e-11,
                   "Four points are exact to degree 7, using only 4 evaluations."))
    nonic = lambda x: x**9 - x**5 + 2 * x
    non_exact = 2**10 / 10 - 2**6 / 6 + 2**2
    checks.append(("Gauss–Legendre 5-point on a degree-9 polynomial, n = 1", abs(gauss5(nonic, 0, 2, 1) - non_exact), 1e-11,
                   "Five points are exact to degree 9, using only 5 evaluations."))
    checks.append(("Gauss–Legendre weights sum to 2 (m = 2…5)",
                   max(abs(sum(legendre_nodes(k)[1]) - 2.0) for k in range(2, 6)), 1e-13,
                   "The weights must integrate the constant 1 over [−1, 1]."))
    checks.append(("Trapezoidal on a straight line, n = 6", abs(trapezoid(lambda x: 3 * x + 1, 0, 2, 6) - 8.0), 1e-12,
                   "The trapezoidal rule is exact for straight lines."))
    c0 = (3.5, 0.0, 0.0, 0.0)
    checks.append(("Constant Cp: every rule gives Cp·ΔT",
                   max(abs(fn(lambda T: cp(T, c0), 300.0, 500.0, 6) - 3.5 * R * 200.0) for fn in METHODS.values()), 1e-9,
                   "The limiting case used in introductory energy balances."))
    back = simpson13(f_cp, T2, T1, n)
    checks.append(("Cooling equals minus heating", abs(back + results["Simpson's 1/3"]), 1e-9 * abs(exact),
                   "Reversing the limits reverses the sign."))
    tb = "| Check | Value | Limit | Status | What it shows |\n|---|---|---|---|---|\n"
    for name, val, lim, why in checks:
        tb += f"| {name} | {sci(val)} | {lim:.0e} | {'PASS' if val < lim else 'FAIL'} | {why} |\n"
    st.markdown(tb)

    st.divider()
    st.subheader("The exact integral used as the reference")
    st.latex(r"\Delta H = \int_{T_1}^{T_2} C_p\,dT = R\left[A(T_2-T_1) + \frac{B}{2}(T_2^2-T_1^2) + "
             r"\frac{C}{3}(T_2^3-T_1^3) - D\left(\frac{1}{T_2}-\frac{1}{T_1}\right)\right]")
    A, B, C, D = coef
    terms = [("A term", R * A * (T2 - T1)), ("B term", R * B / 2 * (T2**2 - T1**2)),
             ("C term", R * C / 3 * (T2**3 - T1**3)), ("D term", -R * D * (1 / T2 - 1 / T1))]
    tb = "| Term | Contribution (J/mol) | Share |\n|---|---|---|\n"
    for nm, v in terms:
        tb += f"| {nm} | {v:,.3f} | {100 * v / exact:.2f} % |\n"
    tb += f"| **Total** | **{exact:,.3f}** | 100 % |\n"
    st.markdown(tb)
    st.caption(f"T₁ = {T1:.2f} K, T₂ = {T2:.2f} K. The A term alone is the constant-Cp answer; the other terms are "
               "the correction for temperature dependence.")

# ----------------------------------------------------------------------------
# Tab 6 - theory
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Chemical engineering")
    st.markdown("For a gas stream heated or cooled at constant pressure with no phase change and no reaction, "
                "the steady-state energy balance gives the heat duty as the molar flow times the enthalpy change:")
    st.latex(r"Q = \dot n\,\Delta H = \dot n\int_{T_1}^{T_2} C_p(T)\,dT")
    st.markdown("Heat capacity rises with temperature, because molecules store more energy in vibration when hot. "
                "It is correlated as")
    st.latex(r"\frac{C_p}{R} = A + BT + CT^2 + \frac{D}{T^2}\qquad (T\ \text{in kelvin})")
    st.markdown("For an ideal-gas mixture the heat capacity is the mole-fraction average of the components, "
                "so the mixture has the same form with averaged coefficients.")
    st.subheader("Numerical methods")
    st.markdown("The interval from T₁ to T₂ is divided into n equal intervals of width h = (T₂ − T₁)/n, "
                "with Cp evaluated at each point, fᵢ = Cp(T₁ + ih).")
    st.markdown("**Trapezoidal rule.** A straight line replaces the curve on each interval.")
    st.latex(r"I \approx \frac{h}{2}\left[f_0 + 2(f_1+\dots+f_{n-1}) + f_n\right],\qquad \text{error}\propto h^2")
    st.markdown("**Simpson's 1/3 rule.** A parabola replaces the curve on each pair of intervals (n even).")
    st.latex(r"I \approx \frac{h}{3}\left[f_0 + 4(f_1+f_3+\dots) + 2(f_2+f_4+\dots) + f_n\right],\qquad \text{error}\propto h^4")
    st.markdown("**Simpson's 3/8 rule.** A cubic replaces the curve on each group of three intervals (n a multiple of 3).")
    st.latex(r"I \approx \frac{3h}{8}\left[f_0 + 3(f_1+f_2+f_4+f_5+\dots) + 2(f_3+f_6+\dots) + f_n\right],\qquad \text{error}\propto h^4")
    st.markdown("**Gauss–Legendre quadrature.** The sample points are not equally spaced. On each interval they sit "
                "at positions chosen so that the rule is exact for the highest possible polynomial degree: m points "
                "are exact up to degree 2m − 1. With the interval mapped to −1 ≤ t ≤ 1:")
    st.latex(r"\int_{-1}^{1} f(t)\,dt \approx f\!\left(-\tfrac{1}{\sqrt3}\right) + f\!\left(\tfrac{1}{\sqrt3}\right)"
             r"\qquad\text{(2 points, error}\propto h^4)")
    st.latex(r"\int_{-1}^{1} f(t)\,dt \approx \tfrac{5}{9}f\!\left(-\sqrt{\tfrac35}\right) + \tfrac{8}{9}f(0) + "
             r"\tfrac{5}{9}f\!\left(\sqrt{\tfrac35}\right)\qquad\text{(3 points, error}\propto h^6)")
    st.latex(r"\int_{-1}^{1} f(t)\,dt \approx \sum_{i=1}^{m} w_i f(t_i),\qquad P_m(t_i)=0,\qquad "
             r"w_i = \frac{2}{(1-t_i^2)\,[P_m'(t_i)]^2}\qquad\text{(m points, error}\propto h^{2m})")
    st.markdown("The 4- and 5-point rules are not written out by hand. The program finds the roots tᵢ of the Legendre "
                "polynomial Pₘ with Newton's method (Pₘ from its three-term recurrence), then computes the weights "
                "from the formula above.")
    st.markdown("A real interval from x₀ to x₁ is mapped with x = (x₀+x₁)/2 + (h/2)·t, and the sum is multiplied by h/2.")
    st.markdown("**Error estimate (Richardson).** Computing the integral with n and with 2n intervals gives an "
                "estimate of the error that needs no exact answer:")
    st.latex(r"\text{error in } I_{2n} \approx \frac{I_n - I_{2n}}{2^p - 1}")
    st.markdown("**Bisection.** To find T₂ for a given Q, the bracket containing the root of "
                "g(T₂) = ṅ∫Cp dT − Q is halved repeatedly, keeping the half where g changes sign. "
                "It always converges here because g increases steadily with T₂ (Cp is positive).")
    # ------------------------------------------------------------------
    # Detailed theory, following the order of Chapra and Canale
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Detailed theory of the methods used")
    st.caption("Organised as in Chapra and Canale, *Numerical Methods for Engineers*: bracketing methods, "
               "Newton–Cotes integration formulas, then Romberg (Richardson) extrapolation and Gauss quadrature. "
               "Chapter numbers differ between editions, so look the topics up by name.")

    with st.expander("1. Newton–Cotes formulas: trapezoidal, Simpson's 1/3 and 3/8"):
        st.markdown("**Idea.** Replace the hard function f(x) by a polynomial fₖ(x) that passes through equally "
                    "spaced points, and integrate the polynomial exactly. The polynomial is easy to integrate, and "
                    "the more points it passes through, the closer it follows f:")
        st.latex(r"I = \int_a^b f(x)\,dx \;\approx\; \int_a^b f_k(x)\,dx")
        st.markdown("The *closed* Newton–Cotes formulas use points at both ends of the interval. "
                    "A first-degree polynomial gives the trapezoidal rule, a second-degree one Simpson's 1/3 rule, "
                    "and a third-degree one Simpson's 3/8 rule.")
        st.markdown("**Trapezoidal rule** (straight line through two points). Single application and truncation error:")
        st.latex(r"I \approx (b-a)\,\frac{f(a)+f(b)}{2},\qquad E_t = -\frac{1}{12}f''(\xi)\,(b-a)^3")
        st.markdown("Applied over n segments of width h = (b − a)/n, the errors add up and the local error "
                    "(b − a)³ becomes h² overall:")
        st.latex(r"I \approx \frac{h}{2}\Big[f_0 + 2\sum_{i=1}^{n-1}f_i + f_n\Big],\qquad "
                 r"E_a = -\frac{(b-a)}{12}\,h^2\,\bar f''")
        st.markdown("Here f̄″ is the average second derivative over the interval. Halving h cuts the error by 4.")
        st.markdown("**Simpson's 1/3 rule** (parabola through three points). Single application, with h = (b − a)/2:")
        st.latex(r"I \approx \frac{h}{3}\big[f_0 + 4f_1 + f_2\big],\qquad E_t = -\frac{1}{90}h^5 f^{(4)}(\xi) "
                 r"= -\frac{(b-a)^5}{2880}f^{(4)}(\xi)")
        st.markdown("The error contains the **fourth** derivative, not the third. A parabola would be expected to "
                    "be exact only for degree 2, but the odd cubic term cancels by symmetry, so the rule is exact up "
                    "to degree 3. Applied to n segments (n even) the error is")
        st.latex(r"E_a = -\frac{(b-a)}{180}\,h^4\,\bar f^{(4)}")
        st.markdown("**Simpson's 3/8 rule** (cubic through four points). Single application, with h = (b − a)/3:")
        st.latex(r"I \approx \frac{3h}{8}\big[f_0 + 3f_1 + 3f_2 + f_3\big],\qquad E_t = -\frac{3}{80}h^5 f^{(4)}(\xi)"
                 r"\;\Rightarrow\; E_a = -\frac{(b-a)}{80}\,h^4\,\bar f^{(4)}")
        st.markdown("It is also exact up to degree 3 and fourth order, but its error constant (1/80) is larger than "
                    "that of the 1/3 rule (1/180), so it is less accurate at equal h. Its use is as a companion: "
                    "if the number of segments is odd, one 3/8 application over three segments plus 1/3 "
                    "applications over the rest handles it. This program avoids the issue by using n as a multiple of 6.")
        st.markdown("**What this means for Cp(T).** With Cp/R = A + BT + CT² + D/T², the derivatives are")
        st.latex(r"\frac{f''}{R} = 2C + \frac{6D}{T^4},\qquad \frac{f^{(4)}}{R} = \frac{120\,D}{T^6}")
        st.markdown("The A, B and C terms have no fourth derivative at all. So Simpson's rules (and the Gauss rules "
                    "with 2 or more points) are exact whenever D = 0, and for gases with a D term the whole "
                    "error comes from D/T². The trapezoidal rule still has an error from the C term, which is why "
                    "it is never exact for these gases. This explains the blue info box in the *Heat duty* tab.")

    with st.expander("2. Error estimation and Richardson extrapolation (Romberg idea)"):
        st.markdown("The truncation-error formulas above need the derivative f⁗ or f″, which is usually unknown. "
                    "The practical alternative is to compute the integral twice, with step sizes h and h/2, and "
                    "compare. If the error of a rule is proportional to hᵖ, then")
        st.latex(r"I = I(h) + c\,h^p,\qquad I = I(h/2) + c\,(h/2)^p")
        st.markdown("Eliminating the unknown constant c gives an improved estimate and an error estimate:")
        st.latex(r"I \approx I(h/2) + \frac{I(h/2) - I(h)}{2^p - 1},\qquad "
                 r"E_a \approx \frac{I(h/2) - I(h)}{2^p - 1}")
        st.markdown("For the trapezoidal rule p = 2, so the correction is one third of the difference: "
                    "I ≈ (4/3)·I(h/2) − (1/3)·I(h). This is the first step of **Romberg integration**, and the "
                    "result is exactly Simpson's 1/3 rule. Repeating the process with p = 4, 6, … gives the "
                    "triangular Romberg table, each level raising the order by 2.")
        st.markdown("The *Error estimate* tab uses this with p = 2 (trapezoidal), 4 (Simpson, Gauss 2-point), "
                    "6 (Gauss 3-point), 8 and 10. The estimate is reliable when h is small enough that the leading "
                    "hᵖ term dominates the error. For very coarse n the ratio of estimated to true error drifts away "
                    "from 1.")

    with st.expander("3. Gauss quadrature (Gauss–Legendre)"):
        st.markdown("**Idea.** Newton–Cotes formulas fix the sample points at equal spacing, including the end points. "
                    "Gauss quadrature also treats the points as unknowns, so an m-point rule has 2m free numbers "
                    "(m locations and m weights) and can be made exact up to degree 2m − 1, the best possible.")
        st.markdown("**Method of undetermined coefficients, 2 points.** Work on −1 ≤ t ≤ 1 and require the rule "
                    "c₀f(t₀) + c₁f(t₁) to be exact for 1, t, t² and t³:")
        st.latex(r"\begin{aligned} c_0 + c_1 &= 2 \\ c_0t_0 + c_1t_1 &= 0 \\ "
                 r"c_0t_0^2 + c_1t_1^2 &= \tfrac23 \\ c_0t_0^3 + c_1t_1^3 &= 0 \end{aligned}"
                 r"\quad\Rightarrow\quad c_0=c_1=1,\;\; t_{0,1} = \mp\frac{1}{\sqrt3} = \mp 0.5773503")
        st.markdown("**Change of variable.** A real interval a ≤ x ≤ b is mapped onto −1 ≤ t ≤ 1 by")
        st.latex(r"x = \frac{b+a}{2} + \frac{b-a}{2}\,t,\qquad dx = \frac{b-a}{2}\,dt"
                 r"\quad\Rightarrow\quad \int_a^b f(x)\,dx = \frac{b-a}{2}\int_{-1}^{1} f(x(t))\,dt")
        st.markdown("In the composite form used here, this mapping is applied to each of the n intervals separately "
                    "(half-width h/2, midpoint xₘ), and the contributions are summed.")
        st.markdown("**Higher-point formulas.** Solving the same equations by hand gets awkward, so tables are used. "
                    "The points are the roots of the Legendre polynomial Pₘ(t), and the weights follow from them. "
                    "This program does not store a table: `legendre_nodes()` computes them with Newton's method.")
        st.markdown("| Points m | Locations tᵢ | Weights wᵢ | Exact up to degree | Error order |\n"
                    "|---|---|---|---|---|\n"
                    "| 2 | ±0.5773503 | 1 | 3 | h⁴ |\n"
                    "| 3 | 0 ; ±0.7745967 | 0.8888889 ; 0.5555556 | 5 | h⁶ |\n"
                    "| 4 | ±0.3399810 ; ±0.8611363 | 0.6521452 ; 0.3478548 | 7 | h⁸ |\n"
                    "| 5 | 0 ; ±0.5384693 ; ±0.9061798 | 0.5688889 ; 0.4786287 ; 0.2369269 | 9 | h¹⁰ |")
        st.markdown("**Cost versus accuracy.** The m-point rule needs m function evaluations per interval, so "
                    "the fair comparison is by number of evaluations, not by n. Because the sample points are interior, "
                    "Gauss rules cannot reuse end-point values the way Newton–Cotes rules do, and they need a function "
                    "that can be evaluated anywhere. That is true here, since Cp(T) is a formula. For tabulated data "
                    "at fixed temperatures, Newton–Cotes rules are the right tool.")

    with st.expander("4. Bisection (bracketing method for roots)"):
        st.markdown("**Problem.** Given the heat duty Q, find the outlet temperature T₂ that satisfies "
                    "g(T₂) = ṅ ∫ Cp dT − Q = 0. This is a root-finding problem, and the integral makes g impossible "
                    "to invert algebraically for a general Cp(T).")
        st.markdown("**Principle.** If g is continuous and g(a) and g(b) have opposite signs, at least one root lies "
                    "between a and b (the intermediate value theorem). Bisection keeps such a bracket and "
                    "halves it each step:")
        st.latex(r"T_r = \frac{T_l + T_u}{2},\qquad "
                 r"\begin{cases} g(T_l)\,g(T_r) < 0 & \Rightarrow\; T_u = T_r \\ "
                 r"g(T_l)\,g(T_r) > 0 & \Rightarrow\; T_l = T_r \\ g(T_l)\,g(T_r) = 0 & \Rightarrow\; \text{root found}\end{cases}")
        st.markdown("**Error and number of iterations.** After each step the bracket is half as wide, and the "
                    "midpoint is at most half a bracket from the root. With initial width Δ₀ = T_u − T_l:")
        st.latex(r"E_a^{(k)} = \frac{\Delta_0}{2^k}\qquad\Rightarrow\qquad k = \log_2\frac{\Delta_0}{E_{a,\mathrm{d}}}")
        st.markdown("The number of steps depends only on the starting bracket and the tolerance, not on the shape "
                    "of g. This is exactly the formula printed under the result in the *Outlet temperature* tab. "
                    "Bisection is slow (one binary digit of accuracy per step) but cannot fail once the root is "
                    "bracketed. Here that is guaranteed: Cp > 0 means g rises steadily with T₂, so there is "
                    "exactly one root.")
        st.markdown("**Nested use.** Each bisection step evaluates g, and each g evaluation is a full numerical "
                    "integration (Simpson's 1/3 with 600 intervals). So the two topics are used together: "
                    "integration supplies the function, bisection finds its zero.")

    with st.expander("5. How the methods fit together in this program"):
        st.markdown("1. **Model:** Q = ṅ ∫ Cp(T) dT with a polynomial-in-T heat capacity.\n"
                    "2. **Reference:** the integral is done by hand (`exact_enthalpy`), so every rule can be tested.\n"
                    "3. **Numerical rules:** trapezoidal, Simpson's 1/3 and 3/8, Gauss–Legendre 2- to 5-point.\n"
                    "4. **Error:** compared with the exact value, and estimated without it by Richardson.\n"
                    "5. **Inverse problem:** bisection on top of the integration to find T₂ for a given Q.")

    st.subheader("Data source")
    st.markdown("Heat-capacity coefficients are in the form used by Smith, Van Ness and Abbott, "
                "*Introduction to Chemical Engineering Thermodynamics*, Appendix C. Check the values in `gases.py` "
                "against your edition before citing them.")
    st.markdown("Numerical methods follow S. C. Chapra and R. P. Canale, *Numerical Methods for Engineers* "
                "(McGraw-Hill): bracketing methods, Newton–Cotes integration formulas, Romberg integration and "
                "Gauss quadrature.")
