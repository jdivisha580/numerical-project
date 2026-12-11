# Heat Duty Calculator with Temperature-Dependent Heat Capacity

Numerical Analysis for Chemical Engineers project.
Numerical methods: **numerical integration** (trapezoidal, Simpson's 1/3, Simpson's 3/8, Gauss-Legendre 2-, 3-, 4- and 5-point; the nodes and weights for m points are computed by Newton's method on the Legendre polynomial),
**Richardson error estimation**, and **root finding** (bisection).

## Files

| File | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `integration.py` | Hand-written integration rules (incl. `legendre_nodes()` for Gauss-Legendre), error estimate and bisection |
| `gases.py` | Heat-capacity coefficients and the exact integral |
| `run_app.py` | Launcher |
| `tests/test_all.py` | Automated checks |

## Run on your computer

```
pip install -r requirements.txt
python run_app.py
python tests/test_all.py
```

Run these from inside the folder that contains `app.py`.

## Put it online (public URL, required by the brief)

1. Create a free GitHub account and a new **public** repository.
2. Upload every file in this folder to it (keep `tests/` as a folder).
3. Go to https://share.streamlit.io, sign in with GitHub, choose **Create app**.
4. Pick the repository, branch `main`, main file `app.py`. Under Advanced settings choose Python 3.12 or 3.13.
5. Click **Deploy**. After a minute or two you get a URL of the form `https://<name>.streamlit.app`.

## Model

Q = n * integral of Cp(T) dT from T1 to T2, with Cp/R = A + B T + C T^2 + D/T^2 (T in kelvin).
Mixtures use mole-fraction-averaged coefficients.

## Data source to cite

Coefficients follow the form in Smith, Van Ness and Abbott, *Introduction to Chemical Engineering
Thermodynamics*, Appendix C. They were typed from memory of that table: **check them against your
edition before submitting**.

Numerical methods theory follows S. C. Chapra and R. P. Canale, *Numerical Methods for Engineers* (McGraw-Hill); the Theory tab of the app explains each method.
