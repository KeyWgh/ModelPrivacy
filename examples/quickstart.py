"""Steal a polynomial model through queries, then see how each defense changes the result.

Setting of Section 5.1.1 of the JRSS-B paper: 100 queries, utility loss fixed at 0.25.
Runs on a laptop CPU in seconds.
"""
import numpy as np
from ModelPrivacy import Attacker, Server, Validator, mean_squared_error

N_QUERIES, SIGMA, REPEATS = 100, 0.5, 1000
P = int(N_QUERIES ** (1 / 3))  # number of polynomial terms the attacker considers


def owner_model(x):
    return (2 * x - 1) ** 2


DEFENSES = {
    "No Defense": dict(defend_method="None"),
    "IID Noising": dict(defend_method="RandomNoiseRegression", sigma=SIGMA),
    "Constant Noising": dict(defend_method="UniformShift", sigma=SIGMA),
    "Order Disguise (ours)": dict(defend_method="LR", sigma=SIGMA, p=P),
}

np.random.seed(0)
x_test = np.random.beta(1, 3, 1000)
validator = Validator(mean_squared_error, x_test, owner_model(x_test))

print(f"{'Defense':<24}{'Utility loss':>14}{'Privacy level':>16}")
for name, defense in DEFENSES.items():
    server = Server(model=owner_model, **defense)
    loss, privacy = [], []
    for _ in range(REPEATS):
        attacker = Attacker(
            learning_algorithm="linear",
            alg_kwargs=dict(pmax=P, fit_intercept=False),
            query_strategy="IID",
            query_kwargs=dict(interval=[0, 1], type="Beta", alpha=1, beta=3),
        )
        attacker.collect_data(N_QUERIES, server)
        attacker.train()
        x, y = attacker.data
        loss.append(np.mean((y - owner_model(x)) ** 2))   # harm to ordinary users
        privacy.append(validator.eval(attacker.algorithm))  # error of the stolen copy
    print(f"{name:<24}{np.mean(loss):>14.3f}{np.mean(privacy):>16.3f}")
