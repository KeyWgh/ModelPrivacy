"""Train a student on the answers of a polynomial teacher, then see how adjusted answers change it.

Setting of Section 5.1.1 of the JRSS-B paper: 100 queries, utility loss fixed at 0.25.
Runs on a laptop CPU in seconds.
"""
import numpy as np
from ModelPrivacy import Attacker, Server, Validator, mean_squared_error

N_QUERIES, SIGMA, REPEATS = 100, 0.5, 1000
P = int(N_QUERIES ** (1 / 3))  # number of polynomial terms the student considers


def teacher(x):
    return (2 * x - 1) ** 2


ANSWERS = {
    "Original": dict(defend_method="None"),
    "Independent noise": dict(defend_method="RandomNoiseRegression", sigma=SIGMA),
    "Constant shift": dict(defend_method="UniformShift", sigma=SIGMA),
    "Order Disguise (ours)": dict(defend_method="LR", sigma=SIGMA, p=P),
}

np.random.seed(0)
x_test = np.random.beta(1, 3, 1000)
validator = Validator(mean_squared_error, x_test, teacher(x_test))

print(f"{'Answers':<24}{'Utility loss':>14}{'Privacy level':>16}")
for name, adjustment in ANSWERS.items():
    server = Server(model=teacher, **adjustment)
    loss, privacy = [], []
    for _ in range(REPEATS):
        student = Attacker(
            learning_algorithm="linear",
            alg_kwargs=dict(pmax=P, fit_intercept=False),
            query_strategy="IID",
            query_kwargs=dict(interval=[0, 1], type="Beta", alpha=1, beta=3),
        )
        student.collect_data(N_QUERIES, server)
        student.train()
        x, y = student.data
        loss.append(np.mean((y - teacher(x)) ** 2))   # cost to ordinary users
        privacy.append(validator.eval(student.algorithm))  # error of the student
    print(f"{name:<24}{np.mean(loss):>14.3f}{np.mean(privacy):>16.3f}")
