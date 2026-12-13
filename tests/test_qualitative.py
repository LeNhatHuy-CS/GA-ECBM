"""Case selection and readable concept values of ga_ecbm.analysis.qualitative."""
import numpy as np


def test_qualitative_case_kinds():
    """select(): one case of each kind A-D on a hand-made example (4 cases, groups {0} and {1}, subsets (), (0,),
    (0, 1)); group_value() names the value of a single-concept group."""
    from ga_ecbm.analysis import qualitative
    y = np.array([0, 1, 2, 3])
    truth = np.array([[1, 0], [1, 1], [0, 0], [1, 0]])
    subsets = [(), (0,), (0, 1)]
    ga_pred_c = np.stack([np.array([[1, 0], [0, 1], [0, 0], [1, 0]])] * 3)   # case 1: GA had group 0 wrong
    ga = {"labels": y, "concepts": truth, "subsets": subsets, "pred_c": ga_pred_c,
          "pred_y": np.array([[0, 9, 2, 9], [0, 1, 2, 9], [0, 1, 7, 8]]),
          "p_true": np.array([[.9, .1, .8, .2], [.9, .7, .8, .1], [.9, .7, .3, .05]])}
    ecbm = {"labels": y, "concepts": truth, "subsets": subsets, "pred_c": np.stack([truth] * 3),
            "pred_y": np.array([[0, 9, 2, 3], [5, 9, 2, 3], [5, 9, 2, 3]]),
            "p_true": np.array([[.8, .1, .8, .6], [.2, .1, .8, .6], [.2, .1, .8, .6]])}
    picked, counts = qualitative.select(ga, ecbm, 3, ecbm["pred_c"][0])
    assert picked == {"A": [(0, 1)], "B": [(1, 1)], "C": [(2, 2)], "D": [(3, 2)]}, picked
    assert counts == {"A": 1, "B": 1, "C": 1, "D": 1}, counts
    # kind A needs the verified groups to be right in ECBM's own prediction already
    wrong_before = ecbm["pred_c"][0].copy()
    wrong_before[0, 0] = 0
    assert qualitative.select(ga, ecbm, 3, wrong_before)[0]["A"] == []
    names = ["has_eye_color::black", "has_bill_shape::dagger", "has_bill_shape::hooked", "Smiling"]
    assert qualitative.group_value(names, [0], [1, 0, 0, 0]) == "black"
    assert qualitative.group_value(names, [0], [0, 0, 0, 0]) == "not black"
    assert qualitative.group_value(names, [1, 2], [0, 1, 1, 0]) == "dagger/hooked"
    assert qualitative.group_value(names, [1, 2], [0, 0, 0, 0]) == "none"
    assert qualitative.group_value(names, [3], [0, 0, 0, 1]) == "yes"
    assert qualitative.group_name(names, [1, 2]) == "has_bill_shape"
