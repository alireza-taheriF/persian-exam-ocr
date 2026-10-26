from htr_eval.ensemble import fuse


def test_majority_word_wins_and_ties_keep_medoid():
    assert fuse(["من به خانه رفتم", "من به خانه رفتم", "من به حانه رفتم"]) == "من به خانه رفتم"
    assert fuse(["من به حانه رفتم", "من به خانه رفتم", "من به خانه رفتم"]) == "من به خانه رفتم"
    assert fuse(["سلام دنیا", "سلام جهان"]) in {"سلام دنیا", "سلام جهان"}  # tie: a medoid word survives
    assert fuse(["تنها"]) == "تنها"
