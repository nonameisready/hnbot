import numpy as np
import pytest

from hnbot.bci.ssvep import Decider, SSVEPClassifier, synth_ssvep
from hnbot.bci.bridge import DEFAULT_FREQS

FS = 250.0


@pytest.mark.parametrize("target", range(4))
def test_cca_finds_target(target):
    clf = SSVEPClassifier(DEFAULT_FREQS, FS, window_s=2.0)
    hits = 0
    for seed in range(20):
        x = synth_ssvep(DEFAULT_FREQS[target], FS, 3.0, seed=seed)
        best, _ = clf.classify(x)
        hits += best == target
    assert hits >= 18, hits


def test_no_gaze_never_fires():
    clf = SSVEPClassifier(DEFAULT_FREQS, FS, window_s=2.0)
    dec = Decider()
    fired = []
    for k in range(80):  # 20 s of 0.25 s steps
        x = synth_ssvep(None, FS, 2.5, seed=1000 + k)
        f = dec.update(clf.scores(x), now=k * 0.25)
        if f is not None:
            fired.append(f)
    assert fired == []


def test_decider_debounce_and_refractory():
    d = Decider(threshold=0.3, margin=0.05, hold=3, refractory_s=3)
    s = np.array([0.6, 0.2, 0.2, 0.1])
    assert [d.update(s, t * 0.25) for t in range(3)] == [None, None, 0]
    # immediately again: needs a new streak and the refractory to pass
    assert [d.update(s, 1 + t * 0.25) for t in range(3)] == [None, None, None]
    # still staring after the cooldown: blocked until the user looks away
    assert [d.update(s, 5 + t * 0.25) for t in range(4)] == [None] * 4
    assert d.update(np.array([0.1, 0.1, 0.1, 0.1]), 6.0) is None  # looked away
    assert [d.update(s, 6.25 + t * 0.25) for t in range(3)] == [None, None, 0]
    # ambiguous scores reset the streak
    d2 = Decider(threshold=0.3, margin=0.1, hold=2)
    assert d2.update(np.array([0.5, 0.45, 0.1, 0.1]), 0) is None
