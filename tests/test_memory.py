"""Bellek: önbellekteki tablolar paylaşılır, sayfadaki değişiklik asıl tabloyu bozmaz."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ui import common, memory  # noqa: E402


def test_changes_to_shared_table_do_not_reach_the_cache():
    original = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    view = memory.share(original)
    view["yeni"] = 0
    view.loc[0, "a"] = 99.0
    view["b"] = "degisti"
    assert list(original.columns) == ["a", "b"] and original["a"].tolist() == [1.0, 2.0, 3.0]
    assert original["b"].tolist() == ["x", "y", "z"]


def test_loading_twice_reuses_one_table():
    a, _, _ = common.load_processed_data(270)
    first = a["OptiScout_Score"].copy()
    a["OptiScout_Score"] = -1.0
    b, _, _ = common.load_processed_data((270, ()))
    pd.testing.assert_series_equal(b["OptiScout_Score"], first)
    assert common._processed((270, ()))[0] is common._processed((270, ()))[0]


def test_release_never_fails():
    memory.setup()
    memory.release()


def test_cached_objects_that_hold_big_tables_are_bounded():
    """Sınırsız önbellek, her kaydırıcı değeri için yeni tablo biriktirir."""
    src = open(common.__file__, encoding="utf-8").read()
    for name in ("def _processed(", "def _decision_df(", "def cached_value_model("):
        decorator = src[:src.index(name)].rstrip().splitlines()[-1]
        assert decorator.startswith("@st.cache_resource(max_entries="), name
