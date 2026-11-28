"""Coding tasks with HIDDEN tests.

The agents only ever see `spec`. The tests are used after the run to measure whether
the review loop actually produced more correct code than a single agent.
Each task has edge cases that small models tend to miss - that is what the reviewer is for.
"""

TASKS = {
    "parse_duration": {
        "spec": """Write `parse_duration(text: str) -> int` that converts a duration like "1h30m", "2d", "45s"
or "1d2h3m4s" into total seconds. Units: d (86400), h (3600), m (60), s (1).
Units must appear in that order (d, h, m, s), each at most once, each with a positive integer.
Surrounding whitespace is allowed. Raise ValueError for anything else: empty strings, unknown units,
repeated units, wrong order, missing numbers or a bare number without a unit.""",
        "tests": [
            "assert parse_duration('1h30m') == 5400",
            "assert parse_duration('2d') == 172800",
            "assert parse_duration('1d2h3m4s') == 93784",
            "assert parse_duration('  45s ') == 45",
            "expect_raises(ValueError, parse_duration, '')",
            "expect_raises(ValueError, parse_duration, '10')",
            "expect_raises(ValueError, parse_duration, '5x')",
            "expect_raises(ValueError, parse_duration, '1h1h')",
            "expect_raises(ValueError, parse_duration, '30m1h')",
            "expect_raises(ValueError, parse_duration, 'h')",
        ],
    },
    "merge_intervals": {
        "spec": """Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping
intervals. Input may be unsorted. Intervals that touch ([1, 2] and [2, 3]) must be merged.
Return a new list sorted by start; do not modify the input. An empty input returns [].""",
        "tests": [
            "assert merge_intervals([]) == []",
            "assert merge_intervals([[1, 3], [2, 6], [8, 10]]) == [[1, 6], [8, 10]]",
            "assert merge_intervals([[8, 10], [1, 3], [2, 6]]) == [[1, 6], [8, 10]]",
            "assert merge_intervals([[1, 2], [2, 3]]) == [[1, 3]]",
            "assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]",
            "assert merge_intervals([[5, 5]]) == [[5, 5]]",
            "x = [[3, 4], [1, 2]]; merge_intervals(x); assert x == [[3, 4], [1, 2]]",
        ],
    },
    "roman_to_int": {
        "spec": """Write `roman_to_int(s: str) -> int` that converts a Roman numeral (I, V, X, L, C, D, M) between
1 and 3999 to an integer, using standard subtractive notation (IV, IX, XL, XC, CD, CM).
Raise ValueError for invalid numerals, e.g. empty string, lowercase letters, unknown characters,
'IIII', 'VV', 'IC', 'IL', 'XM', 'MMMM'.""",
        "tests": [
            "assert roman_to_int('III') == 3",
            "assert roman_to_int('LVIII') == 58",
            "assert roman_to_int('MCMXCIV') == 1994",
            "assert roman_to_int('MMMCMXCIX') == 3999",
            "expect_raises(ValueError, roman_to_int, '')",
            "expect_raises(ValueError, roman_to_int, 'IIII')",
            "expect_raises(ValueError, roman_to_int, 'VV')",
            "expect_raises(ValueError, roman_to_int, 'IC')",
            "expect_raises(ValueError, roman_to_int, 'MMMM')",
            "expect_raises(ValueError, roman_to_int, 'xiv')",
        ],
    },
    "top_k_frequent": {
        "spec": """Write `top_k_frequent(words: list[str], k: int) -> list[str]` returning the k most frequent words,
most frequent first. Ties are broken alphabetically (a before b). Comparison is case-sensitive.
If k is larger than the number of distinct words, return all of them. Raise ValueError if k < 0.""",
        "tests": [
            "assert top_k_frequent(['a', 'b', 'a', 'c', 'b', 'a'], 2) == ['a', 'b']",
            "assert top_k_frequent(['b', 'a', 'c'], 2) == ['a', 'b']",
            "assert top_k_frequent(['x', 'y', 'x'], 10) == ['x', 'y']",
            "assert top_k_frequent([], 3) == []",
            "assert top_k_frequent(['a', 'A', 'a'], 2) == ['a', 'A']",
            "assert top_k_frequent(['a'], 0) == []",
            "expect_raises(ValueError, top_k_frequent, ['a'], -1)",
        ],
    },
    "flatten": {
        "spec": """Write `flatten(items) -> list` that flattens arbitrarily nested lists and tuples into a flat list,
preserving order. Strings and bytes are atoms and must NOT be split into characters.
Other values (ints, None, dicts...) are kept as they are.""",
        "tests": [
            "assert flatten([1, [2, [3, [4]]], 5]) == [1, 2, 3, 4, 5]",
            "assert flatten([]) == []",
            "assert flatten([[], [[]]]) == []",
            "assert flatten(['ab', ['cd', ('e', 'f')]]) == ['ab', 'cd', 'e', 'f']",
            "assert flatten((1, (2, 3))) == [1, 2, 3]",
            "assert flatten([None, {'k': 1}, b'xy']) == [None, {'k': 1}, b'xy']",
        ],
    },
}
