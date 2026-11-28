"""Reference solutions - used ONLY by the grader to judge the agents (never sent to any model).

They answer: was a tester-written test actually correct? Was the arbiter right?
All 40 hidden tests of exercise 1 pass against these.
"""

REFS = {
"parse_duration": r'''
import re
def parse_duration(text):
    if not isinstance(text, str): raise ValueError("not a string")
    m = re.fullmatch(r"(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text.strip())
    if not text.strip() or not m or not any(m.groups()): raise ValueError("bad duration")
    vals = [int(g) if g else 0 for g in m.groups()]
    if any(g is not None and int(g) <= 0 for g in m.groups()): raise ValueError("non-positive")
    return vals[0]*86400 + vals[1]*3600 + vals[2]*60 + vals[3]
''',
"merge_intervals": r'''
def merge_intervals(intervals):
    out = []
    for s, e in sorted([list(i) for i in intervals]):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
''',
"roman_to_int": r'''
import re
def roman_to_int(s):
    if not s or not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s): raise ValueError(s)
    v = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}; t = 0
    for i, c in enumerate(s):
        t += -v[c] if i + 1 < len(s) and v[c] < v[s[i+1]] else v[c]
    return t
''',
"top_k_frequent": r'''
from collections import Counter
def top_k_frequent(words, k):
    if k < 0: raise ValueError(k)
    return [w for w, _ in sorted(Counter(words).items(), key=lambda x: (-x[1], x[0]))[:k]]
''',
"flatten": r'''
def flatten(items):
    out = []
    for x in items:
        if isinstance(x, (list, tuple)): out.extend(flatten(x))
        else: out.append(x)
    return out
''',
}
