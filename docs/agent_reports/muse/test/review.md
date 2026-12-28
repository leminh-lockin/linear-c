# Review

`edit_distance(a, b)` returns the Levenshtein distance: the minimum number of single-character insertions, deletions, and substitutions needed to transform `a` into `b`.

Example: `edit_distance("cat", "cut") == 1`. Substituting `u` for `a` transforms `"cat"` into `"cut"` in one operation, and zero operations cannot suffice because the strings differ.

Bug: `cer("", "abc")` crashes with `ZeroDivisionError`, because `cer` divides by `len(ref)` after stripping whitespace, and the stripped reference is empty. The same happens for a whitespace-only reference such as `cer("   ", "x")`.
