"""Extend the same predeclared network settings to the remaining four folds."""

from neural import run, SEEDS

if __name__ == "__main__":
    for seed in SEEDS:
        for group in (1, 2, 3, 4):
            run("fold" + str(group), ["G", "H", "V", "M"], [seed])
