# 00 — Philosophy

The two things this lab's code optimizes for, in priority order. Every style rule below derives from one of these.

## 1. Code is read by a stranger in three years

That stranger is sometimes a future student, sometimes a reviewer, sometimes you. They know the science but not this codebase. They have an hour to figure out what the code does and whether to trust it.

This priority drives most of the soft rules: descriptive names, explicit types, comments that explain *why* not *what*, functions that fit in a screen, one thing per function, no clever one-liners.

*Why:* a research lab turns over every few years. Code that only its author understands stops existing the day its author leaves. Anything you can't hand off, you'll have to maintain forever.

## 2. The scientific story is in the names and the types

A reader should be able to read `glm(design, bold)` and understand that this fits a general linear model with a design matrix and BOLD time series — without opening the function body. Names that say what they mean and types that say what they hold collapse a lot of cognitive load.

*Why:* in scientific code the variables *are* the science. `x` and `y` are abstract; `contrast` and `firing_rate` are arguments about the world. The choice between them is the difference between code that documents the science and code that hides it.

## What this lab does NOT optimize for

- **Performance.** Until measured. Premature optimization in research code is overwhelmingly a net negative; the same loop runs three times in a paper's lifetime and the speedup saves no human time.
- **Cleverness.** No metaclasses, no monkey-patches, no "but actually this is more Pythonic" rewrites of clear code. Boring code is good code.
- **Abstraction.** A function used twice may be worth extracting; a function used once is almost never worth abstracting. We are not building a framework.
- **Test coverage as a number.** See `lab-conventions/04-testing.md` — coverage on `src/` library code is expected; coverage on one-off scripts is wasted work.

## The taste test

Before merging code, ask: would a careful reader of a paper based on this code, who decided to look under the hood, come away thinking the analysis was done carefully? If yes, ship. If they'd come away with reduced confidence in the result, fix the code first.

This is not about beauty. It's about the implicit promise scientific code makes to its readers.
