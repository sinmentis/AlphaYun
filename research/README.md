# Research folder: index

**Main result.** Two players hold energy that they spend on attacks and on counters. With large stocks, optimal win probability follows an explicit curve set by the costs (Theorem 2). If counters are free and attack costs are equal, it is the energy share n/(n+m).

**Status in one line.** The theorem has a complete written proof, but only AI reviewers have checked it. The formula n/(n+m) is not new. Nothing here is committed or ready to submit.

## What each file is

| File or folder | What it is | Status |
|---|---|---|
| `paper/manuscript.md`, `.html` | The article. Appendix A has the full proofs of Theorems 2 and 3 | Draft, revised after three AI referee reports. The revision itself has not been refereed |
| `paper/figures/`, `make_figures.py`, `build.py` | Figures and the web page builder | The article uses `fig1`, then `fig3` (as Figure 2) and `fig2` (as Figure 3). `fig4` is no longer used |
| `REVIEW.md` | Review of the original notebook and code | Done. It leaves three decisions to the author and lists numbers without a script |
| `PROOFS.md` | Theorems 1 to 7, Propositions 3′ and 8 | Audited by AI, no gap found. No human check |
| `MECHANISM.md`, `mechanism/` | When the weaker attack is needed; limits on countering | Main proofs audited by AI. Later additions not audited. Two formulas are conjectures |
| `GENERAL_THEOREM.md`, `universality/` | A limit theorem for finite rule tables | Audited by AI, then repaired. The repairs are not audited. No literature search was made |
| `PREREGISTRATION.md` | Claim, settings and pass rule of the numerical test | **Frozen. Never edit.** Its date rests on file times only |
| `law_test/` | The frozen test and later runs | Verdict: supported. The error fell at both doublings in 40 of 40 settings (38 distinct games). The rule detects gross errors only, and its priority rests on file times |
| `proofs_check/` | Computer checks of `PROOFS.md` | No violation found. These checks are not proofs |
| `audit/` | Evidence for `REVIEW.md` | One script and its stored output |

## How to rerun

Use Python 3.12, `pip install -r requirements.txt` and a C compiler (`cc`). Set `OMP_NUM_THREADS=1`. The scripts overwrite their stored outputs, so **work in a copy** of the repository and compare. Start each block from the repository root.

```
# frozen test: about 1 minute, 3 processes
cd research/law_test && cc -O2 -shared -fPIC -o solve.so solve.c -lm && python run.py && python decide.py
# larger stocks, not part of the frozen test: about 2 minutes
python run.py 480

# checks of the proofs: seconds each; all commands are in PROOFS.md, Section 9
cd research/proofs_check && python check_c1.py 160 && python solve.py equal && python check_c2.py 21 150 200 low

# weaker attack: score the stored grid; all files are listed in MECHANISM.md, Section 11
cd research/mechanism && cc -O2 -shared -fPIC -o libmech.dylib mech.c -lm && python score.py

# general theorem: predictions and hash check; all commands are in GENERAL_THEOREM.md, Section 10
cd research/universality && sh build.sh && python predict.py det && python predict.py rand && shasum -c FROZEN.sha

# review evidence (needs the git history), tests, figures, web page
python research/audit/reproduce_audit.py
python -m pytest tests
python research/paper/make_figures.py
pip install markdown latex2mathml && python research/paper/build.py
```

Expect differences in the last digits (below 1e-14) in `results.csv` and `decision.csv`.

**Known gaps.** `law_test/compare.py` and `mechanism/check_solver.py` contain an absolute path from this machine. The root `.gitignore` excludes `*.log`, so the 26 log files in `mechanism/` will not be committed unless they are added with `git add -f`. The solved states in `law_test/states/` (34 MB) are ignored on purpose, and `run.py` makes them again. Several AI reviewers used their own solvers, which are not stored here.

## What a human must do before submission

**Checks that block submission**

1. Have a mathematician check Appendix A of the article, then the proof of the condition in Section 5 (`MECHANISM.md`, Sections 3 to 7).
2. Get and read Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978) and Karlin (1959), and look at Trybuła's papers on noisy duels. They may already contain a large-stock share law. Until then write only "we are not aware of".
3. Read or drop every source marked B or C in the reference list. Then remove the letters. Check the last page of Milnor and Shapley (45 or 46), and compare the 2016 Cubel and Sánchez-Pagés article with the working paper that was read.

**Decisions**

4. Decide whether Appendix B stays, becomes a separate paper, or goes. If it stays, search the literature on it and read Mills (1956) and Attia et al. (2025).
5. Settle the three questions at the end of `REVIEW.md`: the limit on defences, the energy cap, and the old notebook.
6. Choose a venue. The AI referee who assessed this advised against submission in the present state. After items 1 and 2, the referee saw a shortened version as possible for a specialised game theory journal, with a preprint first.

**Paperwork**

7. Commit the research files, archive them with a permanent identifier, and put the address into Section 11 of the article. Committing now does not prove that the test rule came first.
8. Fill in authors, affiliations, contributions, funding and competing interests. Confirm the statement on the use of AI, and keep the note about AI-only checking on the first page until item 1 is done.
9. Turn `PROOFS.md` and `MECHANISM.md` into a formal supplement, and add a script for the numbers that `REVIEW.md` lists as not reproducible.
10. Before any study with people: ethics approval, a justified sample size and public registration.
