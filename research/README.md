# Research folder: index

**Main result.** Two players hold energy that they spend on attacks and on counters. All costs, the number of counters a player may use in a row and the energy cap are parameters, and the two players may differ. With large stocks, optimal win probability follows an explicit law set by the costs and by the limits on counters (Theorem L in `COUNTER_LIMITS.md`). Energy caps do not enter it. Without a limit on counters it has a closed formula (Theorem 2). If counters are also free and attack costs are equal, it is the energy share n/(n+m).

**Status in one line.** Both theorems have complete written proofs, but only AI reviewers have checked them. The frozen test of the general law did not end cleanly (see `limit_test/` below). The formula n/(n+m) is not new. Nothing here is ready to submit.

**No number is special.** A limit of 4 counters in a row and an energy cap of 8 were settings of one example rule. The author has decided that both are parameters. Any number, or none, is allowed, and the default of the code is none.

## What each file is

| File or folder | What it is | Status |
|---|---|---|
| `paper/manuscript.md`, `.html` | The article. The general law is its main theorem. Appendix A proves the case without a limit on counters, Appendix B the general law | Draft. Revised after three AI referee reports, then rewritten for general limits. Two AI referees read the rewritten version and asked for minor fixes. The fixes have been made, but not read again. No human referee |
| `paper/figures/`, `make_figures.py`, `build.py` | Figures and the web page builder | The article uses `fig1`, then `limit_test/fig_limits.svg` (as Figure 2), `fig3` (as Figure 3) and `fig2` (as Figure 4). `fig4` is no longer used |
| `REVIEW.md` | Review of the original notebook and code | Done. The author has settled its three open questions. It still lists numbers without a script |
| `COUNTER_LIMITS.md`, `limits_check/` | The general law for any limits on counters (Theorem L), the effect of energy caps, and rules with a memory | Proofs audited by AI three times. No gap was found in Theorem L. A false conjecture and several overstatements elsewhere in the file were corrected. Its Section 12 records the audits. No human check |
| `PROOFS.md` | The game without a limit on counters: Theorems 1 to 7, Propositions 3′ (any limits) and 8 | Audited by AI, no gap found. Proposition 3′ was made more general later; that version has been checked only in part. No human check |
| `MECHANISM.md`, `mechanism/` | When the weaker attack is needed; first results on limits on countering | Main proofs audited by AI. Later additions not audited. One formula is still a conjecture. Law KL, a conjecture there at first, is now Theorem L of `COUNTER_LIMITS.md` |
| `GENERAL_THEOREM.md`, `universality/` | A limit theorem for finite rule tables | Audited by AI, then repaired. The repairs are not audited. No literature search was made |
| `PREREGISTRATION.md` | Claim, settings and pass rule of the first test (no limit on counters) | **Frozen. Never edit.** Its date rests on file times only |
| `law_test/` | The first frozen test and later runs | Verdict: supported. The error fell at both doublings in 40 of 40 settings (38 distinct games). The rule detects gross errors only, and its priority rests on file times |
| `PREREGISTRATION_LIMITS.md` | Claim, settings and pass rule of the second test (limits on counters) | **Frozen. Never edit.** Committed before any run (`0e4f012`), by the local clock |
| `limit_test/` | The second frozen test and later runs. Start with `RESULTS.md` | **Both conditions of its rule were met.** Support: the error fell at both doublings in 24 of 24 settings, median ratio 0.529. Falsification: one setting had the ratio 0.921, where 0.9 was the limit. The rule does not say which one wins. None of three wrong laws met the support condition. Do not cite this test as "supported" alone |
| `proofs_check/` | Computer checks of `PROOFS.md` | No violation found. These checks are not proofs |
| `audit/` | Evidence for `REVIEW.md` | One script and its stored output |

## How to rerun

Use Python 3.12, `pip install -r requirements.txt` and a C compiler (`cc`). Set `OMP_NUM_THREADS=1`. The scripts overwrite their stored outputs, so **work in a copy** of the repository and compare. Start each block from the repository root.

```
# first frozen test: about 1 minute, 3 processes
cd research/law_test && cc -O2 -shared -fPIC -o solve.so solve.c -lm && python run.py && python decide.py
# larger stocks, not part of the frozen test: about 2 minutes
python run.py 480

# second frozen test, with limits on counters, and the later stocks: about 4 minutes, 1 process
cd research/limit_test && cc -O3 -march=native -shared -fPIC -o solve.so solve.c -lm
python run.py 40 0 1; python run.py 80 0 1; for i in 0 1 2; do python run.py 160 $i 3; python run.py 320 $i 3; done
python run_more.py && python decide.py

# checks of the general law: all commands are in COUNTER_LIMITS.md, Section 11
cd research/limits_check && python check_lemmas.py && python check_rho.py && python check_stated.py log 201 60   # 60 is the running time in seconds

# checks of the proofs: seconds each; all commands are in PROOFS.md, Section 9
cd research/proofs_check && python check_c1.py 160 && python solve.py equal && python check_c2.py 21 150 200 low && python check_prop3.py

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

In `law_test/`, expect differences in the last digits of `results.csv`, `supplement_480.csv` and `decision.csv` (below 1e-12). The column `seconds` changes with every run. The number of states that `check_stated.py` reports depends on the speed of the machine.

**Known gaps.** `law_test/compare.py` and `mechanism/check_solver.py` contain an absolute path from this machine. The solved states in `law_test/states/` (34 MB) and `limit_test/states/` are ignored by git on purpose, and `run.py` in each folder makes them again. Several AI reviewers used their own solvers, which are not stored here. The scripts for some later numbers in `COUNTER_LIMITS.md` are not stored either (its Section 12 lists them).

## What a human must do before submission

**Checks that block submission**

1. Have a mathematician check Appendices A and B of the article, then the proof of the condition in Section 5 (`MECHANISM.md`, Sections 3 to 7).
2. Get and read Fox and Kimeldorf (1969, 1970), Kimeldorf and Lang (1977, 1978) and Karlin (1959), and look at Trybuła's papers on noisy duels. They may already contain a large-stock share law. Until then write only "we are not aware of".
3. Read or drop every source marked B or C in the reference list. Then remove the letters. Check the last page of Milnor and Shapley (45 or 46), and compare the 2016 Cubel and Sánchez-Pagés article with the working paper that was read.

**Decisions**

4. Decide whether Appendix C stays, becomes a separate paper, or goes. If it stays, search the literature on it and read Mills (1956) and Attia et al. (2025).
5. Decide whether the second frozen test should be followed by a new one. It would need new settings and a rule whose conditions exclude each other. (The limit on defences, the energy cap and the old notebook are settled; see `REVIEW.md`.)
6. Choose a venue. The AI referee who assessed this advised against submission in the present state. After items 1 and 2, the referee saw a shortened version as possible for a specialised game theory journal, with a preprint first.

**Paperwork**

7. The first round of this work is committed on the branch `research/energy-share-law`. Commit the later changes as well, archive everything with a permanent identifier, and put the address into Section 11 of the article. The commits do not prove that the rule of the first test came first. For the second test the rule was committed before the runs, but the commit times come from the local clock.
8. Get every human author's agreement to be listed. Declare funding and competing interests. Confirm the statements on contributions and on the use of AI. Check the journal's rule on AI authors, because many do not accept Claude as an author. Keep the note about AI-only checking on the first page until item 1 is done.
9. Turn `PROOFS.md`, `COUNTER_LIMITS.md` and `MECHANISM.md` into a formal supplement, and add a script for the numbers that `REVIEW.md` lists as not reproducible.
10. Before any study with people: ethics approval, a justified sample size and public registration.
