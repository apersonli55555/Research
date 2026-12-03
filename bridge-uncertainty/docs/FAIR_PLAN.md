# Science fair plan (GARSEF 2027)

> **Update, 3 December 2026:** the owner is probably not entering the fair. At the owner's request, the AI assistant completed the minimum-detectable-shift experiment (step 4) as a test run; see `results/student_min_detectable_shift.md`. If you do enter later, the fair would treat that experiment as AI work, and it must be disclosed as such.

This replaces `NEXT_STEPS.md` until the fair is over. One goal: enter the bridge project at GARSEF with one experiment that is clearly yours, and be able to defend every number on the board.

**Time budget: about 15–20 hours in total, December 2026 to February 2027.** Schoolwork comes first. If school gets heavy, cut from this project before anything else.

This file is a checklist, not your research plan. The research plan, abstract and board must be written by you (see the rules below).

## Dates

| Date | What | Confirmed? |
|---|---|---|
| February 2027 | GARSEF | Month confirmed (UT Austin news article). Exact day not yet found. |
| Around 18–19 Feb | Fair days | **Estimate**, from the 2026 fair (18–19 Feb 2026). |
| Around late January | Project submission deadline | **Estimate**, from 2025 (23 Jan 2025). |
| Possibly December | Your school's internal deadline | **Unknown.** Schools often set an earlier date. Ask this week. |
| January 2026 to May 2027 | Window for research the fair will judge | Confirmed, ISEF 2026–27 rules |

Write the real dates at the top of your notebook as soon as you have them.

## Rules that apply (ISEF 2026–27, which GARSEF follows)

From the Society for Science's "Rules for All Projects" page (read 3 December 2026):

- "Artificial Intelligence (AI) may be used as a project resource but must be cited and given proper acknowledgment."
- "A student is expected to do independent work and all materials presented must be in the researcher's own words."
- "A student may not use generative AI to write the research plan, abstract, poster or to create citations."
- "the inappropriate use of AI are prohibited and grounds for the project to fail to qualify."
- The research plan "should be completed before experimentation."
- Every project needs these forms: Checklist for Adult Sponsor (1), Student Checklist (1A), Research Plan, Approval Form (1B), and Student Support Disclosure Form (2A).

Regional fairs can add stricter AI rules. Some fairs ask for a log of your AI prompts and responses. **Check GARSEF's own rules**, and keep your AI chat history in case you need it.

### What this means for this project
- An AI assistant produced most of the existing code, results and documents. Say so plainly on Form 2A and to judges. Judges will be scoring **your** part: the minimum-detectable-shift experiment, and how well you understand the whole project.
- Do **not** copy AI-written text onto the board, into the abstract or into the research plan. That includes `manuscript_draft.md`, `one_page_summary`, `isef_board_outline.md` and `STUDY_GUIDE.md`. Use them to learn, then write your own.
- Write the research plan for your experiment **before** you run it, and get your Adult Sponsor's signature first.

## Steps

### 1. This week (about 1 hour)
- [ ] Ask your science teacher to be your Adult Sponsor.
- [ ] Ask them for the school's fair deadline and how GARSEF registration works (which website, which forms).
- [ ] Write the dates in your notebook.

### 2. Before you run anything (about 2 hours)
- [ ] In your own words, write the research plan for the minimum-detectable-shift experiment: rationale, question and hypothesis, data, procedure, risk and safety (none: it uses public data only), data analysis, bibliography. Find and check every citation yourself.
- [ ] Get Forms 1, 1A and the plan signed.

### 3. December: learn the project (3–4 hours)
- [ ] Read `STUDY_GUIDE.md` and do its self-quiz with the answers covered.
- [ ] Install the project on your own laptop and run `python -m pytest -q`.
- [ ] Practise explaining out loud, without notes: what conformal prediction promises, why coverage drops on hot days for most models, and why every model fails on cold days.

### 4. Winter break: your experiment (4–6 hours)
- [ ] Open `scripts/student_min_detectable_shift.py` and complete TODO 1 and TODO 2. Start with mode 6 and the two models already listed.
- [ ] Then TODO 3 (more modes and models), TODO 4 (the figure) and TODO 5 (your conclusions, in your notebook).
- [ ] Write down every bug you hit and how you fixed it. Judges like hearing this.

### 5. January: abstract, board and practice (4–5 hours)
- [ ] Write the abstract and board text yourself.
- [ ] Fill in Form 2A with an honest account of what the AI did and what you did.
- [ ] Practise a 2-minute pitch out loud 10 times, then do a mock judging session with a teacher.

## Shelved until after the fair
The Z24 bridge, the LUMO data, the NHSJS paper and other journals, the PINN variant, the cross-season cold prior, and new professor emails. If a professor replies to an earlier email, answer them (see `OUTREACH_LOG.md`), but don't start new outreach.

## Checked on 3 December 2026
In a clean environment, the 8 tests pass, the KW51 data downloads, and `student_min_detectable_shift.py` runs until it stops at TODO 1, as intended. Nothing else in the experiment has been filled in.
