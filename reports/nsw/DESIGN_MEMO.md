# NSW benchmark: design memo

**Status.** Claude's first draft, 2026-12-06. It covers items 1 to 3 of spec §7.1: the causal diagram, the threat table and the derivations D1 to D6. It adds the A6 note under D3 and the sensitivity derivation. Items 4 and 5 belong to Lowell, and their sections hold prompts only. Task 10 of the plan adds the draft scenario forms and the A5 prior candidates. Lowell reviews the memo at Checkpoints L2 and L3, his review points in the plan.

**Sources.** `specs/nsw-benchmark-spec.md` (version 1) is the source of truth. The memo cites its sections (§) instead of restating them. It builds on `reports/nsw/causal-design.md` and on `reports/nsw/DATA_AUDIT.md`, called "the audit" below. It uses covariate results only. No outcome column was read for it, and it quotes no published 1978-earnings figure.

**Q2 decision.** Lowell chose `default` at Checkpoint L1 (the audit's last line). So `CONFIG` in `src/nsw_causal/design.py` is `config_for('default')`:

- `phi_terms`: the 14 terms of spec §7.2 (§1.4 below).
- `phi_d_terms`, A6's basis $\phi_D$: `phi_terms` without `re75`, `re75_2` and `u75`.
- `bart_covariates`: `age, educ, black, hisp, married, nodegree, re74, re75, u74, u75`.
- Placebo: outcome `re75`, on a region $R_P$ built from `bart_covariates` without `re75` and `u75`.
- A6 and simulation scenario (g): enabled.
- Sensitivity calibration terms: `re75, re75_2, u75`.

**Labels.** The memo uses the audit's labels. A fact carried from the audit keeps the audit's label.

- *closed form*: follows exactly from a definition, or from a derivation in this memo.
- *estimate*: computed from the data files (covariates only), or printed in a paper.
- *assumption*: a claim that no data or primary text settles. Every arrow of the diagram is one.
- *confirmed*: read in a primary text during the audit. The audit gives the page.
- *confirm*: from a secondary source, a tool summary or memory. Checking it is still open.
- *simulated truth*: not used before gate G2.

**Notation.**

- $S = 1$ for a man in the NSW sample: the 445 men of the Dehejia–Wahba (DW) subsample, 185 treated and 260 controls (*estimate*s, audit Q1). $S = 0$ for a comparison man, from CPS-SSA-1 or, in the replication, PSID-1.
- $A = 1$ for assignment to the NSW treatment arm. Comparison men have $A = 0$.
- $X$ for the recorded pre-program covariates, and $\phi(X)$ for the basis (§7.2).
- $Y$ for recorded 1978 earnings. $Y(1)$ and $Y(0)$ are its potential values with and without assignment.
- $R$ for the retained region (§7.2). $\nu_R = E[Y(0) \mid S = 1, X \in R]$ is the NSW men's untreated mean on $R$.
- $\mu_0(x) = E[Y \mid X = x, S = 0]$, the comparison men's regression of earnings on covariates.
- $e(x) = P(S = 1 \mid X = x)$, the membership probability, and $o(x) = e(x)/\{1 - e(x)\}$, the membership odds.
- $F_1$ and $F_0$ for the covariate laws of NSW men and of comparison men on $R$. $E_1$ and $E_0$ are expectations over these two groups.
- Arms (§7.4): A0, unweighted comparison mean. A1, linear standardization. A2, odds weighting. A3, calibration weighting. A4, augmented weighting. A5, posterior standardization. A6, conditional difference-in-differences (DiD). A0 to A5 are the levels arms.
- ATT: the average effect on the treated men.
- $\hat b$: an arm's estimate minus the experimental benchmark (D3). **Sign convention:** $b > 0$ means the arm's ATT estimate sits above the benchmark. Equivalently, the arm's reconstructed control mean sits below the experimental control mean. A mechanism can move either side of that gap.

## 1. Causal diagram

### 1.1 Graph

The graph extends the draft in `causal-design.md` §3. It adds M, the assignment month. It splits the comparison-sample rule into its CPS and PSID forms. It keeps DW's rule K and the observation node O on the NSW side. Solid arrows are claimed. Dashed arrows are disputed or unknown. Every arrow is an *assumption*. Time runs left to right: D, U, L and H before 1976, then S, M, K and the comparison-sample rules, then A, then 1978.

```mermaid
flowchart LR
  D["D: demographics at baseline<br/>age, education, Black, Hispanic,<br/>married, nodegree"]
  U["U: unmeasured eligibility traits<br/>target group, motivation, health"]
  L["L: local labor market"]
  H["H: true earnings history<br/>1974 and 1975"]
  S["S: in the NSW sample<br/>applied, screened eligible,<br/>assigned Jan 1976 to Jul 1977"]
  M["M: assignment month<br/>NSW men only, not in the files"]
  Hm["H*: recorded RE74, RE75, u74, u75<br/>clock and source depend on S and M"]
  K["K: DW subsample rule<br/>kept if assigned Jan to Apr 1976<br/>or if RE74 = 0"]
  CC["C_CPS: CPS-SSA-1 rule<br/>in labor force in March 1976,<br/>1975 income caps, age 55 or under"]
  CP["C_PSID: PSID-1 rule<br/>male head in panel 1975 to 1978,<br/>under 55, not retired in 1975"]
  A["A: assigned to NSW<br/>lottery within S = 1"]
  Y["Y: true 1978 earnings"]
  Ym["Y*: recorded 1978 earnings<br/>NSW interviews, CPS Social Security<br/>records with a ceiling, PSID survey"]
  Obs["O: 1978 earnings observed<br/>NSW men only"]

  D --> H
  U --> H
  L --> H
  D --> S
  U --> S
  L --> S
  H --> S
  D --> Y
  U --> Y
  L --> Y
  H --> Y
  U -.-> M
  L -.-> M
  M -.-> Y
  S --> A
  A --> Y
  H --> Hm
  S --> Hm
  M --> Hm
  S --> K
  M --> K
  Hm --> K
  D --> CC
  H --> CC
  U -.-> CC
  L -.-> CC
  D --> CP
  H -.-> CP
  U -.-> CP
  L -.-> CP
  Y -.-> CP
  Y --> Ym
  S --> Ym
  M -.-> Ym
  M --> Obs
  A -.-> Obs
  Y -.-> Obs
  U -.-> Obs
```

How to read it:

- The graph covers one comparison sample at a time. In the CPS-SSA-1 analysis, $S = 0$ means $C_{\text{CPS}} = 1$. In the PSID-1 analysis, it means $C_{\text{PSID}} = 1$.
- NSW men enter the analysis only with $K = 1$ and $O = 1$. So the analysis conditions on both by sampling, and on the comparison rule too.
- H is true earnings history. H\* is what the files record. The two differ by source and, for NSW men, by assignment month (audit Q2).
- M can move 1978 earnings: time since a pre-program dip, and the calendar timing of the program, differ by assignment month. The arrow is dashed because its size is unknown.
- M can also move recorded 1978 earnings. LaLonde placed each NSW man's follow-up earnings in calendar years from his recovered baseline month (*confirmed*, audit Q2). An error in that month shifts Y\*. The arrow is dashed for the same reason.
- Interference between men cannot be drawn on a graph of one man. Threat row 9 covers it.

### 1.2 Missing arrows

One rule covers most absent arrows: no arrow runs from a later node to an earlier one. $C_{\text{PSID}}$ is settled only in 1978, so $Y \to C_{\text{PSID}}$ keeps the rule. The table gives the substantive exclusions.

| Missing arrow | Claim behind it | Status |
|---|---|---|
| D, U, L, H, H\*, M, K → A | Within the NSW sample, a lottery set A. Nothing about a man, his site or his assignment month moved his odds of the treatment arm. | *assumption* that the lottery ran as designed. Assignment month is balanced: means 18.49 and 17.86 months, z ≈ 1.25 (*estimate*s, audit Q4). Joint balance fails at p = 0.033 (*estimate*), mostly through `nodegree` (threat row 14) |
| A → H, A → H\* | RE74 and RE75 end before each man's own assignment month, under every reading of their clock. So assignment cannot change them. | Windows *confirmed* (audit Q2). No anticipation of a lottery not yet held: *assumption* |
| A → K | DW's rule uses only M and recorded RE74, both fixed before assignment. It applies the same way in both arms. | Rule *confirmed* (Smith and Todd 2005, S323, audit Q2). Arm-blind use: *assumption* (audit Q4) |
| S → Y, except through A | Losing the NSW lottery does not by itself change 1978 earnings. Then the controls' "no NSW" and the comparison men's "no NSW" give the same 1978 earnings to men alike in D, H, U and L (§1.3). This is part of D1's exchangeability. The rest is that U and L act on Y mostly through H (§1.4). | *assumption*. Threat row 8 |
| A, S → $C_{\text{CPS}}$, $C_{\text{PSID}}$ | The comparison samples are national surveys drawn without reference to NSW. Applying to NSW did not change a man's chance of being in them. | *assumption* |
| $C_{\text{CPS}}$, $C_{\text{PSID}}$ → Y | Being in a survey sample does not change a man's earnings. | *assumption* |
| A → Y\* | Both arms answered the same follow-up interviews, so assignment does not change how 1978 earnings are recorded. Response rates differ by arm, but that is observation O, not recording (threat row 13). | *assumption* |
| U, L → H\* and U, L → Y\* | Recording error depends on true earnings, the source and the clock. It does not depend on the man's traits or his local market. | *assumption* |
| D → H\* and D → Y\* | Recall and recording error do not vary with age, schooling, race, ethnicity or marital status, given true earnings, the source and the clock. | *assumption* |
| H → Y\* | Recorded 1978 earnings depend on past earnings only through true 1978 earnings. No source fills or edits 1978 earnings from a man's history. | *assumption* |
| H\* → Y | A record does not cause earnings. H\* matters for adjustment only as a proxy for H. | *assumption* |

The graph draws only the arrows into M and O that bear on a threat. Others, such as D → M, are not claimed absent. M is not recorded and O is a sampling rule, so neither changes the adjustment set (*assumption*).

### 1.3 What "no NSW" means

Spec §6.1 asks the memo to say what "no NSW" means for each group.

- **Experimental controls.** They applied, were screened eligible, and lost the lottery. "No NSW" means they were refused the offer. They could still look for other work or programs (*assumption*: the files record no other services).
- **CPS-SSA-1 men.** They never applied. "No NSW" is the path they actually took from 1976 to 1978, starting in the labor force in March 1976, with whatever work, training or public programs they found (*assumption*, no service data).
- **PSID-1 men.** They never applied. "No NSW" is their actual path as male household heads who stayed in the panel to 1978 (*assumption*, no service data).

D1 treats these three conditions as one potential outcome $Y(0)$. That holds only if the three give the same mean 1978 earnings to men alike on the graph's other parents of Y (*assumption*, threat row 8). The benchmark scores NSW against the first condition. Each comparison arm scores it against the second or the third. So a gap $b$ can come from the versions of "no NSW" as well as from confounding.

### 1.4 Adjustment set

**The set.** Under `CONFIG.phi_terms`, $\phi(X)$ holds an intercept and 14 terms: `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2, re75_2, u74, u75`. Earnings enter in \$1,000s (§7.2). In the graph, that is D and H\*. The squared terms add functional form, not new variables.

**By structure.** The back-door paths from S to Y run through D, H, U and L.

- Conditioning on D blocks S ← D → Y.
- H is not recorded. Conditioning on H\* blocks S ← H → Y only as far as H\* pins down H. It also opens S → H\* ← H → Y, because H\* is a collider: its recording rule depends on S and M. These two effects together are D1's measurement condition.
- The paths through U and L stay open, except where they run through H. So the adjustment works only if U and L act on 1978 earnings mostly through earnings history. That is the bet the benchmark scores (`causal-design.md` §3). No data in the files can test it (*assumption*).
- The comparison-sample rules, K and O are fixed by sampling. No choice of covariates undoes them (threat rows 10 to 13).

**By timing.** Every term is fixed before each man's own assignment. D is recorded at baseline. RE74 and RE75 end before each man's assignment month (*confirmed*, audit Q2). So no term is a descendant of A, and none is a mediator or a post-treatment collider. In the terms of Cinelli, Forney and Pearl (2024), they are good controls (*assumption*, resting on the graph). No recorded pre-program variable is left out. Site, target group and assignment month are not in the public files (*confirmed*, audit Q2).

**A6's basis $\phi_D$.** `CONFIG.phi_d_terms` drops `re75`, `re75_2` and `u75`. If RE75 stayed in the conditioning set, A6 would not be a second design. With RE75 a function of X,

$$
E[\Delta Y(0) \mid X, S = 1] - E[\Delta Y(0) \mid X, S = 0] = E[Y(0) \mid X, S = 1] - E[Y(0) \mid X, S = 0],
$$

because RE75 comes out of each conditional mean (linearity of conditional expectation). A6's assumption would then be D1's (*closed form*).

**The placebo's basis.** RE75 is the placebo outcome, and spec §7.2 names $R_P$ but not the placebo's basis. Two of the RE75 terms must leave it, and one is a choice.

- `re75` must leave. A1 and A3 balance $\phi$ exactly (D4), so the placebo contrast would be zero by construction (*closed form*).
- `re75_2` must leave. Earnings are never negative (*estimate*, audit Q1), so `re75_2` determines RE75. Conditioning on it would make (EP) of D6 hold trivially, and the placebo would test nothing (*closed form*).
- `u75` is a choice. It does not determine RE75, but it is a function of the placebo outcome, so keeping it conditions the placebo on part of its own outcome. Dropping it matches $R_P$'s BART covariates, which leave out `u75` (§7.2).

This draft uses $\phi$ without all three terms, the same terms as $\phi_D$. Lowell confirmed the `u75` choice at L2 (section 4).

### 1.5 The `re74_post` case

Task 8's `config_for` has a third case, `re74_post`, for RE74 found to include months after a man's assignment. In that case `phi_terms` keeps RE74, because the spec's checkpoint rule (§6.4) drops only the placebo then. But RE74 would then be partly a descendant of A, which makes it a bad control. Conditioning on it would block part of the effect and open paths such as A → RE74 ← U → Y (Cinelli, Forney and Pearl 2024). RE74 would also enter the BART trimming model, so R would depend on a post-treatment variable.

Under the `default` decision this case is not in force. The audit found that every man's RE74 window ends before his own assignment (*confirmed*, audit Q2). Lowell ruled at Checkpoint L2 that the case is not in force (section 4).

## 2. Threat table

The direction column uses the sign of $b$ (D3). $b > 0$ means the arm's ATT estimate sits above the benchmark. "Unsigned" means the structure does not fix the sign. Each sign is the mechanism's own contribution, read from the graph and the audit. None is a prediction of what an estimate or a simulation will show. Those predictions are Lowell's (section 5).

| # | Mechanism | Bias direction | Design element or check |
|---|---|---|---|
| 1 | **Unmeasured selection into NSW.** U (target group, motivation, health) raises the odds of applying and passing the screen. It also moves 1978 earnings. | Unsigned. If U is mostly disadvantage, comparison men with the same X earn more, so $b < 0$. If U is mostly motivation, $b > 0$ (*assumption* for each). | Not testable in the files. The sensitivity model (after D6) gives Λ\* and, after unblinding, Λ_b. Scenario (e). A6 removes the part of U that acts as a stable level gap. The benchmark scores the rest through $\hat b$ |
| 2 | **Transitory low earnings before entry.** NSW screened on recent unemployment (§5.1). The pages read state the screen for AFDC women and for youth only (audit Q5), so for men it is *confirm*. A man's RE75 can then sit below his usual level and recover by 1978 without the program. | A6: $b > 0$ if the dip is real (*assumption*, the spec's own expectation, §5.1). Levels arms: $b > 0$ from this mechanism alone (*assumption*, Lowell's ruling at L2, 2026-12-06). A man with a low recorded RE75 recovers by 1978, so the levels arms understate his control mean. Spec §5.1 expects the levels arms to be biased downward (*assumption*, the spec's own expectation). That expectation rests on unmeasured disadvantage (row 1), not on the dip. | Scenario (g). A6's pre-trend check, RE75 − RE74 on $R_P$ (§8.2). The placebo (D6). The primary arm's $\hat b$ set beside A6's (§10, "Done means" item 3a) |
| 3 | **Local labor markets.** NSW ran at ten sites (*confirmed*, audit Q5). The comparison samples are national. | Unsigned. If NSW sites' 1978 markets were weaker than the comparison men's at the same X, $b < 0$ (*assumption*). A gap that is stable from 1975 to 1978 cancels in A6. A gap that changes does not. | The files hold no site or region. A6 for stable gaps. Sensitivity model. D6, story 1 |
| 4 | **Earnings recorded differently by source, in the outcome.** NSW earnings come from MDRC interviews that LaLonde converted to calendar years (*confirmed*, audit Q2). CPS-SSA-1 uses Social Security records and PSID-1 a household survey (*confirmed*, audit Q1 and Q3). | Unsigned. A gap $\delta_S$ in mean recorded earnings, given true earnings, enters $b$ one for one (D1, *closed form*). | A6 cancels a gap that is the same in 1975 and 1978 within each source. Even NSW's two years use different instruments: RE75 comes from the baseline interview and 1978 earnings from follow-ups (*confirmed*, audit Q2 and Q5). No other check |
| 5 | **Pre-program earnings on different clocks.** For NSW men, RE74 covers months 13 to 24 before assignment. For comparison men, it is calendar 1974 (*confirmed*, audit Q2). RE75 is calendar 1975 in every source (*confirmed* for NSW, *confirm* for CPS and PSID). Late-1977 assignees have part of 1975 outside their two-year look-back, filled by a rule stated only for women (audit Q2, *assumption* for men). | Unsigned for the levels arms. One recorded value can stand for different calendar months, and for different recency of zero earnings, in the two samples. A6 carries the RE74 mismatch in $\phi_D$. | D1 states the condition. Balance on $\phi$ cannot detect it, because the mismatch sits inside the balanced variables. Sensitivity model |
| 6 | **Social Security ceiling in CPS earnings.** CPS-1 RE74 and RE75 are top-coded at \$25,862.32 and \$25,243.55, with 3,052 and 3,007 men at the cap, about 19% (*estimate*s, audit Q3). CPS-SSA earnings are capped at the Social Security maximum (*confirmed*, LaLonde 1984, audit Q3), so the 1978 column is capped too. Whether the cap binds there is checked at G3 (§6.4). PSID-1 shows no ceiling mass (*estimate*, audit Q3). | Outcome: the cap lowers the recorded earnings of capped comparison men. The effect on a reconstructed control mean is their weight times the earnings cut off. Positive weights give $b > 0$. Negative weights, possible in A1 (D4), give $b < 0$ (*closed form*). Covariates: capped men sit far from NSW men and should carry little weight in R (*assumption*). | Count the capped CPS men in R and their weight share (design stage, §7.2). Scenario (f). The 1978 ceiling check at G3 |
| 7 | **Overlap, structural against chance.** Structural: NSW men whose covariates no comparison man shares, even in the population. Chance: too few comparison men near an NSW man in this sample. | Unsigned. Trimming changes the target to $\tau_R$. That is not a bias while the estimate, the benchmark and $\hat b$ share R (§6.3). Inside R, thin overlap gives extreme weights (A2, A3) or extrapolation through negative weights (A1, D4). | BART posterior rule and second-seed refit (§7.2). Score calibration, the logistic region beside the BART region, and who is dropped. Kish effective sample size, largest weight share and A1's negative weights (§7.2) |
| 8 | **What comparison men received instead.** Three versions of "no NSW" (§1.3). | Unsigned. If turned-away controls found other programs more often than comparison men at the same X, the controls' mean is higher and $b > 0$. If losing the lottery discouraged them, $b < 0$ (*assumption* for each). | None in the files. Stated as a limitation |
| 9 | **Interference.** Treated men in work crews at ten sites may displace other workers, controls included. | If displacement lowers the controls' earnings, the benchmark's control mean is too low for the no-program $Y(0)$, so $\hat b < 0$. It biases $\tau_R$ itself, not only $b$. Likely small, since the crews were small against city labor markets (*assumption*, `causal-design.md` §2). | None. Stated as an assumption |
| 10 | **Attrition from the experimental sample.** LaLonde kept men with at least three quarters of earnings observed in each of 1975 and 1978. He dropped men still in Supported Work in January 1978, a rule that can bind only treated men. Late-entering treated men were less likely to be kept than late-entering controls (*confirmed*, audit Q5). | Unsigned. It can break randomization within the 445, and it shifts the population that $\tau_R$ describes. | Joint balance test (audit Q4, row 14). Audit Q5, documentary only. The regression-adjusted benchmark beside the unadjusted one (§8.2) |
| 11 | **DW's asymmetric sample rule.** Men assigned in January to April 1976 are all kept. Later assignees are kept only with zero RE74. For them, RE74's window overlaps calendar 1975 by 4 to 12 months. Rule *confirmed* (Smith and Todd 2005, S323), overlap *closed form* (audit Q2). | Benchmark: none in expectation, since the rule uses only pre-assignment facts in both arms (*assumption*, audit Q4). It narrows the population that $\tau_R$ describes. A6: $b > 0$, because the rule pulls late assignees' RE75 down and so raises their $\Delta Y$ (*assumption*, audit Q2). Placebo: if the rule binds, it pushes the placebo contrast negative (D6, *assumption*). Levels arms: unsigned. `u74` = 1 mixes cohort and zero earnings on the NSW side only. | D1 (note N1) and D6 state the effect. A6's pre-trend check reduces to RE75 for late assignees (audit Q2). Among men with zero RE74, the shares with zero RE75 are 0.832 and 0.877 for treated men and controls, against 0.617 for CPS-1 and 0.753 for PSID-1 (*estimate*s, audit Q2). The data fit the rule's effect but do not prove it |
| 12 | **Comparison-sample selection.** CPS-SSA-1 keeps men in the labor force in March 1976, with nominal 1975 own income under \$20,000 and household income under \$30,000. PSID-1 keeps male household heads present from 1975 to 1978 and not retired in 1975 (*confirmed*, audit Q1). | Unsigned. If attachment in March 1976, or staying in the PSID panel, tracks U or L, the kept men's $Y(0)$ given X differs from that of all men with that X. If attachment raises $Y(0)$, $b < 0$ (*assumption*). PSID continuity to 1978 selects on a fact from the outcome year. | Sensitivity model. The PSID-1 run (§8.4) applies the frozen design to a sample selected another way. Nothing tests it directly |
| 13 | **Outcome observation.** NSW men without complete 1978 earnings were excluded (*confirmed*, audit Q5). At the 27-month interview, 72% of treated men and 68% of controls completed it (*confirmed*, audit Q5). | Unsigned. If low-earning controls were harder to find, the benchmark's control mean is too high for $\nu_R$, and $\hat b > 0$ (*assumption*). Treated outcomes cancel in $\hat b$ (D3). Selection among treated men still matters through the covariates it leaves. | Audit Q5. The User Guide's 18-month nonresponse study found no large systematic bias (*confirmed* that it says so, audit Q5). The regression-adjusted benchmark (§8.2) |
| 14 | **Arm imbalance within the 445 on `nodegree`.** Treated men 0.708, controls 0.835, z = −3.11. Joint test: T² = 20.47, permutation p = 0.0327 (*estimate*s, audit Q4). DW flag the same gap (*confirmed*, audit Q4). LaLonde's full sample shows it too, 0.73 against 0.81 (*estimate*s, audit Q4). | By chance: no bias, more variance. By an exclusion after assignment (rows 10 and 13): an unsigned bias in the benchmark. In $\hat b$, a chance gap makes $\bar Y_C$ and the arm's estimate target slightly different covariate mixes. That term has mean zero over the lottery (note N3). | The regression-adjusted benchmark beside the unadjusted one (§8.2). Whether it gets a larger role is Lowell's call (audit Q4, section 4). The stratified bootstrap carries a chance gap as variance (§7.4). Balance is checked again inside R at the design stage |
| 15 | **Functional form of $\phi$.** The basis may miss the shape of $\mu_0$ or of the membership odds: mass at zero, curvature, interactions. | Unsigned, and specific to each arm. A1 needs $\mu_0$ linear in $\phi$. A2 needs log-odds linear in $\phi$. A3 and A4 need one of the two (D4, D5). | Balance outside $\phi$ (§7.2). Scenarios (b), (c) and (d). The spread among A1 to A5. Agreement among arms is not evidence for D1 (§7.4) |

Notes on the rows:

- Rows 1 to 13 follow spec §7.1 item 2, in order. Rows 12 and 13 are the two rows that `causal-design.md` §3 adds. The spec already lists them, so each appears once.
- Row 14 is carried from the audit ("Carried into G1", item 1). Row 15 is added here.

## 3. Derivations

Each derivation names the assumption or rule behind every equality. All expectations are on $R$ unless stated, and the condition $X \in R$ is dropped from the notation.

### D1. The untreated mean of NSW men from comparison data

**Assumptions** (*assumption*s):

- (C) Consistency: a man's recorded 1978 earnings equal $Y(a)$ for his assignment $a$, on one recording scale for all sources. Comparison men have $a = 0$.
- (E0) $E[Y(0) \mid X, S = 1] = E[Y(0) \mid X, S = 0]$.
- (P) $e(x) < 1$ wherever NSW men in $R$ have covariates $x$.

**(a) Standardization.**

$$
\begin{aligned}
\nu_R &= E\{E[Y(0) \mid X, S = 1] \mid S = 1\} && \text{iterated expectations}\\
&= E\{E[Y(0) \mid X, S = 0] \mid S = 1\} && \text{(E0)}\\
&= E\{\mu_0(X) \mid S = 1\} = \int \mu_0 \, dF_1 && \text{(C), with (P) so that } \mu_0 \text{ is defined on the NSW support}
\end{aligned}
$$

**(b) Weighting.**

$$
\begin{aligned}
\int \mu_0 \, dF_1 &= \int \mu_0 \, \frac{dF_1}{dF_0} \, dF_0 && \text{(P): } F_1 \text{ has a density with respect to } F_0\\
\frac{dF_1}{dF_0}(x) &= \kappa \, o(x), \quad \kappa = \frac{P(S = 0)}{P(S = 1)} && \text{Bayes' rule}\\
\nu_R &= \frac{E_0[o(X) \, Y]}{E_0[o(X)]} && \text{iterated expectations within } S = 0 \text{, then the identity with } Y \equiv 1 \text{ to remove } \kappa
\end{aligned}
$$

That is A2's normalized odds weighting (*closed form*).

**Halves not needed.**

- Exchangeability: only for $Y(0)$, only in mean, only across $S$ on $R$. Nothing about the effect on comparison men is needed (§6.3).
- Positivity: only $e(x) < 1$ on the NSW support. $e(x) > 0$ is not needed, since comparison men unlike any NSW man get odds near zero.

**What (C) and (E0) ask of the earnings records.**

- *Outcome.* If $E[Y^* \mid Y, X, S] = Y + \delta_S$, the identified quantity is off by $\delta_1 - \delta_0$ (*closed form*). The three sources differ (threat rows 4 and 6).
- *Covariates.* (E0) conditions on recorded X. It can hold for true history and fail for recorded history when the recording rule differs by $S$ (§1.4). NSW RE74 covers months 13 to 24 before assignment, and comparison RE74 is calendar 1974 (*confirmed*, audit Q2). So (E0) needs recorded X to carry the same information about untreated 1978 earnings in both sources.

Note N1 gives what this means on these files.

### D2. The experimental ATE and the observational ATT on R are one parameter

**Assumptions** (*assumption*s):

- (RA) Within the 445 men, $A \perp (Y(0), Y(1), X, M)$. The lottery made it so, provided K and O did not break it (threat rows 10, 11 and 13).
- (BR) $R$ is a set of covariate values. A man's membership depends only on his X, through a rule fit without arm labels.

$$
\begin{aligned}
\text{ATT}_R &= E[Y(1) - Y(0) \mid A = 1, X \in R]\\
&= E[Y(1) - Y(0) \mid A = 1, S = 1, X \in R] && A = 1 \text{ only inside } S = 1\\
&= E[Y(1) - Y(0) \mid S = 1, X \in R] = \tau_R && \text{(RA) and (BR)}
\end{aligned}
$$

The last step holds because $\{X \in R\}$ is an event in X alone. The independence of A from $(Y(0), Y(1), X)$ survives conditioning on such an event (*closed form*).

**Why the rule must be blind to arm labels.** If $R$ used A, the retained treated men and the retained controls would come from different covariate sets, $R_1$ and $R_0$. The benchmark would then compare two populations and estimate no single effect.

**Why the trimming model uses all 445 NSW men.** A fitted BART score depends on the training rows. A fit on the 185 treated men alone would pull each treated man's score toward his own label, while the 260 controls would be scored out of sample. Treated men and controls with the same $x$ would then face different trimming odds, so $R$ would depend on A through the fit. A fit on all 445 uses the NSW rows without their arm labels. Permuting A among NSW men then leaves every score, and $R$, unchanged (*closed form*).

Note N2 gives a consequence for the weights, the test of this claim, and A2's separate weight model.

### D3. The bias estimand

Let $\bar Y_T$ and $\bar Y_C$ be the retained treated and control means on $R$, and $\hat\nu$ an arm's estimate of $\nu_R$ from comparison outcomes and treated covariates.

$$
\begin{aligned}
\hat\tau &= \bar Y_T - \hat\nu, \qquad \hat\tau^{\text{exp}} = \bar Y_T - \bar Y_C && \text{definitions (§7.4, §8.2)}\\
\hat b &= \hat\tau - \hat\tau^{\text{exp}} = \bar Y_C - \hat\nu && \text{the same } \bar Y_T \text{ in both, by the same-population rule (§6.3)}
\end{aligned}
$$

No treated outcome appears in $\hat b$, though treated covariates enter through $\hat\nu$ (*closed form*).

**What it estimates.**

$$
\operatorname{plim} \hat b = E[Y(0) \mid A = 0, S = 1] - \operatorname{plim}\hat\nu = \nu_R - \operatorname{plim}\hat\nu =: b
$$

The first step uses the law of large numbers and (C), the second (RA) and (BR) (*closed form*).

**When it is zero.** $b = 0$ when both sides hold:

- Benchmark side: (C), (RA) and (BR) make $\bar Y_C$ consistent for $\nu_R$.
- Arm side: D1's (C), (E0) and (P) on $R$, plus the arm's model. A1 needs $\mu_0$ linear in $\phi$, A2 needs log-odds linear in $\phi$, and A3 and A4 need one of the two (D4, D5). A0 needs (E0) without covariates.

Note N3 gives an exact result for A1 and A3.

**Consequences for testing agreement.**

1. Judge agreement on $\hat b$ with its own interval, from the same bootstrap replicates as the estimate and the benchmark (§7.4). Overlap of the two separate intervals says little, since each carries treated-outcome noise that cancels in $\hat b$ (*closed form*).
2. "Agrees" is an equivalence claim: the 90% interval of $\hat b$ inside $[-\delta, \delta]$ (§8.2). A 95% interval that covers zero only fails to show disagreement.
3. Among the NSW outcomes, only the experimental controls' outcomes enter $\hat b$. That is why they stay locked until the blinded statement is committed (§8.3).
4. $\hat b$ scores (C), (E0), (P) and the arm's model together. A small $\hat b$ can hide failures that offset each other.

### A6 and D3

$$
\begin{aligned}
\hat\tau_6 &= \overline{\Delta Y}_T - \textstyle\sum_j w_j \Delta Y_j, \quad \Delta Y = Y - \text{RE75} && \text{definition (§7.4), } w_j \text{ from A2's model on } \phi_D\\
\hat b_6 &= \hat\tau_6 - \hat\tau^{\text{exp}} = \bar Y_C - \overline{\text{RE75}}_T - \textstyle\sum_j w_j \Delta Y_j && \text{algebra: } \bar Y_T \text{ cancels}
\end{aligned}
$$

Treated 1978 outcomes cancel, as in D3. Treated RE75 stays, but it is a pre-program covariate (audit Q2), already visible at design time (*closed form*).

**What it estimates.**

$$
b_6 = \nu_R - E[\text{RE75} \mid S = 1] - \operatorname{plim}\textstyle\sum_j w_j \Delta Y_j = E[\Delta Y(0) \mid S = 1] - \operatorname{plim}\textstyle\sum_j w_j \Delta Y_j
$$

The first step uses (RA): RE75 is fixed before assignment, so the treated men's mean RE75 estimates the NSW mean on $R$. The second uses RE75 = RE75(0), from no anticipation (*closed form* given these). $b_6 = 0$ under A6's assumption, $E[\Delta Y(0) \mid X, S = 1] = E[\Delta Y(0) \mid X, S = 0]$ with X in $\phi_D$ (§7.4). It also needs (P), (C) for both years, and A2's model on $\phi_D$.

**A decomposition.** Add and subtract the controls' mean RE75:

$$
\hat b_6 = \Big(\bar Y_C - \overline{\text{RE75}}_C - \textstyle\sum_j w_j \Delta Y_j\Big) - \Big(\overline{\text{RE75}}_T - \overline{\text{RE75}}_C\Big).
$$

The first bracket is A6 scored against a change-score benchmark. The second is the arms' chance gap in RE75, with mean zero under (RA) (*closed form*). On all 445 men the gap is \$265: \$1,532 for treated men against \$1,267 for controls, z = 0.87 (*estimate*s, audit Q4). Inside $R$ it will differ. The stratified bootstrap carries it as variance (§7.4).

### D4. Calibration weights

**Setting.** Take the $n$ comparison men on $R$, base weights $d_j = 1/n$, basis vectors $\phi_j = \phi(x_j)$ with the intercept first, and the treated mean $\bar\phi_T$. The calibration constraint (CAL) is $\sum_j w_j \phi_j = \bar\phi_T$. Its intercept row makes the weights sum to one.

**Kullback–Leibler divergence gives an exponential tilt.** Minimize $\sum_j w_j \log(w_j/d_j)$ under (CAL). Stationarity of the Lagrangian gives $\log(w_j/d_j) + 1 - \lambda^\top\phi_j = 0$, and strict convexity makes this the minimum. So $w_j = d_j \exp(\lambda^\top\phi_j - 1)$. The intercept's multiplier absorbs the constant:

$$
w_j = \frac{\exp(\tilde\lambda^\top\tilde\phi_j)}{\sum_k \exp(\tilde\lambda^\top\tilde\phi_k)},
$$

with $\tilde\phi$ the basis without its intercept (*closed form*).

**Linear standardization is a weighting estimator.** Let $\Phi$ be the $n \times p$ matrix with rows $\phi_j^\top$, first column all ones. Least squares gives

$$
\hat\nu_{\text{A1}} = \bar\phi_T^\top (\Phi^\top\Phi)^{-1}\Phi^\top y = \textstyle\sum_j w_j y_j, \qquad w_j = \bar\phi_T^\top(\Phi^\top\Phi)^{-1}\phi_j .
$$

- *They sum to one.* $\Phi^\top\mathbf 1 = \Phi^\top\Phi\, e_1$, since the first column of $\Phi$ is $\mathbf 1$. So $\sum_j w_j = \bar\phi_T^\top e_1 = 1$.
- *They balance the basis exactly.* $\sum_j w_j\phi_j^\top = \bar\phi_T^\top(\Phi^\top\Phi)^{-1}\Phi^\top\Phi = \bar\phi_T^\top$.
- *They can be negative.* With one covariate $z$, $w_j = n^{-1}[1 + (\bar z_T - \bar z)(z_j - \bar z)/s^2]$, with $\bar z$ and $s^2$ the comparison mean and variance. It is negative when $(\bar z_T - \bar z)(z_j - \bar z) < -s^2$ (*closed form*).

**Raking and GREG.** Deville and Särndal's calibration weights minimize a distance from $d$ under (CAL). The chi-square distance gives the weights of the generalized regression (GREG) estimator, and they equal A1's (*closed form*). The Kullback–Leibler distance gives raking, so A3 is raking to the treated means (*closed form*).

**When each is unbiased or consistent.** No sampling design links comparison men to NSW men, so each estimator needs D1 plus a model.

- If $\mu_0(x) = \beta^\top\phi(x)$ on $R$, exact balance makes $E[\sum_j w_j y_j \mid \text{covariates}] = \beta^\top\bar\phi_T$, so A1 and A3 are unbiased given the covariates (*closed form*).
- If the odds $o(x)$ are log-linear in $\phi$, A3 is consistent, so A3 is doubly robust (*closed form*, matching the abstract of Zhao and Percival 2017). A2 is consistent under the same model, by maximum likelihood.

Note N4 has the remaining steps and where negative weights would fall on these data.

### D5. The augmented estimator's bias is a product of two errors

A4's control mean uses the outcome model $\hat m$ of A1 and the normalized weights $\hat w$ of A2:

$$
\hat\nu_4 = \frac{1}{n_T}\sum_{i \in T}\hat m(x_i) + \sum_j \hat w_j\{y_j - \hat m(x_j)\}.
$$

Let $\tilde m$ and $\tilde w$ be the limits of the two models, with $E_0[\tilde w] = 1$. Let $w^* = dF_1/dF_0$ be the true weight.

$$
\begin{aligned}
\nu_4 &= E_1[\tilde m] + E_0[\tilde w\,(Y - \tilde m)] = E_1[\tilde m] + E_0[\tilde w\,(\mu_0 - \tilde m)] && \text{iterated expectations within } S = 0\\
\nu_R &= E_1[\mu_0] && \text{D1(a)}\\
b_4 = \nu_R - \nu_4 &= E_0[w^*(\mu_0 - \tilde m)] - E_0[\tilde w\,(\mu_0 - \tilde m)] = E_0[(w^* - \tilde w)(\mu_0 - \tilde m)] && E_1[g] = E_0[w^* g] \text{, change of measure as in D1(b)}
\end{aligned}
$$

So $b_4$ is the mean product of the weight error and the outcome-model error. It is zero if either error is zero. By Cauchy–Schwarz in $L_2(F_0)$, $|b_4| \le \|w^* - \tilde w\|\,\|\mu_0 - \tilde m\|$ (*closed form*).

**An exact case.** Take one binary covariate. Let $p_1$ and $p_0$ be the shares with $X = 1$ among NSW men and comparison men. Let $m_x = \mu_0(x)$, and $\tilde m_x$ the model's values. Normalized weights $\tilde w(1) = a_1$ and $\tilde w(0) = a_0$ give the comparison men a weighted share $\tilde p_1 = p_0 a_1$ with $X = 1$. The identity above, over two support points, gives

$$
b_4 = (p_1 - \tilde p_1)\,\big[(m_1 - m_0) - (\tilde m_1 - \tilde m_0)\big] \qquad (\textit{closed form}).
$$

The first factor is the weights' error in the share. The second is the model's error in the contrast. Either factor at zero removes the bias. A constant error in $\tilde m$ never matters.

### D6. The placebo

**Setup.** The outcome is RE75 on region $R_P$, with placebo covariates $X_P$ (D, RE74, `u74`) in the basis of §1.4. The contrast is the retained treated men's mean RE75 minus the primary arm's reconstruction from comparison men.

**The assumption under which it is zero** (*assumption*s):

- (EP) $E[\text{RE75} \mid X_P, S = 1] = E[\text{RE75} \mid X_P, S = 0]$ on $R_P$.
- Also (P) on $R_P$, the arm's model, and no effect of A on RE75, which ends before each man's assignment (audit Q2), given no anticipation.

Then the placebo contrast is zero (*closed form*: D1 with RE75 in place of $Y(0)$).

**How it differs from D1's assumption.**

| | D1: (E0) | Placebo: (EP) |
|---|---|---|
| Outcome | Untreated 1978 earnings | 1975 earnings |
| Conditioning | D, RE74, RE75 | D, RE74 |
| Region | $R$ | $R_P$ |
| Timing of the outcome | After the program | Before assignment |

Neither implies the other, as the two stories show (*closed form*, given each story).

**Story 1: the placebo passes and D1 fails.** A local labor-market shock hits the NSW sites in 1977 and 1978 and spares the national samples. Nothing differs in 1975, so (EP) holds. In 1978 NSW men's untreated earnings fall below those of comparison men with the same X, so (E0) fails and $b < 0$.

**Story 2: the placebo fails and D1 holds.** DW's rule keeps a man assigned after April 1976 only with zero earnings in months 13 to 24 before assignment, months that overlap calendar 1975 by 4 to 12 months (audit Q2). So his RE75 is pulled toward zero, and no comparison man faces such a rule. Given $X_P$, the placebo is then negative if the rule binds. Now let untreated 1978 earnings depend on D and recorded RE75 the same way in both samples (*assumption*). (E0) conditions on RE75, so D1 holds while the placebo fails.

Note N6 has five further points on the placebo.

### Derivation notes

These notes hold material that goes beyond what spec §7.3 asks of each derivation. Each note is numbered by the derivation it serves. D5 needs none.

**N1 (D1). The covariate records on these files.**

- RE74's windows nearly match for January to April 1976 assignees and differ for later ones (*confirmed*, audit Q2).
- `u74` = 1 partly marks the late cohort among NSW men, since DW's rule gives every late assignee zero RE74. Among comparison men it marks zero 1974 earnings only (audit Q2).
- RE75 is calendar 1975 in every source, so its clock aligns (*confirmed* for NSW, *confirm* for the others). Late-1977 assignees have part of 1975 outside their two-year look-back, filled by a rule stated only for women (audit Q2, *assumption* for men).
- DW's rule pulls late assignees' RE75 down (threat row 11). (E0) survives this if untreated 1978 earnings follow recorded RE75 the same way in both samples. It fails if the low RE75 understates a late assignee's usual earnings (*assumption*).

**N2 (D2). Weights, the test, and A2's model.**

- By the same step as D2's last equality, treated men and controls in $R$ share one covariate law, $F_1$. So the odds of treated against comparison and the odds of NSW against comparison differ by a constant factor, which normalized weights remove (*closed form*).
- The plan's Task 11 test `test_trim_blind_to_arm_labels` checks the claim that permuting A leaves $R$ unchanged.
- A2's weight model differs on purpose. It is refit on retained treated and comparison men, to target the treated men's covariates (§7.4). It sets weights, not the population.

**N3 (D3). An exact result for A1 and A3.** Under a linear $\mu_0$, given all covariates, $E[\hat b] = \bar m_C - \bar m_T$. Here $m(x) = E[Y(0) \mid X = x, S = 1]$, and the bars average over retained controls and treated men. That term has mean zero over the lottery, so $E[\hat b] = 0$ exactly (*closed form*). A chance imbalance such as threat row 14 moves $\hat b$ through this term.

**N4 (D4). Further calibration steps.**

- *The dual.* $\tilde\lambda$ minimizes the convex dual $\log\sum_k \exp(\tilde\lambda^\top\tilde\phi_k) - \tilde\lambda^\top\bar{\tilde\phi}_T$. A minimizer exists only if $\bar{\tilde\phi}_T$ lies strictly inside the convex hull of the comparison men's $\tilde\phi_j$. Otherwise the A3 fallback applies (§7.4).
- *A2 and A3 share a form.* The tilt weights are the odds of a logistic model whose log-odds are linear in $\tilde\phi$. A3 and A2 differ only in how they choose $\tilde\lambda$: exact balance against maximum likelihood (*closed form*).
- *GREG equals A1.* Deville and Särndal's weights take the form $w_j = d_j F(\lambda^\top\phi_j)$. The chi-square distance $\sum_j (w_j - d_j)^2/d_j$ gives $F(u) = 1 + u$. Solving it gives $w_j = d_j + \phi_j^\top(\Phi^\top\Phi)^{-1}(\bar\phi_T - \bar\phi_0)$, with $\bar\phi_0$ the comparison mean of $\phi$. The intercept identity of D4 reduces this to A1's $w_j$ (*closed form*). The Kullback–Leibler distance gives $F(u) = e^u$, which is raking.
- *The survey argument.* Surveys justify GREG and raking by design, because base weights are inverse inclusion probabilities. No sampling design links comparison men to NSW men, so that route is closed here.
- *A3 under log-linear odds.* The normalized true odds solve the population form of (CAL), and the dual has one minimizer, so the tilt converges to them (*closed form*).
- *A1's second route.* A1 is also consistent if $dF_1/dF_0$ is linear in $\phi$. Such a density ratio can turn negative, so A1's outcome model is the route that matters (*closed form*).
- *A3 is its own augmented estimator.* Adding a linear outcome model to A3 changes nothing: $\bar\phi_T^\top\hat\beta + \sum_j w_j(y_j - \hat\beta^\top\phi_j) = \sum_j w_j y_j$ by exact balance (*closed form*).
- *Negative weights on these data.* Treated men's mean RE75 is \$1,532, against \$13,651 for CPS-1 (*estimate*s, audit Q1). So high-earning CPS men are where negative A1 weights would appear (*assumption* until computed on $R$).

**N6 (D6). More on the placebo.**

- The experimental placebo, treated men against controls on $R_P$ (§8.3), is zero by (RA) alone.
- In story 1, A6 fails too, because the gap is not stable over time.
- Screening on recent unemployment gives story 2 by a second route, under the same assumption about 1978 earnings, if it lowers RE75 given RE74.
- A6's pre-trend check uses RE75 − RE74 on $R_P$, with weights on $\phi_D$ without the RE74 terms (§8.2). For late assignees RE74 is zero by DW's rule, so the check reduces to their RE75 (audit Q2). It is exposed to story 2's mechanism.
- RE75 was visible during the design, so the placebo is a pre-registered diagnostic, not a blinded test. A failed placebo does not reopen the design (§8.3).

### Sensitivity model for odds weights

**Status: *to check against the paper*.** Spec §9 adapts Zhao, Small and Bhattacharya (2019) to odds weights for the ATT. The derivation below is this memo's own, from the spec's statement. It has not been checked against the paper. The points to check close the section.

**Sample and label.** This section uses the label of the primary arm's weight model: a retained treated man ($A = 1$) against a retained comparison man ($S = 0$), on $R$. The experimental controls are not in this sample, and the BART label plays no part. Write $\pi(x) = P(A = 1 \mid X = x)$ in this pooled sample, and $o(x) = \pi(x)/\{1 - \pi(x)\}$.

**The primary arm as odds weighting.** The arm's control mean is $\hat\nu = \sum_j \hat o_j y_j / \sum_j \hat o_j$ over retained comparison men. For A2, $\hat o_j$ is the fitted logistic odds. For A3, $\hat o_j = \exp(\tilde\lambda^\top\tilde\phi_j)$, the implied odds of the tilt (D4). The derivation uses only that the weights are proportional to estimated odds, so it serves either choice of primary arm.

**The model.** Let $\pi(x, y) = P(A = 1 \mid X = x, Y(0) = y)$, with odds $o(x, y)$, and let $h(x, y) = o(x, y)/o(x)$. The marginal sensitivity model (MSM) with parameter $\Lambda \ge 1$ is

$$
\Lambda^{-1} \le h(x, y) \le \Lambda \quad \text{for all } x, y. \qquad \text{(MSM)}
$$

- By Bayes' rule, $h(x, y) = f_1(y \mid x)/f_0(y \mid x)$, the ratio of the densities of $Y(0)$ given X for treated men and for comparison men (*closed form*). So Λ bounds how far the treated men's untreated earnings law, given X, can tilt away from the comparison men's. $\Lambda = 1$ is exchangeability of $Y(0)$ in distribution, given X.
- Under (RA), the treated men and all NSW men share $f_1$, so $h$ is the same with either label (*closed form*).

**Identification under the model.**

$$
\begin{aligned}
\nu_R &= \int y \, dF(x, y \mid A = 1) = \int y \, \frac{dF(x, y \mid A = 1)}{dF(x, y \mid S = 0)} \, dF(x, y \mid S = 0) && \text{(RA), then positivity: } \pi(x, y) < 1\\
\frac{dF(x, y \mid A = 1)}{dF(x, y \mid S = 0)} &= \kappa\, o(x, y) = \kappa\, o(x)\, h(x, y) && \text{Bayes' rule, definition of } h\\
\nu_R &= \frac{E_0[o(X)\, h(X, Y)\, Y]}{E_0[o(X)\, h(X, Y)]} && \text{(C), and the identity with } Y \equiv 1 \text{ to remove } \kappa
\end{aligned}
$$

This is *closed form*. With $h \equiv 1$ it is D1(b).

**Bounds on the control mean.** Replace $h$ by free multipliers $h_j \in [\Lambda^{-1}, \Lambda]$:

$$
\hat\nu(h) = \frac{\sum_j \hat o_j h_j y_j}{\sum_j \hat o_j h_j}, \qquad \hat\nu^+(\Lambda) = \max_h \hat\nu(h), \qquad \hat\nu^-(\Lambda) = \min_h \hat\nu(h).
$$

Under the model, each man's true weight lies in $[\hat o_j/\Lambda, \Lambda\hat o_j]$. The ATT bounds are $\hat\tau^-(\Lambda) = \bar Y_T - \hat\nu^+(\Lambda)$ and $\hat\tau^+(\Lambda) = \bar Y_T - \hat\nu^-(\Lambda)$. Only the control mean moves.

**Solving for the bounds.** $\hat\nu(h)$ is a linear-fractional function of $h$. By the quotient rule,

$$
\frac{\partial\hat\nu}{\partial h_j} = \frac{\hat o_j\,\{y_j - \hat\nu(h)\}}{\sum_k \hat o_k h_k}.
$$

At a maximum over the box, the first-order conditions force $h_j = \Lambda$ wherever $y_j > \hat\nu$, and $h_j = \Lambda^{-1}$ wherever $y_j < \hat\nu$. Men with $y_j = \hat\nu$ do not move $\hat\nu$. So some maximizer is a threshold rule in $y$. Sort the comparison outcomes, $y_{(1)} \le \dots \le y_{(n)}$, each with its odds. For $k = 0, \dots, n$, put $\Lambda^{-1}$ on the $k$ smallest and $\Lambda$ on the rest:

$$
\hat\nu^+_k = \frac{\Lambda^{-1}\sum_{j \le k}\hat o_{(j)} y_{(j)} + \Lambda\sum_{j > k}\hat o_{(j)} y_{(j)}}{\Lambda^{-1}\sum_{j \le k}\hat o_{(j)} + \Lambda\sum_{j > k}\hat o_{(j)}}, \qquad \hat\nu^+ = \max_k \hat\nu^+_k .
$$

$\hat\nu^-$ swaps $\Lambda$ and $\Lambda^{-1}$ and takes the minimum. Cumulative sums give all $n + 1$ candidates after one sort (*closed form*).

Properties (*closed form*):

- At $\Lambda = 1$ the bounds equal the primary arm's estimate.
- The boxes nest as Λ grows, so the bounds widen monotonically.
- $\hat\nu(h)$ does not change when every $h_j$ is multiplied by one constant. Only ratios of multipliers matter, and they can reach $\Lambda^2$.

**Why the bounds are valid but not sharp.** Since $h(x, \cdot)$ is a density ratio, the model also implies $E_0[h(X, Y) \mid X = x] = 1$ at every $x$. The program above drops that constraint, so its range contains the sharp range (*closed form*). Dorn and Guo (2023) impose it. That is a stretch item (§9).

**Interval.** Draw one set of bootstrap replicates of §7.4 (stratified, $R$ fixed, weight model refit) and reuse it for every Λ, including the bisection points. Compute $\hat\tau^-_b(\Lambda)$ and $\hat\tau^+_b(\Lambda)$ in each replicate $b$, and take

$$
\text{CI}_\Lambda = \big[\, Q_{\alpha/2}\{\hat\tau^-_b(\Lambda)\}, \ Q_{1-\alpha/2}\{\hat\tau^+_b(\Lambda)\} \,\big].
$$

The coverage argument: let $h^*$ be the true $h$, which lies in the box under the model. In each replicate, $\hat\tau^-_b \le \hat\tau_b(h^*) \le \hat\tau^+_b$, since a minimum and a maximum bracket any value. Quantiles keep that order. So $\text{CI}_\Lambda$ contains the percentile interval of $\hat\tau(h^*)$. If that percentile interval is valid in the limit, $\text{CI}_\Lambda$ covers the ATT with probability at least $1 - \alpha$ in the limit. This is *closed form* given that premise. The premise is the paper's regularity condition, still to check.

**Λ\*, Λ_b and the grid.** Report the bounds and $\text{CI}_\Lambda$ for $\Lambda \in \{1, 1.25, 1.5, 2, 3\}$ (§9).

- $\Lambda^*$ is the smallest Λ with $0 \in \text{CI}_\Lambda$. The replicates are the same for every Λ, and in each replicate the bounds widen with Λ. So the intervals nest and $\Lambda^*$ is well defined. Bisection between grid points finds it (*closed form*). Fresh replicates for each Λ would break the nesting.
- After unblinding, $\Lambda_b$ is the smallest Λ with $\hat\nu^-(\Lambda) \le \bar Y_C \le \hat\nu^+(\Lambda)$, where $\bar Y_C$ is the experimental control mean on $R$. Spec §9 states it with the bounds, not the interval.

**Informal calibration.** For each retained comparison man, let $r_j$ be the ratio of his fitted odds with the full basis to his fitted odds without `re75`, `re75_2` and `u75` (`CONFIG.sensitivity_calibration_terms`). If both weight models were right, $r(x) = f_1(\text{re75}, \text{u75} \mid x_-)/f_0(\text{re75}, \text{u75} \mid x_-)$, with $x_-$ the other covariates (*closed form*, by the same Bayes step). That is the $h$ that 1975 earnings would have if they were the unmeasured factor. As a density ratio, $r$ has mean 1 over comparison men (*closed form*). A3's odds have no fixed scale, so its $r_j$ are rescaled to that mean. Report the quantiles of $r_j$ and, for each Λ in the grid, the share of men with $r_j$ in $[\Lambda^{-1}, \Lambda]$. The reading stays informal (§9). An unmeasured factor need not relate to the other covariates the way RE75 does (*assumption*).

**Points to check against the paper.**

1. That the paper's marginal sensitivity model carries over with $Y(0)$ alone, and with the label "treated against comparison".
2. That for ATT odds weights the model gives the multiplicative box $[\hat o_j/\Lambda, \Lambda\hat o_j]$. For the inverse-probability weights of the ATE, $1/e(x, y) = 1 + 1/o(x, y)$, so the box is $1 + (1/\hat e_j - 1)[\Lambda^{-1}, \Lambda]$ instead (*closed form* for both). Whether the paper treats the ATT itself is open.
3. That the percentile-bootstrap theorem's conditions hold for a logistic odds model refit on retained men (A2), and for the calibration tilt (A3).
4. That the threshold solution matches the paper's linear-fractional-programming algorithm.

## Simulation scenarios (draft for Lowell's approval)

**Status.** Claude's draft of the forms for spec §8.1, 2026-12-06. Spec §8.1 fixes (a) in outline only, so this draft gives its coefficients too. Lowell approves or edits forms (b) to (g) at Checkpoint L2 (section 4). Every coefficient, law and constant below is an *assumption*: a design choice for the simulation, not a claim about the data. The section gives forms only. It says nothing about how any arm will do in them. That is Lowell's (section 5).

### Common setup

- **Rows.** The 16,437 real covariate rows of the design frame: 185 treated men, 260 controls and 15,992 CPS-1 men (*estimate*s, audit Q1). Each replication keeps the rows and draws membership $S$ and the potential outcomes anew. A drawn member plays an NSW man, whichever file his row comes from.
- **Units.** Earnings in \$1,000s, as in $\phi$ (§7.2). $\phi(X)$ is the intercept and `CONFIG.phi_terms` (§1.4 above).
- **What is recorded.** A member's recorded outcome is $Y(1)$. A comparison man's is $Y(0)$, except in (f).
- **Truth.** The ATT is the mean of $Y(1) - Y(0)$ over the replication's members (*simulated truth*, computed at G2).

**Intercept rule (every scenario).** With $\eta_i$ the scenario's membership index without its intercept, $\alpha$ solves

$$
\sum_{i=1}^{16{,}437} \operatorname{expit}(\alpha + \eta_i) = 445 .
$$

The sum rises with $\alpha$, so the root is unique and bisection finds it (*closed form*). In (e) and (g) the index holds a latent draw, so $\alpha$ is solved in each replication after that draw. In the other scenarios it is solved once.

**Effect (every scenario).**

$$
Y(1) - Y(0) = \tau(X) = 1.0 + 1.0\,\text{nodegree} + 0.5\,\text{black} - 0.03\,\text{RE74}.
$$

- $\tau$ uses RE74, not RE75, so the shock in (g) leaves it alone.
- On the 16,437 rows, $\tau(X)$ runs from 0.22 to 2.5 (*estimate*s). So $Y(1) > Y(0)$ for every man.
- Under (a)'s membership law, the expected ATT is 2.06 and the mean of $\tau$ over all rows is 0.95 (*estimate*s, from the covariates under these coefficients). So the ATT and the pooled ATE differ, as §8.1 requires.

### (a) Linear outcome mean, linear log-odds

$$
Y(0) = \beta^\top\phi(X) + \varepsilon, \quad \varepsilon \sim N(0, 5^2), \qquad \operatorname{logit} P(S = 1 \mid X) = \alpha + \gamma^\top\phi(X).
$$

| Term | $\beta$ (\$1,000s) | $\gamma$ (log-odds) |
|---|---|---|
| intercept | 1.0 | $\alpha$, by the intercept rule |
| `age` | 0.15 | −0.05 |
| `age2` | −0.002 | 0 |
| `educ` | 0.25 | −0.15 |
| `educ2` | 0 | 0 |
| `black` | −1.0 | 2.5 |
| `hisp` | −0.5 | 1.0 |
| `married` | 1.0 | −1.0 |
| `nodegree` | −0.5 | 0.5 |
| `re74` | 0.30 | −0.10 |
| `re75` | 0.50 | −0.10 |
| `re74_2`, `re75_2` | 0 | 0 |
| `u74`, `u75` | 0 | 0.5 |

Reasons for the values (*assumption*s):

- $\beta$: untreated 1978 earnings follow recent earnings, with weight 0.5 on RE75 and 0.3 on RE74. The age profile peaks at 37.5 years. Each year of schooling adds \$250.
- $\varepsilon$: a residual spread of \$5,000. A normal error lets $Y(0)$ fall below zero. (a) asks only for a mean linear in $\phi$ (§8.1).
- $\gamma$: membership falls with age, schooling, marriage and earnings. It rises for Black and Hispanic men, men without a degree and men with zero earnings. These follow the gaps between the NSW and CPS-1 means (audit Q1). The Hispanic gap is small: 0.088 for the 445 NSW men against 0.072 for CPS-1 (*estimate*s).

**Check on the real rows** (*estimate*s, covariates only). The intercept rule on $\phi$ of `load_covariates(['treated', 'control', 'cps'])` gives $\alpha = -0.768$. The table weights each row by its membership probability and sets the result beside the 445 real NSW men. Earnings are in \$1,000s.

| | age | educ | black | hisp | married | nodegree | RE74 | RE75 | `u74` | `u75` |
|---|---|---|---|---|---|---|---|---|---|---|
| Expected members | 23.0 | 9.9 | 0.61 | 0.10 | 0.13 | 0.79 | 1.08 | 1.19 | 0.70 | 0.60 |
| Real NSW men | 25.4 | 10.2 | 0.83 | 0.09 | 0.17 | 0.78 | 2.10 | 1.38 | 0.73 | 0.65 |

- About 170 of the 445 expected members come from real NSW rows, and the largest membership probability is 0.81.
- A row's expected odds weight as a comparison man is $(1 - p_i)\,p_i/(1 - p_i) = p_i$, its membership probability (*closed form*). The Kish effective sample size of these weights, $(\sum_i p_i)^2/\sum_i p_i^2$, is about 1,300 of 16,437 rows.

### (b) Mass at zero and curvature in prior earnings

Let $\psi(X) = (1, \text{age}, \text{educ}, \text{black}, \text{hisp}, \text{married}, \text{nodegree}, \sqrt{\text{RE74}}, \sqrt{\text{RE75}}, \text{u74}, \text{u75})$, earnings in \$1,000s. $Y(0)$ is a hurdle:

$$
Y(0) = W e^{V}, \quad W \sim \text{Bernoulli}\{\Phi(\theta^\top\psi)\}, \quad V \sim N(\omega^\top\psi, 0.8^2), \quad W \perp V \mid X.
$$

So $E[Y(0) \mid X] = \Phi(\theta^\top\psi)\exp(\omega^\top\psi + 0.32)$, which is not linear in $\phi$ (*closed form*). Membership is as in (a).

| Term | $\theta$ (probit for $Y(0) > 0$) | $\omega$ (log amount) |
|---|---|---|
| intercept | −0.3 | 0.5 |
| age | 0.01 | 0.01 |
| educ | 0.05 | 0.04 |
| black | −0.2 | −0.1 |
| hisp | 0 | −0.05 |
| married | 0.2 | 0.1 |
| nodegree | −0.1 | −0.05 |
| $\sqrt{\text{RE74}}$ | 0.10 | 0.10 |
| $\sqrt{\text{RE75}}$ | 0.20 | 0.20 |
| `u74` | −0.2 | 0 |
| `u75` | −0.3 | 0 |

- **Check on the real rows** (*estimate*s, covariates only). The implied share of zero $Y(0)$ is 0.095 among CPS-1 rows and 0.47 among real NSW rows. The shares with zero RE75 are 0.109 and 0.649. Among the expected members of (a)'s law, the implied share of zeros is 0.47.
- $Y(1) = Y(0) + \tau(X)$ has no mass at zero. Members' $Y(1)$ enters both an arm's ATT estimate and the true ATT, so it cancels from the arm's error (*closed form*).

### (c) An interaction outside $\phi$ in membership

The outcome is as in (a). Membership is

$$
\operatorname{logit} P(S = 1 \mid X) = \alpha + \gamma^\top\phi(X) + 0.10\,\text{black}\cdot\text{RE74} - 0.05\,(\text{age} - 25)\,\text{u75}.
$$

- `black` × RE74 is not in $\phi$. Its coefficient cancels RE74's own −0.10 for Black men, so their membership odds do not move with RE74.
- $(\text{age} - 25)\,\text{u75}$ differs from $\text{age}\cdot\text{u75}$ by $-25\,\text{u75}$, a term of $\phi$. So the only part outside $\phi$ is `age` × `u75`. Among men with zero 1975 earnings, each year of age lowers the log-odds by a further 0.05.
- Neither term enters $Y(0)$.

### (d) Both models mildly wrong

In the style of Kang and Schafer (2007), each true model is linear in terms that $\phi$ approximates but does not hold: $\log(1 + \text{RE74})$, $\log(1 + \text{RE75})$ and the product $\text{AE} = (\text{age} - 30)(\text{educ} - 11)$. Let $D(X)$ be the (a) terms for the intercept, age, `age2`, educ, black, hisp, married and nodegree, with (a)'s coefficients $\beta_D$ and $\gamma_D$.

$$
\begin{aligned}
Y(0) &= \beta_D^\top D(X) + 1.5\log(1 + \text{RE74}) + 2.5\log(1 + \text{RE75}) + 0.01\,\text{AE} + \varepsilon, \quad \varepsilon \sim N(0, 5^2)\\
\operatorname{logit} P(S = 1 \mid X) &= \alpha + \gamma_D^\top D(X) + 0.5\,\text{u74} + 0.5\,\text{u75} - 0.4\log(1 + \text{RE74}) - 0.4\log(1 + \text{RE75}) + 0.02\,\text{AE}
\end{aligned}
$$

- The log terms replace (a)'s linear earnings terms with concave ones of similar size over the observed range. $\phi$'s linear, squared and zero-indicator terms follow them closely.
- **Check on the real rows** (*estimate*s, covariates only). A least-squares projection on $\phi$ over the 16,437 rows reproduces the outcome index with $R^2 = 0.991$ and the membership index with $R^2 = 0.929$. Without the $\text{AE}$ term, the membership index gives $R^2 = 0.999$. So the product carries the membership misfit. Lowell may judge whether it is mild enough, and scale its coefficient if not.

### (e) An unmeasured cause of membership and earnings

$U \sim N(0, 1)$, independent of $X$, drawn for each man in each replication.

$$
Y(0) = \beta^\top\phi(X) + 2.0\,U + \varepsilon, \qquad \operatorname{logit} P(S = 1 \mid X, U) = \alpha + \gamma^\top\phi(X) + 1.0\,U,
$$

with $\beta$, $\gamma$ and $\varepsilon$ as in (a). Strengths: one standard deviation of $U$ moves $Y(0)$ by \$2,000 and the log-odds of membership by 1.0. $\alpha$ is solved in each replication after $U$ is drawn.

### (f), optional: comparison outcomes recorded with a ceiling

$Y(0)$, $Y(1)$ and membership are as in (a). A comparison man's recorded outcome is $\min\{Y(0), c_{78}\}$. Members' outcomes are not capped.

- $c_{78} = 26.2$ (\$1,000s): the 1978 Social Security taxable maximum of \$17,700 (*confirmed*, SSA's historical contribution and benefit base table; verified by Lowell, 2026-12-06) in 1982 dollars, $17.7 \times 96.5/65.2 = 26.1970859$, rounded to 26.2 (*closed form*). The CPI-U annual averages are 65.2 for 1978 and 96.5 for 1982 (*confirmed*, BLS historical CPI-U, U.S. city average, all items, 1982–84 = 100; verified by Lowell, 2026-12-06).
- Inputs, verified by Lowell on 2026-12-06:

  | Input | Verified value | Source |
  |---|---|---|
  | Social Security taxable maximum, 1978 | \$17,700 | SSA, historical contribution and benefit base table |
  | CPI-U annual average, 1978 | 65.2 | BLS, historical CPI-U, U.S. city average, all items, 1982–84 = 100 |
  | CPI-U annual average, 1982 | 96.5 | The same BLS table |

- This follows the audit's finding that the CPS-1 RE74 and RE75 caps are the nominal maxima carried to 1982 dollars by CPI-U (*estimate*, audit Q3).

### (g), only if `CONFIG.scenario_g_enabled`: a transitory shock to RE75

`CONFIG.scenario_g_enabled` is True under the `default` decision. Spec §8.1 states what (g) is for.

- **Usual level.** $\text{RE75}^\circ$ is the row's recorded RE75, taken as the man's usual 1975 earnings. $X^\circ$ is the row's covariates.
- **Shock.** $\xi \sim \text{Exponential}$ with mean 2.0 (\$2,000), independent of $X$, drawn for each man in each replication.
- **Shocked record.** $\text{RE75}^s = \max(0, \text{RE75}^\circ - \xi)$, with drop $d = \text{RE75}^\circ - \text{RE75}^s = \min(\xi, \text{RE75}^\circ)$. `u75` is recomputed from $\text{RE75}^s$.
- **Outcome.** $Y(0) = \beta^\top\phi(X^\circ) + \varepsilon$, as in (a) on the unshocked covariates. The shock is absent from 1978.
- **Membership.** $\operatorname{logit} P(S = 1 \mid X^\circ, d) = \alpha + \gamma^\top\phi(X^\circ) + 0.5\,d$. Each \$1,000 of drop raises the log-odds by 0.5. A man with zero usual RE75 has $d = 0$. $\alpha$ is solved in each replication after $\xi$ is drawn.
- **What the analyst sees.** Only the shocked record. $\phi$ is rebuilt from $\text{RE75}^s$, and A6's outcome is $\Delta Y = Y - \text{RE75}^s$. A6's weights use $\phi_D$, which holds no RE75 term.

## A5 prior candidates (for Lowell's choice)

**Status.** Claude's prior predictive check for arm A5's baseline model (§7.1 item 4, §7.4), 2026-12-06. Lowell chooses the priors in section 4. This section recommends one set and gives the reason.

**Model** (`a5_linear_model` in `src/nsw_causal/a5.py`). For comparison man $j$:

$$
Y_j \sim N(a + z_j^\top\beta, \sigma^2), \quad a \sim N(m_a, s_a^2), \quad \beta_k \sim N(0, s_\beta^2), \quad \sigma \sim \text{HalfNormal}(s_\sigma).
$$

- $z_j$ is $\phi(x_j)$ without its intercept, each term centered and scaled by the comparison men's mean and standard deviation. So one scale fits every coefficient, and $\beta_k$ is the change in mean earnings per standard deviation of term $k$. A term with no spread is set to zero.
- $a$ is mean earnings at the comparison men's mean of $\phi$. All four settings are in \$1,000s.
- The model also records `coef`, the same coefficients on the raw basis. The mean at any covariates, treated men's included, is $\phi \cdot$ `coef`.

**Check.** For each candidate set, draw 1,000 samples of the 15,992 CPS-1 men's outcomes from the prior. $\phi$ is `CONFIG.phi_terms` on `load_covariates(['cps'])`. No outcome was read. Each sample gives four statistics: its share below zero, its median (q50), its 99th percentile (q99) and its share above \$60,000. The table gives each statistic's 5th, 50th and 95th percentiles over the 1,000 samples. Every set uses seed 20261206, so the sets share random numbers.

**Reference facts** (covariates and public rules only):

- CPS-1 RE75 has mean \$13,651 and is top-coded at \$25,244, with 19% of men at the cap. Earnings are never negative (*estimate*s, audit Q1 and Q3).
- NSW controls' mean RE75 is \$1,267 (*estimate*, audit Q1).
- CPS-SSA 1978 earnings are capped at the Social Security maximum (*confirmed*, LaLonde 1984, audit Q3), about \$26,200 in 1982 dollars (*confirmed*, scenario (f)).

**Judging rule**, fixed before the run (*assumption*s):

- *Too wide*: more than 5% of draws give a clearly impossible sample. That is, the 95th percentile of the share above \$60,000 exceeds 0.05, or the 5–95% band of q50 reaches below −\$10,000 or above \$40,000.
- *Too narrow*: the 5–95% band of q50 does not cover \$1,267 to \$13,651, the range of mean 1975 earnings from NSW controls to CPS-1 men. Comparison men in $R$ may sit anywhere in it.
- The share below zero and q99 are reported, not judged. A normal likelihood puts mass below zero and above the cap under any prior. The predictive check after the fit and the two-part alternative deal with that (§7.4).

| Set | $m_a$ | $s_a$ | $s_\beta$ | $s_\sigma$ |
|---|---|---|---|---|
| P1, weakly informative | 13.65 | 7 | 2.5 | 10 |
| P2, wider | 13.65 | 15 | 5 | 20 |
| P3, wide | 0 | 100 | 50 | 100 |

$m_a = 13.65$ is CPS-1 men's mean RE75 in \$1,000s (*estimate*, audit Q1). The other settings are *assumption*s.

**Results** (*estimate*s: draws from each prior on the CPS-1 covariates). Each cell gives the 5th / 50th / 95th percentile over 1,000 draws. q50 and q99 are in \$1,000s. Run 2026-12-06 on a working tree over head `6bb5d26`, with `src/nsw_causal/a5.py` as committed with this section, jax 0.12.1, numpyro 0.22.0, numpy 2.5.5 and `jax_enable_x64` off.

| Set | Share below 0 | q50 | q99 | Share above \$60,000 | Too wide | Too narrow |
|---|---|---|---|---|---|---|
| P1 | 0.003 / 0.129 / 0.429 | 2.6 / 13.5 / 25.6 | 24.1 / 42.2 / 67.6 | 0.000 / 0.000 / 0.027 | No | Yes, at the low end only |
| P2 | 0.025 / 0.283 / 0.660 | −9.9 / 13.3 / 39.3 | 34.0 / 70.8 / 122.0 | 0.000 / 0.031 / 0.241 | Yes | No |
| P3 | 0.180 / 0.507 / 0.803 | −166.2 / −3.3 / 175.9 | 206.8 / 464.6 / 771.6 | 0.101 / 0.373 / 0.727 | Yes | No |

**Reading.** No set passes both rules.

- P2 and P3 are too wide. In 5% of P2's draws, 24% or more of the men earn above \$60,000, more than twice the ceiling. For P3 the figure is 73%, and its q50 band runs from −\$166,000 to \$176,000.
- P1 passes the too-wide test. In 95% of its draws, at most 2.7% of the men earn above \$60,000.
- P1 fails the too-narrow test at the low end only. Its q50 band starts at \$2,600, not at \$1,267 or below.

**Recommendation: P1**, for three reasons.

1. It is the only set that puts no clear mass on impossible samples.
2. Its shortfall sits in the intercept $a$. With hundreds of comparison men or more in $R$, the data govern $a$. Its posterior standard deviation is near $\sigma/\sqrt{n}$, a few hundred dollars (*assumption*: $n$ of several hundred or more, $\sigma$ of \$5,000 to \$10,000).
3. The fix is simple if Lowell wants the band to reach \$1,267. Here the q50 band's half-width is 11.5, close to $1.645 \times 7 = 11.5$, so $s_a$ drives most of it (*estimate*). Raising $s_a$ from 7 to about 9 should cover the range (*assumption*, not run). The check takes seconds: `prior_predictive` with the new `A5Priors`, 1,000 draws and seed 20261206.

**Run for L2.** Lowell asked for the check at intercept scale 9. P1b is P1 with $s_a = 9$. It was run 2026-12-06 with the same script, seed and 1,000 draws, over head `eca7891` (*estimate*s, covariates only, no outcome read). A run at $s_a = 10$ was made at the same time and is not a candidate.

| Set | $m_a$ | $s_a$ | $s_\beta$ | $s_\sigma$ | Share below 0 | q50 | q99 | Share above \$60,000 | Too wide | Too narrow |
|---|---|---|---|---|---|---|---|---|---|---|
| P1b | 13.65 | 9 | 2.5 | 10 | 0.001 / 0.129 / 0.515 | −0.6 / 13.4 / 29.0 | 22.5 / 42.5 / 69.4 | 0.000 / 0.000 / 0.031 | No | No |

P1b passes both rules. Its q50 band covers \$1,267 to \$13,651, and the 95th percentile of the share above \$60,000 is 0.031.

The share below zero is 13% in P1's median draw. A normal likelihood gives such a share under any prior that fits these earnings.

## 4. Pre-specified choices (Lowell)

*Lowell made each choice at Checkpoint L2, 2026-12-06, by answering Claude's questions. Claude recorded the answers. Each line gives the choice, then Lowell's reason.*

- **Primary arm:** A2, odds weights (§5.1, §7.4, §9). The §9 sensitivity model is written for odds weights, so the primary estimate and its bounds share one estimator. A2 does not balance $\phi$ exactly. That is accepted.
- **$c$ for CPS-SSA-1:** 0.9 (§7.2). It is the default, taken from Imbens and Xu as a starting point. Lowell may revise it at the design stage, with the revision logged, until G3 freezes it. The diagnostics use no outcomes.
- **$c$ for PSID-1:** 0.8 (§7.2, §8.4). It is the default, with the same terms. PSID-1 runs through the frozen pipeline with only $c$ changed.
- **$q$:** 0.5 (§7.2). It is the default, so the rule is a cut on the posterior median.
- **Margin δ:** \$3,400 in 1982 dollars, half of LaLonde's cost of \$6,800 per non-AFDC trainee (*confirmed*, audit Q6; §8.2). The decision it is anchored to is a benefit-cost call. A bias of half the cost per trainee could flip that call. The 90% interval fits inside $\pm$\$3,400 if the bootstrap standard error is below about \$2,000, so "agrees within δ" can be reached (*assumption*). The experimental estimate alone has a standard error above \$600 (§8.2).
- **A5 priors:** P1b, with $m_a = 13.65$, $s_a = 9$, $s_\beta = 2.5$ and $s_\sigma = 10$, all in \$1,000s (§7.1 item 4, plan Task 10). It is the only set that passes both rules of the prior predictive check (section "A5 prior candidates"). P1 missed the "too narrow" rule at the low end.
- **Change to the defaults of §7.2:** none. The basis, the 445-man BART fit, the dropping rules and the two-seed refit stay as written. Revisions stay allowed until G3, each logged.
- **Ruling on `re74_post`:** not in force (§1.5 of this memo). The audit confirmed that every man's RE74 window ends before his own assignment (*confirmed*, audit Q2). The `default` decision stands. The case stays in `config_for` as an unused switch.
- **The placebo's basis:** drop `u75` (§1.4 and D6). The placebo's $\phi$ lacks `re75`, `re75_2` and `u75`, the same terms as $\phi_D$. This matches the BART covariates of $R_P$, which leave out `u75`.
- **Sign of threat row 2 for the levels arms:** $b > 0$ from the dip alone (§5.1, threat row 2; *assumption*). A man with a low recorded RE75 recovers by 1978, so the levels arms understate his control mean. Spec §5.1 expects the levels arms to be biased downward. That expectation rests on unmeasured disadvantage (row 1). The table row now carries this ruling.
- **Role of the regression-adjusted benchmark** (threat row 14, audit Q4): check only, as spec §8.2 says. Verdicts use the unadjusted benchmark. The report sets the adjusted benchmark beside it. If the two differ by more than the unadjusted benchmark's standard error, the report says so. A chance gap on `nodegree` adds variance, not bias.
- **Placebo decision rule and tolerance** (§8.2, D6). The primary placebo contrast is
  $$
  \widehat\Delta_P = \overline{\mathrm{RE75}}_{T,R_P} - \sum_{j\in\mathrm{comparison},\,R_P} \widehat w_{Pj}\,\mathrm{RE75}_j,
  $$
  where the A2 odds model uses the approved placebo basis. Construct a two-sided 90% bootstrap interval $[L_P, U_P]$ for it, using the project's registered stratified-bootstrap and region-handling conventions, with the A2 placebo weights refitted in each replicate. The tolerance is $\delta_P = \$1{,}000$ in 1982 dollars. It is a separate choice from $\delta = \$3{,}400$, which is anchored to a benefit-cost decision about the 1978 treatment effect. $\delta_P$ is *assumption*: it is about the size of NSW men's mean RE75, \$1,300 to \$1,500 (*estimate*s, audit Q1).

  | Verdict | Criterion |
  |---|---|
  | Pass: practical equivalence demonstrated | $L_P > -\delta_P$ and $U_P < \delta_P$ |
  | Material discrepancy demonstrated | $U_P < -\delta_P$ or $L_P > \delta_P$ |
  | Inconclusive | Every other interval placement |

  If the implementation needs a binary pass indicator, only the first row receives "pass". The other two keep separate labels, because an imprecise result and an established material discrepancy are different evidence.
- **Scenario forms (b) to (g)** (plan Task 10): approved as drafted, with no edits. Scenario (d) keeps its AE coefficients: 0.01 in $Y(0)$ and 0.02 in the membership logit. Scenario (f) keeps $c_{78} = 26.2$. Its inputs, the 1978 Social Security maximum of \$17,700 and the CPI-U averages of 65.2 (1978) and 96.5 (1982), are *confirmed* against SSA and BLS sources (see scenario (f)).

## 5. Predictions (Lowell)

These are predictions made before fitting the estimators. Positive bias means that the estimated ATT is too high; negative bias means that it is too low. Simulation bias is assessed against the simulated ATT, and real-data bias against the experimental benchmark, for the same retained population.

"Approximately unbiased" below means that I expect no persistent bias from the specified mechanism under the arm's identifying and modeling assumptions. It allows finite-sample bias from estimated, normalized weights and from prior shrinkage. The A5 predictions refer to the approved linear Gaussian model with P1b priors.

### Simulation: overview

| Scenario | Arms expected to be approximately unbiased | Arms expected to be biased |
|---|---|---|
| (a) Both levels models correct | A1, A2, A3, A4, A5 | A0: negative. A6: positive. |
| (b) Mass at zero and nonlinear outcome mean | A2, A3, A4 | A0: negative. A1 and A5: direction uncertain. A6: bias expected, with a tentative positive direction. |
| (c) Membership interactions outside $\phi$ | A1, A3, A4, A5 | A0: negative. A2: direction uncertain. A6: expected positive. |
| (d) Both models mildly wrong | None | Some bias expected in every arm. A0: negative. Directions for A1–A6 are less certain. |
| (e) Unmeasured cause of membership and earnings | None | A1–A6: expected positive. A0: expected to remain negative overall, with an opposing positive contribution from $U$. |
| (f) Comparison outcomes capped, if run | None | A2, A3, A4 and A6: expected positive. A1 and A5: direction uncertain. A0: expected to remain negative overall, with an opposing positive ceiling contribution. |
| (g) Transitory RE75 shock, enabled | None | A1–A6: expected positive. A0: expected to remain negative overall, despite the dip's positive contribution. |

The signs in this table are forecasts of total bias. Where several mechanisms compete, the forecast is less secure than the sign of an individual mechanism.

### (a) Both models correct: a baseline for the levels arms

I expect A0 to be biased downward. Membership selects men with a different distribution of earnings predictors, and the unweighted comparison mean should exceed the members' untreated mean.

I expect A1–A5 to be approximately unbiased:

- A1 has the correct outcome mean.
- A2 has the correct membership odds.
- A3 balances the terms in the correct outcome mean and also has the correct exponential-tilt form.
- A4 has both working models correct.
- A5 has the correct outcome model, although its priors can introduce finite-sample shrinkage.

These expectations follow from D4–D5 and the approved A5 model.

I expect A6 to be biased upward even in this scenario. Let $Z$ denote the covariates retained in $\phi_D$, and let $T=\mathrm{RE75}$. The specified outcome model gives
$$
E[Y(0)\mid Z,T]=h(Z)+0.5T,
$$
so
$$
E[Y(0)-T\mid Z,T]=h(Z)-0.5T.
$$
Membership favors lower RE75, but A6 omits RE75 and its derived terms from its adjustment set. Even perfect adjustment for $Z$ therefore leaves a positive untreated-change gap when members have lower RE75 at the same $Z$. Its fitted membership model on the reduced basis adds another possible source of error. Correct levels models do not establish conditional parallel trends for A6.
(Memo §1.4; D3, "A6 and D3.")

### (b) Mass at zero and curvature in the outcome

I expect A0, A1, A5 and A6 to be biased.

For A1 and A5, the problem is the nonlinear conditional mean
$$
E[Y(0)\mid X]
=
\Phi(\theta^\top\psi)
\exp(\omega^\top\psi+0.32),
$$
which their linear mean models do not reproduce. The mass at zero alone would not establish mean-estimation bias. I do not predict a reliable sign for their resulting approximation errors.

I expect A2, A3 and A4 to be approximately unbiased because the membership model remains correct. A3's calibration construction is protected by correct log-linear odds, and A4 is protected by its weighting component even though its outcome regression is wrong.
(Memo D4–D5.)

A6 still omits a variable that drives both membership and untreated earnings changes. I tentatively expect upward bias, but with less confidence than in (a): the nonlinear mean change $m_b(Z,T)-T$ does not have a uniformly negative relationship with RE75.

### (c) An interaction outside $\phi$ in membership

I expect A0, A2 and A6 to be biased.

A2 omits the specified membership interactions. I expect its weights to leave outcome-relevant imbalance, although the signs of the interaction coefficients do not determine the sign of its ATT bias.

I expect A1, A3, A4 and A5 to be approximately unbiased because the outcome mean remains linear in $\phi$. A3's exact balance reproduces that mean despite the misspecified membership model; A4 is protected by its correct outcome regression.
(Memo D4–D5.)

For A6, the omitted-RE75 problem from (a) remains, and the additional membership interactions further challenge its reduced weighting model. I expect positive bias, while recognizing that the altered selection pattern makes this a forecast rather than a general sign result.

### (d) Both models mildly wrong

I expect some bias in every arm. A1 and A5 approximate the wrong outcome mean; A2 approximates the wrong membership odds. Neither correctness condition that protects A3 and A4 holds.

I expect A3 and A4 to limit some of the bias, without assuming that either will be unbiased or necessarily outperform every single-model arm. A3 removes imbalance in the part of the outcome mean represented by $\phi$. A4's bias depends on the product of its outcome and weight errors. These advantages help when the remaining errors are small in the parts of the covariate distribution that matter for the target population.
(Memo D4–D5.)

The high full-frame approximation $R^2$ values do not establish that condition. Errors can matter disproportionately where members are concentrated or weights are large.

A6 also lacks an imposed conditional parallel-trends relationship and a guaranteed correct reduced membership model. I expect bias, but make no firm directional prediction for it in this scenario.

### (e) An unmeasured cause of membership and earnings

I expect A1–A6 to be biased upward. The specified $U$ raises both membership and untreated 1978 earnings. At the same observed $X$,
$$
E[Y(0)\mid X,S=1]-E[Y(0)\mid X,S=0]
=
2\left\{
E[U\mid X,S=1]-E[U\mid X,S=0]
\right\}>0.
$$
Adjustment using observed covariates therefore tends to reconstruct a control mean that is too low. A3's balance and A4's double robustness cannot remove this unmeasured selection. Marginalizing over $U$ can also change the forms of the observed-covariate outcome and membership models.

A6 does not cancel $U$ in the approved simulation. The generated $U$ enters 1978 earnings but does not enter recorded RE75. It therefore remains in the change score. This scenario does not give A6 a stable, additive individual effect shared by both years.

For A0, the positive contribution from $U$ competes with the original negative composition bias. I expect the composition difference to remain dominant, leaving its total bias negative.

### (f) The comparison men's 1978 earnings ceiling, if run

I expect positive bias for A2, A3 and A4 from reconstructing capped comparison earnings. Correct adjustment can recover the target population's mean of the capped comparison outcome, but the target untreated outcome is uncapped. Under the scenario's correct odds model, their limiting reconstructed mean targets the capped outcome. Writing the lost earnings as
$$
L=(Y(0)-c_{78})_+,
$$
the limiting ceiling bias is
$$
b_k^{(f)} = E\left[(Y(0)-c_{78})_+ \mid S=1, X\in R\right] = E_1[L], \qquad k\in\{2,3,4\}.
$$
This is nonnegative, and positive when the ceiling removes earnings with positive probability in the target population. Its magnitude could be small. It does not guarantee positive estimated bias in every replication. For A4, this is a population result. Its fitted augmentation does not give the same finite-sample monotonicity guarantee.

I expect positive total bias for A6, with the ceiling adding a nonnegative contribution to its baseline bias. Holding the simulated membership, covariates and weights fixed,
$$
\widehat\tau_6^{(f)} - \widehat\tau_6^{(a)} = \sum_j w_{6j}\,(Y_j(0)-c_{78})_+ \;\geq\; 0.
$$
The exact nonnegative-increment statement applies because A6's weights are nonnegative and do not depend on the capped outcome. "A6: expected positive" remains a forecast of its total bias, supported by the baseline forecast plus this ceiling contribution.

These predictions concern expected bias, not the sign in every replication.

I also expect A1 and A5 to be affected, but do not assign a firm sign. For A1, the ceiling contribution to ATT bias is
$$
\sum_j w_jL_j,
$$
and some implied regression weights can be negative. A5's regression extrapolation likewise does not guarantee a positive response to capping high comparison outcomes.
(Memo §2, row 6; D4.)

The ceiling shifts A0 upward relative to (a), but I expect its total bias to remain negative. The size of the ceiling effect will depend on how much relevant outcome mass lies above the cap.

The approved ceiling is $c_{78}=26.2$ thousand 1982 dollars. Its taxable maximum and CPI-U inputs were verified against SSA and BLS sources (see scenario (f) above).

### (g) A transitory RE75 shock

I expect A1–A5 to be biased upward, consistent with the existing row-2 ruling. Observed RE75 no longer fully represents usual earnings. With $T^s=\mathrm{RE75}^s$ and $d$ the hidden drop,
$$
Y(0)=h(Z)+0.5T^s+0.5d+\varepsilon.
$$
Membership favors larger drops. At the same depressed recorded earnings, members can therefore have higher usual earnings, and higher untreated 1978 earnings, than comparison men. Adjustment on the shocked record tends to understate the members' untreated mean. Balancing that record, or combining two models built from it, does not recover the missing information.

I expect A6 to be biased upward because its change score includes recovery from the selected dip:
$$
Y(0)-T^s
=
h(Z)-0.5\,\mathrm{RE75}^{\circ}+d+\varepsilon.
$$
The recovery occurs without treatment and enters the change contrast. I expect A6 to be particularly vulnerable, but do not predict a fixed numerical relationship between its bias and the levels arms' biases.

For A0, I expect negative total bias to remain because it still compares differently selected populations without adjustment. That prediction preserves the ruling that the dip itself contributes upward bias; it allows the negative composition contribution to dominate.
(Memo §2, row 2; approved ruling in §4; scenario (g).)

### Real data

1. **Sign of the unadjusted bias: negative.**
   I predict $b_0<0$: the unweighted comparison mean on $R$ will exceed the experimental controls' mean on the same region, making A0's ATT too low. The documented differences in earnings history and selection into NSW support this expectation. I expect those differences to dominate the opposing upward contributions from a transitory dip and, for CPS, the earnings ceiling.
   (Memo §2; D3.)
2. **Observational placebo: I predict a negative A2 placebo contrast on $R_P$**, using the approved basis that excludes `re75`, `re75_2` and `u75`. G2 will score this sign prediction. I make no prediction that the placebo will fail. Whether it passes follows the decision rule in section 4, and a negative contrast alone does not decide that: a negative estimate can be small and precise enough to pass.
   After adjustment for demographics and RE74, I expect NSW men still to have lower RE75 than the comparison men reconstructed by the primary arm. Recent-earnings selection and the DW subsample rule both support that prediction. Dropping `re75`, `re75_2` and `u75` prevents those differences from being balanced away mechanically.
   A failed placebo would not by itself establish bias in the 1978 levels estimates: its outcome, conditioning set and retained region differ. The experimental treated-versus-control placebo remains centered at zero under randomization.
   (Memo §1.4; §2, rows 2 and 11; D6 and N6.)
3. **Least-trusted arm: A0 overall.**
   It makes no adjustment for the documented differences between the NSW and comparison populations.
   Among the adjusted arms, I trust A6 least. Its conditional parallel-trends assumption is directly threatened by selection on a transitory earnings dip, the DW subsample rule and differences in earnings measurement and timing. Removing stable level differences is useful, but those mechanisms can create different untreated earnings changes.
   (Memo §2, rows 2–5 and 11; D3, A6 note.)

G1 signed off (Lowell, 2026-12-6)

## Prediction scoring

**Status.** Claude's draft for Checkpoint L4, 2026-12-06. It scores the simulation predictions of section 5 against `reports/nsw/sim/TABLE.md`. Section 5 is unchanged. Every score below is Claude's proposal. Lowell approves or disputes each one.

### Definitions and the proposed rule

Section 5 fixes four points for reading its predictions:

- **"Approximately unbiased".** In section 5's second paragraph, Lowell expects "no persistent bias from the specified mechanism under the arm's identifying and modeling assumptions". The term "allows finite-sample bias from estimated, normalized weights and from prior shrinkage".
- **Total bias.** Below the overview table: "The signs in this table are forecasts of total bias."
- **Expected bias.** In subsection (f): "These predictions concern expected bias, not the sign in every replication." The simulation bias is the mean of estimate minus truth over the replications, so it estimates expected bias.
- **A5.** In the second paragraph: "The A5 predictions refer to the approved linear Gaussian model with P1b priors." So the two-part model A5B is not scored.

Section 5 gives no numeric threshold for "approximately unbiased" or for "biased". Claude proposes the rule below. Lowell accepts or changes it at Checkpoint L4. Every row keeps its raw bias and MC SE, so Lowell can score it again under another rule.

**Proposed rule (Claude's proposal).** For an arm in a scenario, let $b$ be its bias, $s$ the MC SE of $b$ and $T$ the mean truth ATT, all from TABLE.md. The rule has two tiers. A claim that an arm is approximately unbiased uses the bound $B_U = \max(3s,\ 0.10\,T)$. A claim that an arm is biased uses the bound $B_B = 3s$. The factors 3 and 0.10 are *assumption*s. Lowell chose the two-tier form when asked what a looser rule than the first draft's should mean. The rule stays a proposal that he can change at L4.

1. An "approximately unbiased" prediction is a hit when $|b| \le B_U$. Otherwise it is a miss.
2. A "biased" prediction with a stated sign is a hit when $|b| > B_B$ and $b$ has that sign. Otherwise it is a miss.
3. A "biased" prediction with no firm sign ("direction uncertain", "less certain") is scored on biased or not. It is a hit when $|b| > B_B$. The sign is reported as an observation.
4. A claim that bundles several arms is split into one row per arm. A bundle is a hit when all its scored rows hit, a miss when none hit, and partial when only some of its scored rows hit. Rows not scored (A5 on (c) to (g)) do not count either way.
5. An arm that did not run is not scored.
6. A claim that compares arms, or one arm across two scenarios, is a hit when each ordering or direction it states holds by more than 3 times the MC SE of the gap. It is partial when only some hold, and a miss when none hold. For a gap between two arms, the MC SE of the gap is taken as the sum of the two MC SEs. That sum is an upper bound on it (*closed form*). For a paired shift, it is the shift's own MC SE.
7. A row is marked "near the bound" when $|b|$ lies within 25% of the bound that decided it ($B_U$ or $B_B$), that is between 0.75 and 1.25 times that bound. The mark does not change the score.

A single wider bound makes "biased" predictions harder to hit (it turned rows 23, 28 and 40 from hit to miss), which is why Lowell chose a two-tier rule.

**Reasons for the rule.**

- The term $3s$ allows for Monte Carlo error in both tiers. The plan's check of scenario (a) uses the same 3 MC SE (plan Task 16, Step 5).
- The term $0.10\,T$ in $B_U$ allows for the finite-sample bias that the definition of "approximately unbiased" permits. With 1,000 replications, $s$ is about 0.01. A bound of $3s$ alone would count a bias of about 0.03 (\$30, 1.5% of the ATT) as persistent (*estimate*s).
- In every row here, $0.10\,T$ is larger than $3s$. The largest $3s$ is 0.085 (A5 in (b)). $0.10\,T$ runs from 0.199 (scenario (g)) to 0.206 (scenario (d)). So in practice $B_U$ is 0.20 to 0.21 in \$1,000s: \$200 to \$210, or 10% of the ATT. $B_B$ runs from 0.025 to 0.085 (*estimate*s).
- A "biased" claim is a hit once Monte Carlo error is ruled out, whatever the size of the bias. The "Bias / ATT" column shows each size.
- The rule cannot tell persistent bias from finite-sample bias. The definition separates them by their source. The simulation measures only their sum.

**Under other bounds.** Each line compares a single bound for every claim with the two-tier rule.

- With the first draft's single bound $\max(3s,\ 0.05\,T)$, rows 20, 25 and 26 are misses. Under the two-tier rule they are hits. No other row changes.
- With the single bound $\max(3s,\ 0.10\,T)$ of commit `307843f`, rows 20, 23, 25, 26, 28 and 40 are misses. Under the two-tier rule they are hits. No other row changes.
- With a single bound of $3s$, no row changes. Every "approximately unbiased" row lies within $3s$.

### Scores

Each quote is the overview table's cell in section 5, or the part of it that names the arm, verbatim. The italic prefix names the overview column. Bias and MC SE are *estimate*s in \$1,000s from TABLE.md, "Summary by scenario and arm", in the row with the same scenario and arm. "Deciding bound" is $B_U$ for an "approximately unbiased" claim and $B_B$ for a "biased" one. "Bias / MC SE", "Bias / ATT" and "Abs. bias / bound" use the unrounded figures. Paired shifts are from TABLE.md, "Paired shift from scenario (a) to scenario (f)". Each score is Claude's proposal.

| # | Scenario | Arm | Prediction (section 5, verbatim) | Bias (MC SE) | Bias / MC SE | Bias / ATT | Deciding bound | Abs. bias / bound | Score | Reason |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) | A1 | *Approximately unbiased:* "A1, A2, A3, A4, A5" | -0.0030 (0.0083) | -0.4 | -0.1% | 0.2061 | 0.01 | hit | Absolute bias is within the bound. |
| 2 | (a) | A2 | *Approximately unbiased:* "A1, A2, A3, A4, A5" | -0.0055 (0.0105) | -0.5 | -0.3% | 0.2061 | 0.03 | hit | Absolute bias is within the bound. |
| 3 | (a) | A3 | *Approximately unbiased:* "A1, A2, A3, A4, A5" | -0.0036 (0.0104) | -0.3 | -0.2% | 0.2061 | 0.02 | hit | Absolute bias is within the bound. |
| 4 | (a) | A4 | *Approximately unbiased:* "A1, A2, A3, A4, A5" | -0.0036 (0.0104) | -0.3 | -0.2% | 0.2061 | 0.02 | hit | Absolute bias is within the bound. |
| 5 | (a) | A5 | *Approximately unbiased:* "A1, A2, A3, A4, A5" | -0.0065 (0.0177) | -0.4 | -0.3% | 0.2062 | 0.03 | hit | Absolute bias is within the bound. |
| 6 | (a) | A0 | *Biased:* "A0: negative." | -12.3040 (0.0083) | -1474.1 | -597.0% | 0.0250 | 491.37 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 7 | (a) | A6 | *Biased:* "A6: positive." | 0.3088 (0.0104) | 29.6 | 15.0% | 0.0313 | 9.86 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 8 | (b) | A2 | *Approximately unbiased:* "A2, A3, A4" | 0.0041 (0.0084) | 0.5 | 0.2% | 0.2061 | 0.02 | hit | Absolute bias is within the bound. |
| 9 | (b) | A3 | *Approximately unbiased:* "A2, A3, A4" | 0.0066 (0.0084) | 0.8 | 0.3% | 0.2061 | 0.03 | hit | Absolute bias is within the bound. |
| 10 | (b) | A4 | *Approximately unbiased:* "A2, A3, A4" | 0.0063 (0.0086) | 0.7 | 0.3% | 0.2061 | 0.03 | hit | Absolute bias is within the bound. |
| 11 | (b) | A0 | *Biased:* "A0: negative." | -13.1821 (0.0093) | -1410.7 | -639.6% | 0.0280 | 470.24 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 12 | (b) | A1 | *Biased:* "A1 and A5: direction uncertain." | 1.9248 (0.0114) | 169.3 | 93.4% | 0.0341 | 56.44 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 13 | (b) | A5 | *Biased:* "A1 and A5: direction uncertain." | 2.0092 (0.0283) | 71.1 | 97.5% | 0.0848 | 23.69 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 14 | (b) | A6 | *Biased:* "A6: bias expected, with a tentative positive direction." | 0.2641 (0.0088) | 30.0 | 12.8% | 0.0264 | 9.99 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 15 | (c) | A1 | *Approximately unbiased:* "A1, A3, A4, A5" | -0.0056 (0.0082) | -0.7 | -0.3% | 0.2053 | 0.03 | hit | Absolute bias is within the bound. |
| 16 | (c) | A3 | *Approximately unbiased:* "A1, A3, A4, A5" | -0.0063 (0.0103) | -0.6 | -0.3% | 0.2053 | 0.03 | hit | Absolute bias is within the bound. |
| 17 | (c) | A4 | *Approximately unbiased:* "A1, A3, A4, A5" | -0.0063 (0.0103) | -0.6 | -0.3% | 0.2053 | 0.03 | hit | Absolute bias is within the bound. |
| 18 | (c) | A5 | *Approximately unbiased:* "A1, A3, A4, A5" | not run | | | | | not scored | A5 did not run on (c) (spec §8.1). |
| 19 | (c) | A0 | *Biased:* "A0: negative." | -11.9051 (0.0087) | -1374.5 | -579.8% | 0.0260 | 458.18 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 20 | (c) | A2 | *Biased:* "A2: direction uncertain." | 0.0386 (0.0105) | 3.7 | 1.9% | 0.0315 | 1.22 | hit | Absolute bias exceeds 3 MC SE. Near the bound (1.22 times 3 MC SE). Sign: positive (observation). |
| 21 | (c) | A6 | *Biased:* "A6: expected positive." | 0.3963 (0.0105) | 37.8 | 19.3% | 0.0314 | 12.61 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 22 | (d) | A0 | *Biased:* "Some bias expected in every arm." "A0: negative." | -9.5995 (0.0088) | -1089.9 | -465.0% | 0.0264 | 363.30 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 23 | (d) | A1 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | 0.1990 (0.0085) | 23.5 | 9.6% | 0.0254 | 7.84 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 24 | (d) | A2 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | 0.0148 (0.0109) | 1.4 | 0.7% | 0.0326 | 0.45 | miss | Absolute bias is within 3 MC SE. It is 1.4 MC SE from zero. |
| 25 | (d) | A3 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | 0.0603 (0.0109) | 5.6 | 2.9% | 0.0326 | 1.85 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 26 | (d) | A4 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | 0.0734 (0.0107) | 6.9 | 3.6% | 0.0321 | 2.28 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 27 | (d) | A5 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | not run | | | | | not scored | A5 did not run on (d) (spec §8.1). |
| 28 | (d) | A6 | *Biased:* "Some bias expected in every arm." "Directions for A1–A6 are less certain." | 0.1264 (0.0106) | 11.9 | 6.1% | 0.0318 | 3.97 | hit | Absolute bias exceeds 3 MC SE. Sign: positive (observation). |
| 29 | (e) | A1 | *Biased:* "A1–A6: expected positive." | 1.5289 (0.0091) | 167.3 | 75.8% | 0.0274 | 55.76 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 30 | (e) | A2 | *Biased:* "A1–A6: expected positive." | 1.7901 (0.0105) | 169.7 | 88.8% | 0.0316 | 56.57 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 31 | (e) | A3 | *Biased:* "A1–A6: expected positive." | 1.7595 (0.0104) | 169.7 | 87.3% | 0.0311 | 56.55 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 32 | (e) | A4 | *Biased:* "A1–A6: expected positive." | 1.7634 (0.0104) | 169.3 | 87.5% | 0.0312 | 56.44 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 33 | (e) | A5 | *Biased:* "A1–A6: expected positive." | not run | | | | | not scored | A5 did not run on (e) (spec §8.1). |
| 34 | (e) | A6 | *Biased:* "A1–A6: expected positive." | 2.0734 (0.0105) | 198.2 | 102.8% | 0.0314 | 66.06 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 35 | (e) | A0 | *Biased:* "A0: expected to remain negative overall, with an opposing positive contribution from $U$." | -10.7821 (0.0091) | -1184.2 | -534.8% | 0.0273 | 394.72 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. (e) has its own membership law, so no paired comparison with (a) isolates the contribution from $U$. |
| 36 | (f) | A2 | *Biased:* "A2, A3, A4 and A6: expected positive." | -0.0021 (0.0105) | -0.2 | -0.1% | 0.0315 | 0.07 | miss | Absolute bias is within 3 MC SE. It is 0.2 MC SE from zero. The paired shift from (a) is +0.0034, above zero in all 1,000 replications. |
| 37 | (f) | A3 | *Biased:* "A2, A3, A4 and A6: expected positive." | -0.0002 (0.0104) | 0.0 | 0.0% | 0.0312 | 0.01 | miss | Absolute bias is within 3 MC SE. It is 0.0 MC SE from zero. The paired shift from (a) is +0.0034, above zero in all 1,000 replications. |
| 38 | (f) | A4 | *Biased:* "A2, A3, A4 and A6: expected positive." | -0.0000 (0.0104) | 0.0 | 0.0% | 0.0312 | 0.00 | miss | Absolute bias is within 3 MC SE. It is 0.0 MC SE from zero. The paired shift from (a) is +0.0036, below zero in 213 of 1,000 replications. |
| 39 | (f) | A6 | *Biased:* "A2, A3, A4 and A6: expected positive." | 0.3150 (0.0104) | 30.2 | 15.3% | 0.0313 | 10.06 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 40 | (f) | A1 | *Biased:* "A1 and A5: direction uncertain." | -0.1693 (0.0083) | -20.4 | -8.2% | 0.0249 | 6.79 | hit | Absolute bias exceeds 3 MC SE. Sign: negative (observation). The paired shift from (a) is -0.1663, below zero in all 1,000 replications. |
| 41 | (f) | A5 | *Biased:* "A1 and A5: direction uncertain." | not run | | | | | not scored | A5 did not run on (f) (spec §8.1). |
| 42 | (f) | A0 | *Biased:* "A0: expected to remain negative overall, with an opposing positive ceiling contribution." | -11.4121 (0.0083) | -1373.3 | -553.7% | 0.0249 | 457.76 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 43 | (g) | A1 | *Biased:* "A1–A6: expected positive." | 0.3534 (0.0082) | 43.1 | 17.8% | 0.0246 | 14.35 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 44 | (g) | A2 | *Biased:* "A1–A6: expected positive." | 0.2907 (0.0093) | 31.3 | 14.6% | 0.0279 | 10.42 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 45 | (g) | A3 | *Biased:* "A1–A6: expected positive." | 0.3274 (0.0093) | 35.0 | 16.5% | 0.0280 | 11.68 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 46 | (g) | A4 | *Biased:* "A1–A6: expected positive." | 0.3280 (0.0093) | 35.2 | 16.5% | 0.0279 | 11.73 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 47 | (g) | A5 | *Biased:* "A1–A6: expected positive." | not run | | | | | not scored | A5 did not run on (g) (spec §8.1). |
| 48 | (g) | A6 | *Biased:* "A1–A6: expected positive." | 0.7199 (0.0097) | 74.3 | 36.2% | 0.0291 | 24.76 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. |
| 49 | (g) | A0 | *Biased:* "A0: expected to remain negative overall, despite the dip's positive contribution." | -11.1757 (0.0092) | -1216.3 | -562.1% | 0.0276 | 405.45 | hit | Absolute bias exceeds 3 MC SE, with the predicted sign. (g) has its own membership law, so no paired comparison with (a) isolates the contribution of the dip. |

**Totals (Claude's proposal).**

- **Rows.** 49 rows: 40 hits, 4 misses and 5 not scored (A5 on (c) to (g)). The misses are rows 24, 36, 37 and 38.
- **Near the bound.** Row 20 ((c) A2) is near its bound: its absolute bias is 1.22 times $B_B$. No other row is within 25% of the bound that decided it.
- **Bundles.** 7 hits, 2 partial and no miss (table below). Each bundle's verdict counts its scored rows only.
- **Comparison claims.** C1 to C4 below: 4 hits.

| Scenario | Bundle (section 5, verbatim) | Rows | Scored rows that hit | Verdict |
|---|---|---|---|---|
| (a) | "A1, A2, A3, A4, A5" | 1 to 5 | 5 of 5 | hit |
| (b) | "A2, A3, A4" | 8 to 10 | 3 of 3 | hit |
| (b) | "A1 and A5: direction uncertain." | 12, 13 | 2 of 2 | hit |
| (c) | "A1, A3, A4, A5" | 15 to 18 | 3 of 3 (row 18 not scored) | hit |
| (d) | "Some bias expected in every arm." | 22 to 28 | 5 of 6 (row 27 not scored) | partial |
| (e) | "A1–A6: expected positive." | 29 to 34 | 5 of 5 (row 33 not scored) | hit |
| (f) | "A2, A3, A4 and A6: expected positive." | 36 to 39 | 1 of 4 | partial |
| (f) | "A1 and A5: direction uncertain." | 40, 41 | 1 of 1 (row 41 not scored) | hit |
| (g) | "A1–A6: expected positive." | 43 to 48 | 5 of 5 (row 47 not scored) | hit |

The other rows each hold a single-arm claim, so the row's score is the claim's score.

### Comparison claims

These claims in the scenario subsections of section 5 compare arms, or compare (f) with (a). Rule 6 scores them. Their figures are *estimate*s in \$1,000s from TABLE.md. Each score is Claude's proposal.

| # | Scenario | Arms | Prediction (section 5, verbatim) | Figures | Score | Reason |
|---|---|---|---|---|---|---|
| C1 | (d) | A3, A4 | "I expect A3 and A4 to limit some of the bias, without assuming that either will be unbiased or necessarily outperform every single-model arm." | Bias (MC SE): A1 0.1990 (0.0085), A2 0.0148 (0.0109), A3 0.0603 (0.0109), A4 0.0734 (0.0107), A6 0.1264 (0.0106) | hit | Claude reads "limit some of the bias" as below at least one single-model arm. A3 and A4 are below A1 by 7.2 and 6.6 times the MC SE of the gap. Both are above A2, which the claim allows. In point estimates both are also below A6. |
| C2 | (f) | A6 | "I expect positive total bias for A6, with the ceiling adding a nonnegative contribution to its baseline bias." | Total bias 0.3150 (0.0104), row 39. Paired shift from (a): +0.0062 (MC SE 0.0001), smallest +0.0008, 0 of 1,000 below zero | hit | Row 39 is a hit, and the shift is positive by 64 MC SE and above zero in all 1,000 replications. |
| C3 | (f) | A0 | "The ceiling shifts A0 upward relative to (a), but I expect its total bias to remain negative." | Total bias -11.4121 (0.0083), row 42. Paired shift from (a): +0.8919 (MC SE 0.0005), smallest +0.8462, 0 of 1,000 below zero | hit | The shift is +0.89, above zero in all 1,000 replications, and row 42 is a hit. |
| C4 | (g) | A6 | "I expect A6 to be particularly vulnerable, but do not predict a fixed numerical relationship between its bias and the levels arms' biases." | Bias (MC SE): A6 0.7199 (0.0097), A1 0.3534 (0.0082), A2 0.2907 (0.0093), A3 0.3274 (0.0093), A4 0.3280 (0.0093) | hit | The bias of A6 is 2.0 to 2.5 times that of each of A1 to A4, and above each by more than 20 times the MC SE of the gap. A5 did not run on (g). |

### Plan forecast (observation for Lowell)

Plan Task 19 gave a forecast in its test text, and the ledger moved it out of the unit tests to be scored here. It is the plan's forecast, not Lowell's, so it is not in the totals above.

| # | Scenario | Source | Forecast (plan Task 19, verbatim) | Figures | Observation |
|---|---|---|---|---|---|
| K1 | (d) | Plan Task 19, Step 1 | "A4's bias is not smaller than either alone" | Bias (MC SE): A1 0.1990 (0.0085), A2 0.0148 (0.0109), A4 0.0734 (0.0107) | It does not hold as literally worded: A4's bias is smaller than A1's. It is larger than A2's. A2's bias is 1.4 MC SE from zero. |

### Results to note

Facts only, for the review at L4. Figures are *estimate*s in \$1,000s.

- **(f), A2 to A4.** Section 5 forecasts positive total bias for these arms. Their total biases are −0.0021, −0.0002 and −0.0000, each within 0.3 MC SE of zero. The cap does raise each estimate. The paired shifts from (a) are +0.0034, +0.0034 and +0.0036 (MC SE 0.0001), under 0.2% of the ATT. The shifts of A2 and A3 are above zero in every replication. The shift of A4 is below zero in 213 of 1,000.
- **(d).** Section 5 expects some bias in every arm. Under the proposed rule every arm that ran is biased except A2. A2 (0.0148) is 1.4 MC SE from zero. A3 (0.0603) and A4 (0.0734) are 5.6 and 6.9 MC SE from zero, but under 4% of the ATT.
- **(f), A1.** The total bias is −0.1693, 20.4 MC SE from zero. The cap lowers the A1 estimate in every replication (paired shift −0.1663).
- **(c), A2.** The bias is 0.0386, 3.7 MC SE from zero and 1.9% of the ATT. The proposed rule scores the "direction uncertain" claim a hit, near the bound. The single bounds with 0.05 or 0.10 would score it a miss.
- **A5B.** It is not scored. In (b), its bias is 0.0521 (MC SE 0.0214), against 2.0092 (MC SE 0.0283) for A5. Its mean_se 0.2462 is below its SD 0.3035 because of one replication, 132: estimate 4.812, truth 2.052, error 2.760, se 2.746. Without it the bias is 0.0385 (MC SE 0.0165), and the error SD and mean_se are both about 0.23. The A5B errors have a heavy right tail, which Lowell needs for signing off the two-part priors. TABLE.md, "Observations that need Lowell", lists this with the A5 R-hat counts, the A5B switch rule, the (d) AE wording, the A1 weight diagnostics and the other notes for L4.

### Real data

The three real-data predictions in section 5 ("Real data", items 1 to 3) are not scorable at G2. G2 produces simulated results only.

- Items 1 and 3 concern the real-data estimates and the benchmark. These come at G4 and G5 (spec §8.3).
- Item 2 concerns the A2 placebo contrast on $R_P$. $R_P$ is built at G3 (plan Task 21), and the placebo runs at G4. The text of item 2 says that G2 scores its sign. No G2 output holds that contrast. Lowell's ruling (2026-12-06): the sign is scored at G4, when the placebo runs (spec §8.3, step 2). The text of item 2 stays as he wrote it. Until G4, no output computes a weighted RE75 contrast or RE75 balance on $R_P$.
- **A6 in (a), a second item for Lowell's ruling at L4 (spec §8.1).** The spec says "An arm that fails scenario (a) is fixed before G3." A6's bias in (a) is 0.3088 (MC SE 0.0104), with coverage 0.834. Scenario (a) violates A6's own assumption by construction (section 5, the (a) paragraph on A6). Lowell's ruling (2026-12-06): A6's (a) bias is a property of the scenario and not an arm failure under §8.1. Scenario (a) makes the levels models correct. A6's assumption, conditional parallel trends on $\phi_D$, fails there because membership depends on RE75 and $\phi_D$ leaves RE75 out. Putting RE75 back would make A6's assumption D1's (section 1.4), so A6 would no longer be a second design. The A6 code is tested where its assumption holds (`test_a6_unbiased_under_parallel_trends`). A6 is not changed before G3.

Lowell reviews the table and approves or disputes each score at Checkpoint L4.

G2 signed off (Lowell, 2026-12-6)

## Design-stage revisions

*Lowell made each choice at Checkpoint L5, 2026-12-06, after reading `reports/nsw/figures/design_tables.md` from plan Task 21. Claude recorded the answers. Spec §7.2 allows these revisions until G3 freezes them. No outcome was loaded before any of them.*

- **Seed-stability rule (spec §7.2, step 4).** The rule now counts only NSW men who change status between the two seeds. The limit stays at 5. Comparison men who change status are reported on a separate line. Reason: NSW men define the estimand, and step 3 "changes no estimand" (spec §7.2). Under the first rule, which counted every man, the 1000/1000 fits changed 275 men in R (1 NSW) and 232 in $R_P$ (0 NSW). After one doubling, 2000/2000 changed 195 in R (1 NSW) and 210 in $R_P$ (0 NSW) (*estimate*s). Nearly all are CPS men at the step-3 floor. In R the changes fell at the rate of Monte Carlo noise, so more draws would not have met the first rule in time (*estimate*).
- **BART settings.** `ndpost` = 2,000 and `nskip` = 2,000 per fit, with 4 chains and seeds 20261207 and 20261208, for R and $R_P$. These are the fits from which the committed region files come. This is a change from the 1,000/1,000 default of plan Task 21.
- **Basis, $c$, $q$ and the membership model.** Confirmed unchanged: the §7.2 basis, $c = 0.9$ for CPS-SSA-1, $q = 0.5$ and probit BART.
- **A5's near-treated comparison men (D-3).** N25: the CPS men in R whose posterior-mean BART score is at least the 25th percentile of the retained NSW men's scores. Task 21 counted 142 such men (*estimate*). `a5.predictive_check` and `a5.switch_to_two_part` use this set.

Design stage approved (Lowell, 2026-12-06)
