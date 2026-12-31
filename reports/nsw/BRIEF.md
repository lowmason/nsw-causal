# NSW benchmark: one-page brief

Designed and directed by Lowell Mason; implemented with Claude Code. Design decisions, predictions and the blinded statement are Lowell's own.

The A5 shift analysis (plan 10) was implemented with OpenAI Codex.

## The question

The National Supported Work (NSW) program gave job-seekers a supervised job for 9 to 18 months. The men studied here were in it during 1976 and 1977. A lottery decided who got a place. So the program's effect on 1978 earnings is known from a fair comparison: the men who won the lottery against the men who lost it.

This project asks a harder question. Suppose there had been no lottery. An analyst could compare NSW men with similar men from a national survey (the Current Population Survey, matched to Social Security earnings). Would that comparison give the right answer? And would the analyst know whether to trust it?

## How the project tested this

1. Before any 1978 earnings were looked at, every method and rule was fixed in writing. Lowell made and signed off each design decision.
2. The survey comparison ran first, without the lottery's answer.
3. Lowell then wrote down what he would tell a decision-maker. This is the [blinded statement](BLINDED_STATEMENT.md).
4. Only then was the lottery's answer opened and compared.

All comparisons use the same group of NSW men: the 154 program men who have similar men in the survey. The 31 program men left out all had no earnings in 1974 and 1975.

## The answer

The survey comparison came close to the lottery's answer for these men. All figures are statistical estimates, in 1982 dollars.

- **The lottery's answer:** the program raised 1978 earnings by about \$2,037 per man. The 95% range is \$593 to \$3,624.
- **The survey comparison:** about \$1,925 per man, with a 95% range of \$371 to \$3,553.
- **The gap:** −\$112. Its 95% range is −\$1,259 to \$1,050. The test uses the 90% range, −\$1,071 to \$899, which lies inside the margin of ±\$3,400 that was set in advance. The margin is half the program's cost per trainee. So the verdict is "agrees within the margin".
- **A second method,** which compares changes in earnings rather than levels, also agrees within the margin. Its gap is \$193.

## How far to trust it

- **Agreement here is not proof.** The survey comparison works only if the survey men and the NSW men differ in nothing that matters beyond the recorded facts. No data can prove that. Without the lottery, nobody could have known that the answer was close.
- **The warning signs were real.** A check on 1975 earnings, before the program, did not pass and did not fail. A small hidden difference between the groups would have been enough to make the survey result uncertain in sign. A small error in the method's model would do the same. A later, *exploratory* reading of the check is "detected difference" ([report](REPORT.md), "The placebo").
- **The answer is narrow.** It covers one year of earnings, for men like the 154 kept. It says nothing about the men left out or about later years.
- **A second survey gives a weaker check.** The same method was run on a second survey (PSID-1) after the lottery answer was known. It again came within the tolerance of the lottery answer on its own group of men. Its warning check on 1975 earnings gave no verdict, because too many of its repeated fits failed. That check is withheld, not passed.
- **A different sample gives a weaker answer.** After the review, the method was rerun on LaLonde's original, larger group of program men, which lacks 1974 earnings. There the survey method fell about \$1,400 short of that group's lottery answer, more than chance explains, though still inside the margin. The method that compares changes in earnings came within about \$440, with a wide range. So the close answer above is fragile. This does not show that the second method is more reliable. This check was added after Lowell's main review, and he approved it separately.

## Beside earlier work

Imbens and Xu (2025) studied the same data with a similar design. They kept a slightly different group of men: 163 program men, each paired with one survey man. So their figures describe a different group, and the two studies are set side by side, not subtracted.

- **The same direction.** Most of their survey methods also fell a few hundred dollars short of the lottery's answer for their group. Their lottery answer was about \$1,911. They also warn that this sample recovers the lottery's answer unusually well. The close answer here carries the same warning.
- **The same warning, judged by a different rule.** Their check on 1975 earnings found a gap that was too large to be chance, and they read it as a failure. This project's check found a similar gap. Its rule, set in advance, compared the gap with a margin, so it gave no verdict. Under their rule, this project's check would also fail. The *exploratory* second reading agrees with them.
- **The second survey.** Both studies found the survey estimates negative beside a lottery answer near zero. Imbens and Xu say the methods fail there. This project's verdict was "agrees within the margin" only because the margin is wide.

## Added later

After the main review, *exploratory* checks were added: other estimates, other ways to measure uncertainty, a second group of men and a simulation of the whole method. None changes the verdicts above. In the simulation, the main method raised a false alarm about 5% of the time where its assumption held ([table](sim/stage6/TABLE.md); [report](REPORT.md), "The whole pipeline under simulation").

Full details and sources: [the report](REPORT.md).
