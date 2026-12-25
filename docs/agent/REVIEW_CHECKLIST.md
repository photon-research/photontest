# Review a strategy before you report it

Ten checks for an agent, each with the command that gives the evidence. The reasons are in
[Research discipline](AGENTS.md#research-discipline-recommended-practices). Report every line as **checked** (with the number),
**look closer** (with the reason) or **not checked** (with the reason). A check that ran is evidence for its question only.

| # | Question | Evidence | It does not show |
|---|---|---|---|
| 1 | Does the run stand on the right core and data? | `photontest doctor`; `photontest -test SCRIPT --core rust_only --json`: `core_path` is `rust`; the data's file, first and last day | That the prices are right |
| 2 | Does a rule read the future? | `photontest -check SCRIPT`; `photontest signal SCRIPT` (it compares with a cut copy of the data); in `robust`, "The same holdings, later": a result that is gone a day later | When a column you were given became known. Ask its owner |
| 3 | Is a RealTest script imported whole? | `photontest rt-audit SCRIPT` and the import notes of the run | That both programs fill alike |
| 4 | Do ended symbols and index members of the time count? | The symbols whose prices end before the data do, and the membership column. None that ended in a long stock test: say so | |
| 5 | Are costs in it, and how much more can it carry? | `robust`, "Higher costs", with the times the account is bought and sold a year | Borrowing fees, dividends and funding stay as written |
| 6 | Is it more than the market? | `robust`, "Market exposure": the benchmark, and the benchmark held as much | Other markets or factors |
| 7 | Does it rest on a few trades, one symbol or one year? | `robust`, "Without the best five trades"; the number of trades | |
| 8 | Did the search make the result? | The line "tries of this script" of a run; `robust`, "Sensitivity to these settings" and "Its numbers, chosen by the past" | Tries on another computer or in your head |
| 9 | Does it hang on one day? | `robust`, "Another day of the month or week" and "The same holdings, later" | |
| 10 | Can it be traded at the size meant? | `robust`, "How much money fits?" | The price at the open or the close |

`robust` is one command: `photontest robust SCRIPT --json`, or the agent tool `robustness_report`. Read its `conclusion` first, one line per question, then the answers behind each "look closer".

- **Days set aside:** say whether there are any. Never open them as a part of a review; the owner does that, once.
- **Do not add the lines up to a grade.** Name the weakest one first.
- **Do not repair the strategy during the review.** A changed rule is another try, and it starts the checks again.
