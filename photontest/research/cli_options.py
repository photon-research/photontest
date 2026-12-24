"""The options a sentence of a report is about, for the command line only.

Results, PhotonDesk and the agent tools read the sentences as the library writes them, without options. The command line
prints them through ``with_options``."""

_SAID = {
    "They can be opened once, with a reason.":
        'Open them once with --open-holdout "REASON". Is this a completely new script under an old name? Start it with --new-project.',
    "Set them aside first.": "Set them aside with --holdout-start DATE.",
    "They are shown again only when that is asked for;": "Pass --reopen (reopen=True) to look again;",
    "To switch it off, set PHOTONTEST_TRIAL_REGISTRY_PATH=off.":
        "To switch it off: --no-trial-log for one run, PHOTONTEST_TRIAL_REGISTRY_PATH=off for all.",
    "Cancelling keeps the answers so far.": "Ctrl+C keeps the answers so far.",
    "Name a symbol of the data as the benchmark.": "Name a symbol of the data with --benchmark SYMBOL.",
    "Name the numbers to move yourself.": "Name them with --vary NAME; photontest.rts_variants.list_numbers(script) lists them.",
    "The data check shows them.": "photontest data check SCRIPT shows them.",
    "the prices do not say which exchange they are from.": "the prices do not say which exchange they are from. Name it: --calendar NYSE.",
    "Pick a Data or Library item": "Name a Data or Library item with --item NAME",
}


def with_options(text: str) -> str:
    for said, option in _SAID.items():
        text = text.replace(said, option)
    return text
