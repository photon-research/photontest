"""Source-checkout wrapper for the installed ``photontest-example`` command."""

from __future__ import annotations

from photontest.examples.research_journey import run_public_research_journey


def main() -> int:
    from photontest.examples.research_journey import main as installed_main

    import sys

    return installed_main(["research-journey", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
