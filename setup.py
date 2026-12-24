"""Setuptools package map for PhotonTest's two intentional Python source roots."""

from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


# The complete example scripts of the PhotonDesk Library (MANIFEST.in lists them too).
LIBRARY_SCRIPTS = ("books/complete_demo.rts", "books/core_satellite.rts", "demo/demo_long.rts", "demo/demo_short.rts")


class BuildPy(build_py):
    """Ship the RTS guide beside its MCP consumer and the Library's scripts in ``photontest/examples/rts``."""

    def run(self):
        super().run()
        self.mkpath(str(Path(self.build_lib) / "photontest_mcp"))
        self.copy_file(
            str(Path(__file__).parent / "docs" / "RTS_LANGUAGE.md"),
            str(Path(self.build_lib) / "photontest_mcp" / "RTS_LANGUAGE.md"),
        )
        library = Path(self.build_lib) / "photontest" / "examples" / "rts"
        self.mkpath(str(library))
        for name in LIBRARY_SCRIPTS:
            script = Path(__file__).parent / "examples" / "rts" / name
            self.copy_file(str(script), str(library / script.name))


core_packages = find_packages(
    ".",
    include=["photontest*", "photontest_agent*", "photontest_mcp*", "photontest_bootstrap*"],
    exclude=["photontest_live*"],
)
desk_packages = find_packages("photondesk/backend", include=["photondesk*"])

setup(
    packages=core_packages + desk_packages,
    cmdclass={"build_py": BuildPy},
    package_dir={"photondesk": "photondesk/backend/photondesk"},
)
