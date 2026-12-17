"""Setuptools package map for PhotonTest's two intentional Python source roots."""

from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Ship the single canonical RTS guide beside its MCP consumer."""

    def run(self):
        super().run()
        self.mkpath(str(Path(self.build_lib) / "photontest_mcp"))
        self.copy_file(
            str(Path(__file__).parent / "docs" / "RTS_LANGUAGE.md"),
            str(Path(self.build_lib) / "photontest_mcp" / "RTS_LANGUAGE.md"),
        )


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
