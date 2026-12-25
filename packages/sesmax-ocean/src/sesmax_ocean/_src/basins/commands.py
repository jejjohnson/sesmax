"""The command line ``sesmax-ocean``: the data of real basins, through DVC.

No bundles are hosted: whoever runs this has a DVC remote of their own. The commands
run in the directory of the package's ``dvc.yaml``.

Moved from somax 9cb19b3: ``somax/_src/cli/_data.py``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

from cyclopts import App, Parameter
from loguru import logger

from sesmax_ocean._src.basins.bundle import BASINS, placeholder_bundle, write_bundle


#: The names of `BASINS`, which the command line lists.
BasinName = Literal["gulf_stream", "med_sea", "north_atlantic", "southern_ocean"]

#: The name of the DVC remote.
REMOTE = "sesmax-data"
#: ``scheme of a URL -> extra of dvc that reads it``.
_EXTRAS = {"azure": "azure", "gdrive": "gdrive", "gs": "gs", "s3": "s3"}

app = App(name="sesmax-ocean", help="The data of real basins.")
data = App(name="data", help="Fetch and build the bundles of the basins, with DVC.")
app.command(data)

Name = Annotated[BasinName, Parameter(help="The basin.")]


def bundle_path(name: str) -> Path:
    """Where the bundle of a basin is, from the directory of ``dvc.yaml``.

    Examples:
        >>> from sesmax_ocean._src.basins.commands import bundle_path
        >>> bundle_path("med_sea").as_posix()
        'data/basin/med_sea.zarr'
    """
    return Path("data") / "basin" / f"{name}.zarr"


@data.command
def init(
    url: Annotated[
        str | None,
        Parameter(
            help="gdrive://<folder-id>, s3://<bucket>/<key>, gs://<bucket>/<key>, "
            "azure://<container>/<path>, or an absolute path. Without it, the Azure "
            "folder that AZURE_STORAGE_CONTAINER and AZURE_STORAGE_FOLDER name."
        ),
    ] = None,
    *,
    force: Annotated[
        bool, Parameter(help="Replace the remote if there is one.")
    ] = False,
) -> None:
    """Set the DVC remote the bundles are in, for this checkout alone.

    Examples:
        From a shell, in the directory of ``dvc.yaml``::

            $ sesmax-ocean data init s3://my-bucket/sesmax

        In the Azure folder of the environment, under ``sesmax/dvc``::

            $ sesmax-ocean data init
    """
    if url is None:
        url = _azure_url()
    scheme, separator, _ = url.partition("://")
    if separator and scheme not in _EXTRAS:
        raise SystemExit(f"unknown scheme {scheme!r}; known: {sorted(_EXTRAS)}")
    if not separator and not Path(url).is_absolute():
        raise SystemExit(f"neither a URL nor an absolute path: {url!r}")
    flags = ["--force"] if force else []
    _dvc("remote", "add", "--local", "--default", *flags, REMOTE, url)
    logger.info("the remote {} is {}", REMOTE, url)
    if separator:
        logger.info("if DVC misses a package: pip install 'dvc[{}]'", _EXTRAS[scheme])


@data.command
def fetch(basin: Name) -> None:
    """Get the bundle of a basin from the remote.

    Examples:
        From a shell::

            $ sesmax-ocean data fetch med_sea
    """
    _need_remote()
    _dvc("pull", str(bundle_path(basin)))
    logger.info("fetched {}", bundle_path(basin))


@data.command
def build(
    basin: Name,
    *,
    force: Annotated[bool, Parameter(help="Even if DVC finds nothing new.")] = False,
    push: Annotated[bool, Parameter(help="Send the bundle to the remote.")] = False,
) -> None:
    """Build the bundle of a basin, a stage of ``dvc.yaml``.

    Examples:
        From a shell, sending the bundle to the remote as well::

            $ sesmax-ocean data build gulf_stream --push
    """
    if push:
        _need_remote()
    _dvc("repro", *(["--force"] if force else []), f"build-basin@{basin}")
    logger.info("built {}", bundle_path(basin))
    if push:
        _dvc("push", str(bundle_path(basin)))
        logger.info("pushed {}", bundle_path(basin))


@data.command
def status() -> None:
    """Show the remote, and which bundles are here.

    Examples:
        From a shell::

            $ sesmax-ocean data status
    """
    url = _remote_url()
    print(f"remote: {url or 'none, see sesmax-ocean data init'}")
    for name in sorted(BASINS):
        mark = "x" if (bundle_path(name) / "zarr.json").is_file() else " "
        print(f"  [{mark}] {name}")


@data.command
def write(
    basin: Name,
    *,
    out: Annotated[Path | None, Parameter(help="Where to, a .zarr store.")] = None,
    nx: Annotated[int | None, Parameter(help="Cells in longitude.")] = None,
    ny: Annotated[int | None, Parameter(help="Cells in latitude.")] = None,
    min_depth: Annotated[float, Parameter(help="Smallest wet depth (m).")] = 20.0,
) -> None:
    """Write a placeholder of a basin, in place of the bundle that is there.

    Examples:
        From a shell, a small bundle in a store of one's own::

            $ sesmax-ocean data write med_sea --out /tmp/med_sea.zarr --nx 32 --ny 16
    """
    bundle = placeholder_bundle(basin, nx=nx, ny=ny, min_depth=min_depth)
    logger.info("wrote {}", write_bundle(bundle, out or bundle_path(basin)))


def _run(*args: str, capture: bool = False) -> subprocess.CompletedProcess[str]:
    if shutil.which("dvc") is None:
        raise SystemExit("dvc is not on PATH: pip install dvc")
    return subprocess.run(
        ["dvc", *args], check=False, capture_output=capture, text=True
    )


def _dvc(*args: str) -> None:
    """Run DVC, and stop if it fails."""
    code = _run(*args).returncode
    if code != 0:
        raise SystemExit(f"dvc {' '.join(args)} failed (exit {code})")


def _remote_url() -> str | None:
    """The URL of the remote, or ``None`` if there is none.

    Not from ``dvc remote list``, which wraps a long one.
    """
    if _run("root", capture=True).returncode != 0:
        raise SystemExit("not in a DVC repository: run this in a checkout of sesmax")
    found = _run("config", f"remote.{REMOTE}.url", capture=True)
    return found.stdout.strip() if found.returncode == 0 else None


def _azure_url() -> str:
    """Where sesmax keeps its data in the Azure folder that the environment names.

    DVC reads the account and the token from the environment too, so that neither is
    written to a file.
    """
    container = os.environ.get("AZURE_STORAGE_CONTAINER", "").strip("/")
    folder = os.environ.get("AZURE_STORAGE_FOLDER", "").strip("/")
    if not container or not folder:
        raise SystemExit(
            "give a URL, or set AZURE_STORAGE_CONTAINER and AZURE_STORAGE_FOLDER"
        )
    return f"azure://{container}/{folder}/sesmax/dvc"


def _need_remote() -> None:
    if _remote_url() is None:
        raise SystemExit(f"no DVC remote {REMOTE!r}: run sesmax-ocean data init <url>")


def main() -> None:
    """Entry point of the console script.

    Examples:
        From a shell::

            $ sesmax-ocean data --help
    """
    sys.exit(app() or 0)
