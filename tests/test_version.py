import importlib.metadata

import probpipe


def test_version_matches_package_metadata() -> None:
    assert probpipe.__version__ == importlib.metadata.version("probpipe")
