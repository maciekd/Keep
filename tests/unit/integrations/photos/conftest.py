import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def bsd_lstat():
    """`os.lstat` as macOS answers it: PhotoProcessor reads `st_flags` for the dataless bit of
    an iCloud placeholder, a field only a BSD's stat result has. The files of these tests are
    plain ones, so the flags are whatever the real system says — none where it has no such field."""
    real = os.lstat

    def lstat(path, *args, **kwargs):
        st = real(path, *args, **kwargs)
        return SimpleNamespace(st_flags=getattr(st, "st_flags", 0), st_size=st.st_size, st_mode=st.st_mode)

    with patch("integrations.photos.PhotoProcessor.os.lstat", lstat):
        yield
