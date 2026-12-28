import pytest

from blindspot.phantom import make_head


@pytest.fixture(scope="session")
def head():
    return make_head(3)


@pytest.fixture(scope="session")
def small_head():
    """The same kind of head on a coarser grid, for tests that plant many bleeds."""
    return make_head(3, shape=(30, 68, 68), spacing=(5.0, 3.0, 3.0))
