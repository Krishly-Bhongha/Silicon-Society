import numpy as np
import pytest

from silsoc import _core


def test_cpp_module_loads():
    info = _core.build_info()
    assert info.startswith("silsoc C++")
    assert "Release" in info


def test_zero_copy_fill_writes_into_numpy_memory():
    buf = np.zeros(8, dtype=np.float32)
    ptr_before = buf.ctypes.data
    _core.fill_iota(buf, 3.0)
    assert buf.ctypes.data == ptr_before  # same memory, not a copy
    np.testing.assert_array_equal(buf, np.arange(3, 11, dtype=np.float32))


def test_zero_copy_rejects_wrong_dtype():
    # float64 must be refused rather than silently copied (a silent copy would
    # mean C++ writes go nowhere).
    with pytest.raises(TypeError):
        _core.fill_iota(np.zeros(4, dtype=np.float64))
