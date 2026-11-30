import numpy as np
import pytest

from dl_final_prj import fast


def test_rust_extension_is_built():
    assert fast.has_rust()


def test_parse_semicolon_table_matches_pandas(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text(
        '"";"MT_001";"MT_002"\n"2011-01-01 00:15:00";0;1,5\n"2011-01-01 00:30:00";2,25;0\n'
    )
    names, stamps, v = fast.parse_semicolon_table(str(p))
    rn, rs, rv = fast.parse_semicolon_table_ref(str(p))
    assert names == rn == ["MT_001", "MT_002"]
    assert stamps == rs
    np.testing.assert_array_equal(v, rv)
    np.testing.assert_array_equal(v, [[0, 1.5], [2.25, 0]])


def test_block_means_rust_equals_numpy():
    rng = np.random.default_rng(0)
    cols = rng.normal(size=(103, 3))
    block = 10
    starts = rng.integers(0, 103 - block + 1, size=(50, 11))
    np.testing.assert_allclose(
        fast.block_means_from_starts(cols, block, starts),
        fast.block_means_from_starts_ref(cols, block, starts),
    )


def test_block_bootstrap_is_deterministic_and_centered():
    cols = np.random.default_rng(1).normal(size=(2000, 2))
    a = fast.block_bootstrap_means(cols, 24, 2000, seed=7)
    b = fast.block_bootstrap_means(cols, 24, 2000, seed=7)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (2000, 2)
    np.testing.assert_allclose(a.mean(0), cols.mean(0), atol=0.01)
    # spread of the bootstrap mean is close to the i.i.d. standard error for white noise
    assert a.std(0) == pytest.approx(cols.std(0) / np.sqrt(2000), rel=0.15)


def test_levenshtein_rust_equals_python():
    a = ["123", "", "4567", "11", "908"]
    b = ["124", "12", "457", "11", "098"]
    np.testing.assert_array_equal(
        fast.levenshtein_batch(a, b), [fast.levenshtein_ref(x, y) for x, y in zip(a, b)]
    )


def test_letterbox_rust_matches_pillow(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    paths = []
    for i, (w, h) in enumerate([(100, 40), (30, 80), (256, 64)]):
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        arr = np.kron(arr[::10, ::10], np.ones((10, 10, 1), np.uint8))[:h, :w]  # smooth-ish blocks
        p = tmp_path / f"{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(str(p))
    crops = np.array([[10, 5, 90, 35], [0, 0, 30, 80], [0, 0, 256, 64]], np.float32)
    for c in (None, crops):
        im, g = fast.letterbox_images(paths, 64, 256, (1, 2, 3), c)
        rim, rg = fast.letterbox_images_ref(paths, 64, 256, [1, 2, 3], c)
        np.testing.assert_allclose(g, rg)
        assert im.shape == (3, 64, 256, 3) and im.dtype == np.uint8
        # same geometry, so the padding region is identical; resampling may differ slightly
        pad_mask = (rim == np.array([1, 2, 3], np.uint8)).all(-1)
        assert ((im == np.array([1, 2, 3], np.uint8)).all(-1) | ~pad_mask).all()
        assert np.abs(im.astype(int) - rim.astype(int)).mean() < 12
    np.testing.assert_allclose(fast.mean_rgb(paths), fast.mean_rgb_ref(paths))


def test_letterbox_stretch_rust_matches_pillow(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(1)
    paths = []
    for i, (w, h) in enumerate([(100, 40), (30, 80), (64, 64), (21, 9)]):
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        arr = np.kron(arr[::6, ::6], np.ones((6, 6, 1), np.uint8))[:h, :w]
        p = tmp_path / f"{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(str(p))
    # inside, partly outside (clamped), the whole image, and a fractional box
    crops = np.array(
        [[10, 5, 90, 35], [-12.5, 30, 41, 95], [0, 0, 64, 64], [2.4, 1.6, 15.2, 8.7]], np.float32
    )
    for c in (None, crops):
        im, g = fast.letterbox_images(paths, 64, 64, (1, 2, 3), c, stretch=True)
        rim, rg = fast.letterbox_images_ref(paths, 64, 64, [1, 2, 3], c, stretch=True)
        np.testing.assert_array_equal(g, rg)  # geometry is exact
        assert im.shape == (4, 64, 64, 3) and im.dtype == np.uint8
        assert np.all(g[:, 3:] == 0)
        np.testing.assert_allclose(g[:, 2], 64 / g[:, 0], rtol=1e-6)
        assert np.abs(im.astype(int) - rim.astype(int)).mean() < 12
    _, g = fast.letterbox_images(paths, 64, 64, (0, 0, 0), crops, stretch=True)
    np.testing.assert_array_equal(g[:, :2], [[80, 30], [30, 50], [64, 64], [14, 8]])
    for (w, h), box, (sw, sh) in zip([(100, 40), (30, 80), (64, 64), (21, 9)], crops, g[:, :2]):
        left, top, right, bottom = fast.clamp_box(box, w, h)
        assert (right - left, bottom - top) == (sw, sh)


def test_pearson_and_sentinel_hand_examples():
    import numpy as np

    from dl_final_prj.metrics import pearson_r2, regression_report, sentinel_report

    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(pearson_r2(y, 2 * y + 5) - 1.0) < 1e-12  # scale and bias do not matter
    assert regression_report(y, 2 * y + 5)["R2"] < 0  # R2 does
    # "123" predicted as "12" scores (3 vs 10), "9" predicted as "98" scores (10 vs 8)
    rep = sentinel_report(["123", "9"], ["12", "98"])
    assert rep["n_positions"] == 5.0
    sse = 0 + 0 + (3 - 10) ** 2 + 0 + (10 - 8) ** 2
    u = np.array([1, 2, 3, 9, 10.0])
    assert abs(rep["RMSE"] - np.sqrt(sse / 5)) < 1e-12
    assert abs(rep["R2"] - (1 - sse / np.sum((u - u.mean()) ** 2))) < 1e-12
    perfect = sentinel_report(["123", "9"], ["123", "9"])
    assert perfect["RMSE"] == 0.0 and perfect["R2"] == 1.0
