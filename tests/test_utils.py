"""Tests for yololabeler.utils: image orientation, image names and font loading."""

import ctypes
import ctypes.util
import io
import struct
import sys
import tkinter as tk
from types import SimpleNamespace
from unittest import mock

import pytest
from damaged_png import png, png_with, png_with_orientation
from PIL import Image

from yololabeler import utils
from yololabeler.utils import auto_orient_image, is_image_file, oriented_size

RED = (255, 0, 0)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)


def make_image(orientation=None, size=(4, 2), extra_exif=None):
    """Build a 4x2 PNG (red top-left, green top-right) with optional EXIF."""
    img = Image.new("RGB", size, WHITE)
    img.putpixel((0, 0), RED)
    img.putpixel((size[0] - 1, 0), GREEN)
    buf = io.BytesIO()
    if orientation is None and extra_exif is None:
        img.save(buf, format="PNG")
    else:
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        if extra_exif:
            exif.update(extra_exif)
        img.save(buf, format="PNG", exif=exif)
    buf.seek(0)
    return Image.open(buf)


def corner(img, x, y):
    return img.convert("RGB").load()[x, y]


def error_name(value):
    """Name a test case after the error its image raises, not after the image's bytes."""
    return "image" if isinstance(value, bytes) else value.__name__


# ── auto_orient_image: images without usable EXIF ───────────────────────────


class TestAutoOrientNoExif:
    def test_plain_image_returned_unchanged(self):
        img = Image.new("RGB", (10, 20))
        result = auto_orient_image(img)
        assert result is img
        assert result.size == (10, 20)

    def test_file_without_exif_block(self):
        img = make_image(orientation=None)
        result = auto_orient_image(img)
        assert result is img
        assert result.size == (4, 2)

    def test_exif_without_orientation_tag(self):
        img = make_image(orientation=None, extra_exif={271: "TestCamera"})
        result = auto_orient_image(img)
        assert result is img
        assert result.size == (4, 2)

    def test_unknown_orientation_value_ignored(self):
        img = make_image(orientation=99)
        result = auto_orient_image(img)
        assert result.size == (4, 2)
        assert corner(result, 0, 0) == RED
        assert corner(result, 3, 0) == GREEN

    @pytest.mark.parametrize(
        ("data", "error"),
        [
            (png_with(b"eXIf", b"MM\0*"), struct.error),
            (png_with(b"eXIf", b"x"), SyntaxError),
            (png_with(b"tEXt", b"xmp\0x"), TypeError),
            (
                png_with(b"tEXt", b"Raw profile type exif\0\n\n\nzz"),
                ValueError,
            ),
        ],
        ids=error_name,
    )
    def test_unreadable_exif_leaves_the_image_as_it_is_and_warns(
        self, data, error, capsys
    ):
        with pytest.raises(error):
            Image.open(io.BytesIO(data)).getexif()
        img = Image.open(io.BytesIO(data))
        img.load()
        assert auto_orient_image(img) is img
        assert capsys.readouterr().out.startswith(
            "Warning: Could not read EXIF orientation: "
        )


# ── auto_orient_image: orientations that keep the aspect ratio ──────────────


class TestAutoOrientUpright:
    def test_orientation_1_is_a_no_op(self):
        result = auto_orient_image(make_image(1))
        assert result.size == (4, 2)
        assert corner(result, 0, 0) == RED
        assert corner(result, 3, 0) == GREEN

    def test_orientation_2_mirrors_horizontally(self):
        result = auto_orient_image(make_image(2))
        assert result.size == (4, 2)
        assert corner(result, 0, 0) == GREEN
        assert corner(result, 3, 0) == RED

    def test_orientation_3_rotates_180(self):
        result = auto_orient_image(make_image(3))
        assert result.size == (4, 2)
        assert corner(result, 3, 1) == RED
        assert corner(result, 0, 1) == GREEN

    def test_orientation_4_mirrors_vertically(self):
        result = auto_orient_image(make_image(4))
        assert result.size == (4, 2)
        assert corner(result, 0, 1) == RED
        assert corner(result, 3, 1) == GREEN


# ── auto_orient_image: orientations that swap width and height ──────────────


class TestAutoOrientTransposed:
    def test_orientation_5_transposes(self):
        """Mirror horizontal + rotate 270 CW is a main-diagonal flip (x, y) -> (y, x)."""
        result = auto_orient_image(make_image(5))
        assert result.size == (2, 4)
        assert corner(result, 0, 0) == RED
        assert corner(result, 0, 3) == GREEN

    def test_orientation_6_rotates_90_clockwise(self):
        result = auto_orient_image(make_image(6))
        assert result.size == (2, 4)
        assert corner(result, 1, 0) == RED
        assert corner(result, 1, 3) == GREEN

    def test_orientation_7_transverses(self):
        """Mirror horizontal + rotate 90 CW is an anti-diagonal flip."""
        result = auto_orient_image(make_image(7))
        assert result.size == (2, 4)
        assert corner(result, 1, 3) == RED
        assert corner(result, 1, 0) == GREEN

    def test_orientation_8_rotates_90_counterclockwise(self):
        result = auto_orient_image(make_image(8))
        assert result.size == (2, 4)
        assert corner(result, 0, 3) == RED
        assert corner(result, 0, 0) == GREEN

    def test_transposed_result_is_a_new_image(self):
        img = make_image(6)
        result = auto_orient_image(img)
        assert result is not img


# ── oriented_size ───────────────────────────────────────────────────────────


class TestOrientedSize:
    def test_no_exif(self, tmp_path):
        p = tmp_path / "a.jpg"
        Image.new("RGB", (40, 20)).save(p)
        assert oriented_size(p) == (40, 20, 1)

    def test_rotated_swaps_dimensions(self, tmp_path):
        p = tmp_path / "a.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (40, 20)).save(p, exif=exif)
        assert oriented_size(p) == (20, 40, 6)

    @pytest.mark.parametrize(
        ("data", "error"),
        [
            (png_with(b"iCCP", b"a\0"), IndexError),
            (png()[:45], OSError),
            (
                png_with_orientation(11, 1, struct.pack(">f", float("inf"))),
                OverflowError,
            ),
            (png_with(b"eXIf", b"MM\0*"), struct.error),
            (png_with(b"eXIf", b"x"), SyntaxError),
            (png_with(b"tEXt", b"xmp\0x"), TypeError),
            (png_with_orientation(7, 1, b"\xff\0\0\0"), ValueError),
        ],
        ids=error_name,
    )
    def test_an_unreadable_orientation_counts_as_upright(
        self, data, error, tmp_path
    ):
        p = tmp_path / "a.png"
        p.write_bytes(data)
        with Image.open(p) as img, pytest.raises(error):
            int(img.getexif().get(274, 1))
        assert oriented_size(p) == (4, 2, 1)


# ── fonts ───────────────────────────────────────────────────────────────────


class TestLoadCustomFonts:
    @pytest.fixture(autouse=True)
    def not_loaded(self, monkeypatch):
        monkeypatch.setattr(utils, "_CUSTOM_FONT_LOADED", False)

    def test_windows_without_the_font_function_loads_none(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(
            ctypes,
            "windll",
            SimpleNamespace(gdi32=SimpleNamespace()),
            raising=False,
        )
        assert utils._load_custom_fonts() is False

    def test_macos_without_the_font_library_loads_none(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(sys, "platform", "darwin")
        missing = str(tmp_path / "CoreText")
        monkeypatch.setattr(ctypes.util, "find_library", lambda _name: missing)
        assert utils._load_custom_fonts() is False

    def test_macos_without_the_font_functions_loads_none(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(
            ctypes.util, "find_library", lambda _name: "CoreText"
        )
        monkeypatch.setattr(
            ctypes.cdll, "LoadLibrary", lambda _path: SimpleNamespace()
        )
        assert utils._load_custom_fonts() is False

    def test_macos_with_an_undecodable_install_path_loads_none(
        self, monkeypatch
    ):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(
            ctypes.util, "find_library", lambda _name: "CoreText"
        )
        monkeypatch.setattr(
            ctypes.cdll, "LoadLibrary", lambda _path: mock.MagicMock()
        )
        monkeypatch.setattr(
            utils, "_existing_font_paths", lambda: ["/\udcff/Archivo.ttf"]
        )
        assert utils._load_custom_fonts() is False


class TestGetFontFamily:
    @pytest.fixture(autouse=True)
    def not_loaded(self, monkeypatch):
        monkeypatch.setattr(utils, "_CUSTOM_FONT_LOADED", False)

    def test_without_a_window_the_tk_default_is_named(self, monkeypatch):
        monkeypatch.setattr(tk, "_default_root", None)
        assert utils._get_font_family() == "TkDefaultFont"

    def test_when_tk_cannot_list_fonts_the_tk_default_is_named(
        self, monkeypatch
    ):
        # An interpreter without Tk has no font command.
        monkeypatch.setattr(tk, "_default_root", tk.Tcl())
        assert utils._get_font_family() == "TkDefaultFont"


# ── is_image_file ────────────────────────────────────────────────────────────


class TestIsImageFile:
    def test_accepts_known_extensions(self):
        for name in ("a.png", "b.JPG", "c.jpeg", "d.bmp", "e.tif", "f.TIFF"):
            assert is_image_file(name)

    def test_rejects_other_extensions(self):
        assert not is_image_file("readme.txt")
        assert not is_image_file("notes.json")

    def test_rejects_macos_appledouble_files(self):
        assert not is_image_file("._IMG_0001.jpg")

    def test_rejects_dotfiles(self):
        assert not is_image_file(".DS_Store")
        assert not is_image_file(".hidden.png")
