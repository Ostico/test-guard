# pyright: reportPrivateUsage=false
"""Coverage normalizer behaviour that mutation testing showed is not pinned yet.

Covers format detection edge cases, Windows and container path handling,
path extraction per report format, LCOV decoding and the container-prefix
warning the user sees.
"""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from src.coverage_normalizer import (
    CoverageFormat,
    _extract_clover_paths,
    _is_absolute_path,
    detect_format,
    detect_path_prefix,
    extract_reported_files,
    normalize_coverage_file,
)


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return str(path)


def _cobertura(*classes: str, sources: str = "") -> str:
    body = "".join(f'<class name="c" filename="{c}"><lines/></class>' for c in classes)
    return (
        '<?xml version="1.0" ?><coverage version="7"><sources>'
        f"{sources}</sources><packages><package name=\".\"><classes>{body}"
        "</classes></package></packages></coverage>"
    )


class TestFormatDetection:
    def test_jacoco_package_without_sourcefile_is_not_jacoco(self, tmp_path):
        path = _write(tmp_path, "r.xml", '<report name="x"><package name="a"/></report>')
        assert detect_format(path) == CoverageFormat.UNKNOWN

    def test_report_without_any_package_is_unknown(self, tmp_path):
        path = _write(tmp_path, "r.xml", '<report name="x"/>')
        assert detect_format(path) == CoverageFormat.UNKNOWN

    def test_report_root_with_a_packages_child_is_not_cobertura(self, tmp_path):
        path = _write(tmp_path, "r.xml", '<report name="x"><packages/></report>')
        assert detect_format(path) == CoverageFormat.UNKNOWN


class TestAbsolutePathRecognition:
    @pytest.mark.parametrize("path", ["/var/www/a.py", "C:/work/a.py", "C:\\work\\a.py", "C:/"])
    def test_posix_and_windows_drive_paths_are_absolute(self, path):
        assert _is_absolute_path(path) is True

    @pytest.mark.parametrize("path", ["ab/c.py", "ab\\c.py", "src/a.py", "C:", "C:x", "a"])
    def test_relative_paths_are_not_absolute(self, path):
        assert _is_absolute_path(path) is False


class TestPathPrefixDetection:
    def test_relative_path_with_a_slash_in_third_position_is_not_a_container_prefix(self):
        assert detect_path_prefix(["ab/c.py"], ["c.py"]) == ""

    def test_windows_drive_path_with_forward_slashes_yields_the_checkout_prefix(self):
        assert detect_path_prefix(["C:/work/app/src/a.js"], ["src/a.js"]) == "C:/work/app/"

    def test_windows_drive_path_with_backslashes_yields_the_checkout_prefix(self):
        paths = ["D:\\work\\app\\src\\a.js"]
        assert detect_path_prefix(paths, ["src/a.js"]) == "D:\\work\\app\\"


class TestCloverPathExtraction:
    @staticmethod
    def _paths(xml: str) -> list[str]:
        return _extract_clover_paths(ET.fromstring(xml))  # noqa: S314

    def test_relative_name_is_returned_as_is(self):
        assert self._paths('<coverage><project><file name="src/a.js"/></project></coverage>') == [
            "src/a.js"
        ]

    def test_relative_path_attribute_is_used_when_there_is_no_name(self):
        assert self._paths('<coverage><project><file path="src/a.js"/></project></coverage>') == [
            "src/a.js"
        ]

    def test_absolute_path_attribute_wins_over_a_basename_in_name(self):
        xml = '<coverage><project><file name="a.js" path="/app/src/a.js"/></project></coverage>'
        assert self._paths(xml) == ["/app/src/a.js"]

    def test_file_with_neither_name_nor_path_contributes_nothing(self):
        assert self._paths("<coverage><project><file/></project></coverage>") == []


class TestCoberturaReportedPaths:
    def test_source_root_trailing_slash_does_not_double_the_separator(self, tmp_path):
        path = _write(
            tmp_path, "c.xml", _cobertura("main.py", sources="<source>/work/src/</source>")
        )
        assert extract_reported_files(path) == {"main.py", "/work/src/main.py"}

    def test_empty_source_root_is_ignored(self, tmp_path):
        path = _write(tmp_path, "c.xml", _cobertura("main.py", sources="<source/>"))
        assert extract_reported_files(path) == {"main.py"}

    def test_windows_source_root_is_converted_to_forward_slashes(self, tmp_path):
        path = _write(
            tmp_path, "c.xml", _cobertura("main.py", sources="<source>C:\\work\\src</source>")
        )
        assert extract_reported_files(path) == {"main.py", "C:/work/src/main.py"}

    def test_windows_filename_is_converted_to_forward_slashes(self, tmp_path):
        path = _write(tmp_path, "c.xml", _cobertura("pkg\\mod.py"))
        assert extract_reported_files(path) == {"pkg/mod.py"}

    def test_relative_classes_after_an_absolute_one_are_still_reported(self, tmp_path):
        path = _write(
            tmp_path,
            "c.xml",
            _cobertura("/abs/a.py", "b.py", sources="<source>/root</source>"),
        )
        assert extract_reported_files(path) == {"/abs/a.py", "b.py", "/root/b.py"}


class TestJacocoReportedPaths:
    @staticmethod
    def _report(package_attrs: str, sourcefile_attrs: str = 'name="Bar.java"') -> str:
        return (
            f"<report name='x'><package {package_attrs}><sourcefile {sourcefile_attrs}/>"
            "</package></report>"
        )

    def test_package_slashes_around_the_name_are_trimmed(self, tmp_path):
        path = _write(tmp_path, "j.xml", self._report('name="/com/foo/"'))
        assert extract_reported_files(path) == {"com/foo/Bar.java"}

    def test_package_without_a_name_reports_the_bare_source_file(self, tmp_path):
        path = _write(tmp_path, "j.xml", self._report(""))
        assert extract_reported_files(path) == {"Bar.java"}

    def test_windows_package_separators_are_converted(self, tmp_path):
        path = _write(tmp_path, "j.xml", self._report('name="com\\foo"'))
        assert extract_reported_files(path) == {"com/foo/Bar.java"}

    def test_source_file_without_a_name_is_skipped(self, tmp_path):
        path = _write(tmp_path, "j.xml", self._report('name="com/foo"', sourcefile_attrs=""))
        assert extract_reported_files(path) == set()


class TestLcovReportedPaths:
    def test_undecodable_bytes_elsewhere_in_the_file_do_not_hide_the_sources(self, tmp_path):
        path = tmp_path / "lcov.info"
        path.write_bytes(b"TN:\xff\xfe\nSF:src/a.py\nend_of_record\nSF:src/b.py\nend_of_record\n")
        assert extract_reported_files(str(path)) == {"src/a.py", "src/b.py"}

    def test_utf8_source_paths_are_read_intact(self, tmp_path):
        path = tmp_path / "lcov.info"
        path.write_bytes("SF:src/café.py\nend_of_record\n".encode())
        assert extract_reported_files(str(path)) == {"src/café.py"}

    def test_windows_separators_are_converted(self, tmp_path):
        path = tmp_path / "lcov.info"
        path.write_text("SF:src\\win\\a.py\nend_of_record\n", encoding="utf-8")
        assert extract_reported_files(str(path)) == {"src/win/a.py"}


class TestCoberturaContainerPrefix:
    _ABSOLUTE = "/var/www/app/src/a.py"

    def test_class_without_a_filename_does_not_break_prefix_stripping(self, tmp_path):
        xml = (
            '<?xml version="1.0" ?><coverage><packages><package name="."><classes>'
            f'<class name="a" filename="{self._ABSOLUTE}"><lines/></class>'
            '<class name="nofile"><lines/></class>'
            "</classes></package></packages></coverage>"
        )
        result = normalize_coverage_file(_write(tmp_path, "c.xml", xml), ["src/a.py"])
        try:
            filenames = [c.get("filename") for c in ET.parse(result).findall(".//class")]  # noqa: S314
        finally:
            if not result.endswith("c.xml"):
                os.unlink(result)
        assert filenames == ["src/a.py", None]

    @pytest.mark.parametrize(
        "filename", ["C:/work/app/src/a.py", "C:\\work\\app\\src\\a.py"]
    )
    def test_windows_runner_drive_prefix_is_stripped(self, tmp_path, filename):
        path = _write(tmp_path, "c.xml", _cobertura(filename))
        result = normalize_coverage_file(path, ["src/a.py"])
        try:
            assert result != path
            (clazz,) = ET.parse(result).findall(".//class")  # noqa: S314
            assert clazz.get("filename", "").startswith("src")
        finally:
            os.unlink(result)

    def test_warning_counts_only_the_filenames_that_lost_the_prefix(self, tmp_path, capsys):
        path = _write(tmp_path, "c.xml", _cobertura(self._ABSOLUTE, "already/relative.py"))
        result = normalize_coverage_file(path, ["src/a.py"])
        os.unlink(result)
        out = capsys.readouterr().out
        assert "stripped prefix '/var/www/app/'" in out
        assert "from 1 filename(s) in c.xml" in out

    def test_rewritten_report_is_a_complete_xml_document(self, tmp_path):
        path = _write(tmp_path, "c.xml", _cobertura(self._ABSOLUTE))
        result = normalize_coverage_file(path, ["src/a.py"])
        try:
            text = Path(result).read_text(encoding="utf-8")
        finally:
            os.unlink(result)
        assert text.startswith("<?xml")


class TestCloverRewriteOutput:
    def test_rewritten_clover_report_is_a_complete_xml_document(self, tmp_path):
        xml = (
            '<?xml version="1.0"?><coverage><project>'
            '<file name="/var/www/app/lib/A.php"><line num="1" type="stmt" count="1"/></file>'
            "</project></coverage>"
        )
        path = _write(tmp_path, "clover.xml", xml)
        result = normalize_coverage_file(path, ["lib/A.php"])
        try:
            text = Path(result).read_text(encoding="utf-8")
        finally:
            os.unlink(result)
        assert text.startswith("<?xml")
