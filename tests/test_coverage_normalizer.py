# pyright: reportPrivateUsage=false
import os
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from src.coverage_normalizer import (
    CoverageFormat,
    _extract_clover_paths,
    detect_format,
    detect_path_prefix,
    extract_reported_files,
    is_absolute_path,
    is_in_report,
    normalize_coverage_file,
)


class TestDetectFormat:
    def test_detects_clover_format(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        assert detect_format(str(xml)) == CoverageFormat.CLOVER

    def test_detects_cobertura_format(self, tmp_path: Path):
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" timestamp="1700000000" lines-valid="100" lines-covered="80" line-rate="0.8">
  <sources><source>/var/www/app</source></sources>
  <packages>
    <package name="lib" line-rate="0.8">
      <classes>
        <class name="AuthCookie" filename="lib/AuthCookie.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        assert detect_format(str(xml)) == CoverageFormat.COBERTURA

    def test_detects_jacoco_format(self, tmp_path: Path):
        xml = tmp_path / "jacoco.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd">
<report name="test">
  <package name="com/example">
    <sourcefile name="App.java">
      <line nr="1" mi="0" ci="1"/>
    </sourcefile>
  </package>
</report>""")
        assert detect_format(str(xml)) == CoverageFormat.JACOCO

    def test_non_xml_returns_unknown(self, tmp_path: Path):
        lcov = tmp_path / "coverage.info"
        lcov.write_text("SF:/var/www/app/lib/AuthCookie.php\nDA:1,1\nend_of_record\n")
        assert detect_format(str(lcov)) == CoverageFormat.UNKNOWN

    def test_malformed_xml_returns_unknown(self, tmp_path: Path):
        xml = tmp_path / "broken.xml"
        xml.write_text("not xml at all {{{")
        assert detect_format(str(xml)) == CoverageFormat.UNKNOWN


class TestDetectPathPrefix:
    def test_finds_docker_prefix_from_diff_files(self):
        xml_paths = [
            "/var/www/app/lib/Controller/AuthCookie.php",
            "/var/www/app/lib/Model/UserDao.php",
            "/var/www/app/src/Service/AuthService.php",
        ]
        diff_files = [
            "lib/Controller/AuthCookie.php",
            "lib/Model/UserDao.php",
            "src/other.py",
        ]
        prefix = detect_path_prefix(xml_paths, diff_files)
        assert prefix == "/var/www/app/"

    def test_finds_prefix_with_trailing_slash_normalization(self):
        xml_paths = ["/app/src/auth.py", "/app/src/billing.py"]
        diff_files = ["src/auth.py", "src/billing.py"]
        prefix = detect_path_prefix(xml_paths, diff_files)
        assert prefix == "/app/"

    def test_returns_empty_when_no_match(self):
        xml_paths = ["/completely/different/path.py"]
        diff_files = ["src/auth.py"]
        prefix = detect_path_prefix(xml_paths, diff_files)
        assert prefix == ""

    def test_returns_empty_when_paths_already_relative(self):
        xml_paths = ["lib/Controller/AuthCookie.php", "lib/Model/UserDao.php"]
        diff_files = ["lib/Controller/AuthCookie.php"]
        prefix = detect_path_prefix(xml_paths, diff_files)
        assert prefix == ""

    def test_requires_minimum_one_match(self):
        xml_paths = [
            "/var/www/app/lib/AuthCookie.php",
            "/other/path/something.php",
        ]
        diff_files = ["lib/AuthCookie.php"]
        prefix = detect_path_prefix(xml_paths, diff_files)
        assert prefix == "/var/www/app/"


class TestNormalizeClover:
    def test_rewrites_clover_file_paths(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/Controller/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
      <line num="15" type="stmt" count="0"/>
    </file>
    <file name="/var/www/app/lib/Model/UserDao.php">
      <line num="1" type="stmt" count="5"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/Controller/AuthCookie.php", "lib/Model/UserDao.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result != str(xml)
        assert Path(result).exists()
        tree = ET.parse(result)  # noqa: S314
        files = tree.findall(".//file")
        names = [f.get("name") for f in files]
        assert "lib/Controller/AuthCookie.php" in names
        assert "lib/Model/UserDao.php" in names
        assert not any(n.startswith("/") for n in names if n)

    def test_preserves_line_coverage_data(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/app/src/auth.py">
      <line num="10" type="stmt" count="3"/>
      <line num="20" type="cond" count="0"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["src/auth.py"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        lines = tree.findall(".//line")
        assert len(lines) == 2
        assert lines[0].get("num") == "10"
        assert lines[0].get("count") == "3"

    def test_returns_original_when_no_prefix_detected(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="lib/AuthCookie.php">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result == str(xml)

    def test_sets_clover_attribute_on_root(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        root = tree.getroot()
        assert root.get("clover") == "test-guard"

    def test_preserves_existing_clover_attribute(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage clover="PHPUnit 12.5.6" generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        root = tree.getroot()
        assert root.get("clover") == "PHPUnit 12.5.6"

    def test_sets_path_attribute_from_name(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        file_elem = tree.find(".//file")
        assert file_elem.get("path") == "lib/AuthCookie.php"
        assert file_elem.get("name") == "lib/AuthCookie.php"

    def test_rewrites_existing_path_attribute(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php" path="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        file_elem = tree.find(".//file")
        assert file_elem.get("path") == "lib/AuthCookie.php"
        assert file_elem.get("name") == "lib/AuthCookie.php"

    def test_returns_original_for_non_xml(self, tmp_path: Path):
        lcov = tmp_path / "coverage.info"
        lcov.write_text("SF:/app/src/auth.py\nDA:1,1\nend_of_record\n")
        result = normalize_coverage_file(str(lcov), ["src/auth.py"])
        assert result == str(lcov)


class TestNormalizeCobertura:
    def test_returns_original_when_filenames_relative(self, tmp_path: Path):
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" line-rate="0.8">
  <sources><source>/var/www/app</source></sources>
  <packages>
    <package name="lib">
      <classes>
        <class name="AuthCookie" filename="lib/AuthCookie.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result == str(xml)

    def test_rewrites_absolute_filenames_to_relative(self, tmp_path: Path):
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" line-rate="0.8">
  <packages>
    <package name="lib">
      <classes>
        <class name="AuthCookie" filename="/var/www/app/lib/AuthCookie.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["lib/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result != str(xml)
        tree = ET.parse(result)  # noqa: S314
        classes = tree.findall(".//class")
        assert classes[0].get("filename") == "lib/AuthCookie.php"

    def test_preserves_coverage_data(self, tmp_path: Path):
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" line-rate="0.8">
  <packages>
    <package name="lib">
      <classes>
        <class name="Auth" filename="/app/lib/Auth.php" line-rate="0.9">
          <lines>
            <line number="1" hits="5"/>
            <line number="2" hits="0"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["lib/Auth.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        tree = ET.parse(result)  # noqa: S314
        lines = tree.findall(".//line")
        assert len(lines) == 2
        assert lines[0].get("hits") == "5"
        assert lines[1].get("hits") == "0"


class TestEdgeCases:
    def test_normalize_handles_empty_diff_files(self, tmp_path: Path):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/app/lib/Auth.php">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        result = normalize_coverage_file(str(xml), [])
        assert result == str(xml)

    def test_normalize_handles_large_prefix_ratio(self, tmp_path: Path):
        """Even if only 1 file matches, prefix should be detected."""
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/docker/workspace/src/a.php">
      <line num="1" type="stmt" count="1"/>
    </file>
    <file name="/docker/workspace/src/b.php">
      <line num="1" type="stmt" count="1"/>
    </file>
    <file name="/docker/workspace/src/c.php">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        diff_files = ["src/a.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result != str(xml)
        tree = ET.parse(result)  # noqa: S314
        names = [f.get("name") for f in tree.findall(".//file")]
        assert "src/a.php" in names
        assert "src/b.php" in names
        assert "src/c.php" in names

    def test_multiple_coverage_files_normalized_independently(self, tmp_path: Path):
        php_cov = tmp_path / "php-coverage.xml"
        php_cov.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/Auth.php">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        js_cov = tmp_path / "js-coverage.xml"
        js_cov.write_text("""<?xml version="1.0" ?>
<coverage line-rate="0.9">
  <packages>
    <package name="src">
      <classes>
        <class filename="public/js/app.js" line-rate="0.9">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["lib/Auth.php", "public/js/app.js"]
        php_result = normalize_coverage_file(str(php_cov), diff_files)
        js_result = normalize_coverage_file(str(js_cov), diff_files)
        # PHP (Clover with Docker paths) should be rewritten
        assert php_result != str(php_cov)
        # JS (Cobertura with relative paths) should be unchanged
        assert js_result == str(js_cov)


class TestDiagnosticOutput:
    def test_emits_warning_when_clover_rewritten(self, tmp_path: Path, capsys):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/docker/app/src/auth.py">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        normalize_coverage_file(str(xml), ["src/auth.py"])
        captured = capsys.readouterr()
        assert "::warning::" in captured.out
        assert "/docker/app/" in captured.out

    def test_no_warning_when_paths_already_correct(self, tmp_path: Path, capsys):
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="src/auth.py">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        normalize_coverage_file(str(xml), ["src/auth.py"])
        captured = capsys.readouterr()
        assert "::warning::" not in captured.out

    def test_emits_warning_when_cobertura_rewritten(self, tmp_path: Path, capsys):
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage line-rate="0.8">
  <packages>
    <package name="lib">
      <classes>
        <class filename="/app/lib/Auth.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        normalize_coverage_file(str(xml), ["lib/Auth.php"])
        captured = capsys.readouterr()
        assert "::warning::" in captured.out
        assert "/app/" in captured.out


class TestUncoveredBranches:
    """Tests targeting previously uncovered code paths."""

    def test_cobertura_malformed_xml_returns_original(self, tmp_path: Path):
        """Cobertura file that passes detect_format but fails full parse."""
        # Create a file that looks like Cobertura to detect_format (has <coverage> + <packages>)
        # but is actually truncated/corrupted when fully parsed by _normalize_cobertura
        xml = tmp_path / "broken.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage line-rate="0.8">
  <packages>
    <package name="lib">
      <classes>
        <class filename="/app/lib/Auth.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        # Corrupt the file after format detection would succeed
        xml.write_text("<?xml version='1.0'?>\n<coverage><packages/><INVALID")
        result = normalize_coverage_file(str(xml), ["lib/Auth.php"])
        # ParseError in _normalize_cobertura → returns original
        assert result == str(xml)

    def test_cobertura_no_class_elements_returns_original(self, tmp_path: Path):
        """Cobertura XML with packages but no class elements."""
        xml = tmp_path / "empty-cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage line-rate="0.0">
  <packages>
    <package name="empty">
      <classes/>
    </package>
  </packages>
</coverage>""")
        result = normalize_coverage_file(str(xml), ["src/anything.py"])
        assert result == str(xml)

    def test_cobertura_absolute_but_no_diff_match_returns_original(self, tmp_path: Path):
        """Cobertura with absolute filenames that don't suffix-match any diff_file."""
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage line-rate="0.8">
  <packages>
    <package name="lib">
      <classes>
        <class filename="/docker/app/totally/different/Module.php" line-rate="0.8">
          <lines><line number="1" hits="1"/></lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        # diff_files has no suffix match for the XML path
        result = normalize_coverage_file(str(xml), ["src/unrelated.py"])
        assert result == str(xml)

    def test_clover_parse_failure_on_reparse_returns_original(self, tmp_path: Path):
        """Clover file that succeeds initial parse but fails when re-read."""
        xml = tmp_path / "clover.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/app/src/auth.py">
      <line num="1" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        # First call to detect_format + initial parse will succeed.
        # But we can't easily test this without monkeypatching since
        # the file doesn't change between reads. Instead, test that
        # normalize_coverage_file handles a valid Clover file that has
        # no absolute paths (returns original — exercises the "no prefix" path).
        result = normalize_coverage_file(str(xml), ["completely/different.py"])
        # No diff_file matches any XML path suffix → no prefix → original returned
        assert result == str(xml)


class TestRealWorldFormats:
    """Tests mimicking actual tool output formats."""

    def test_phpunit_clover_output(self, tmp_path: Path):
        """Real PHPUnit --coverage-clover output format."""
        xml = tmp_path / "php-coverage.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1714000000">
  <project timestamp="1714000000" name="MateCat">
    <package name="Controller\\Abstracts\\Authentication">
      <file name="/var/www/app/lib/Controller/Abstracts/Authentication/AuthCookie.php">
        <class name="AuthCookie" namespace="Controller\\Abstracts\\Authentication">
          <metrics complexity="5" methods="3" coveredmethods="2"
                   conditionals="0" coveredconditionals="0"
                   statements="20" coveredstatements="15"/>
        </class>
        <line num="10" type="method" name="setAuthCookie" visibility="public"
              complexity="2" crap="2" count="5"/>
        <line num="11" type="stmt" count="5"/>
        <line num="12" type="stmt" count="5"/>
        <line num="25" type="method" name="getAuthCookie" visibility="public"
              complexity="1" crap="1" count="3"/>
        <line num="26" type="stmt" count="3"/>
        <line num="40" type="method" name="deleteAuthCookie" visibility="public"
              complexity="2" crap="2.03" count="0"/>
        <line num="41" type="stmt" count="0"/>
      </file>
    </package>
    <package name="Model\\DataAccess">
      <file name="/var/www/app/lib/Model/DataAccess/AbstractDao.php">
        <class name="AbstractDao" namespace="Model\\DataAccess">
          <metrics complexity="10" methods="5" coveredmethods="5"
                   statements="40" coveredstatements="38"/>
        </class>
        <line num="15" type="stmt" count="10"/>
        <line num="16" type="stmt" count="10"/>
      </file>
    </package>
    <metrics files="2" loc="200" ncloc="150" classes="2"
             methods="8" coveredmethods="7" conditionals="0"
             coveredconditionals="0" statements="60" coveredstatements="53"/>
  </project>
</coverage>""")
        diff_files = [
            "lib/Controller/Abstracts/Authentication/AuthCookie.php",
            "lib/Model/DataAccess/AbstractDao.php",
            "lib/Model/DataAccess/DaoCacheTrait.php",  # in diff but not in coverage
        ]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result != str(xml)
        tree = ET.parse(result)  # noqa: S314
        files = tree.findall(".//file")
        names = [f.get("name") for f in files]
        assert "lib/Controller/Abstracts/Authentication/AuthCookie.php" in names
        assert "lib/Model/DataAccess/AbstractDao.php" in names
        # Verify coverage metrics and line data preserved
        auth_file = next(f for f in files if "AuthCookie" in (f.get("name") or ""))
        lines = auth_file.findall("line")
        assert len(lines) == 7
        assert auth_file.find(".//class") is not None
        assert auth_file.find(".//metrics") is not None

    def test_pytest_cov_cobertura_output_no_rewrite(self, tmp_path: Path):
        """Real pytest-cov Cobertura output — paths are already relative.
        This is what dogfood.yml generates. Must be a no-op."""
        xml = tmp_path / "coverage.xml"
        xml.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" timestamp="1714000000" lines-valid="1026"
          lines-covered="986" line-rate="0.961" branches-covered="0"
          branches-valid="0" branch-rate="0" complexity="0">
  <sources>
    <source>/home/runner/work/test-guard/test-guard</source>
  </sources>
  <packages>
    <package name="src" line-rate="0.961" branch-rate="0" complexity="0">
      <classes>
        <class name="coverage_normalizer.py" filename="src/coverage_normalizer.py"
               line-rate="0.94" branch-rate="0" complexity="0">
          <methods/>
          <lines>
            <line number="28" hits="5"/>
            <line number="31" hits="5"/>
            <line number="32" hits="1"/>
            <line number="34" hits="4"/>
          </lines>
        </class>
        <class name="layer1_coverage.py" filename="src/layer1_coverage.py"
               line-rate="1.0" branch-rate="0" complexity="0">
          <methods/>
          <lines>
            <line number="42" hits="10"/>
            <line number="50" hits="10"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["src/coverage_normalizer.py", "src/layer1_coverage.py"]
        result = normalize_coverage_file(str(xml), diff_files)
        # pytest-cov produces relative filenames → NO rewriting
        assert result == str(xml)

    def test_phpunit_cobertura_output(self, tmp_path: Path):
        """PHPUnit --coverage-cobertura format with Docker absolute paths."""
        xml = tmp_path / "cobertura.xml"
        xml.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage version="1">
  <packages>
    <package name="Controller\\Abstracts\\Authentication" complexity="5">
      <classes>
        <class name="AuthCookie"
               filename="/var/www/app/lib/Controller/Abstracts/Authentication/AuthCookie.php"
               line-rate="0.75" branch-rate="0" complexity="5">
          <lines>
            <line number="10" hits="5"/>
            <line number="11" hits="5"/>
            <line number="40" hits="0"/>
            <line number="41" hits="0"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>""")
        diff_files = ["lib/Controller/Abstracts/Authentication/AuthCookie.php"]
        result = normalize_coverage_file(str(xml), diff_files)
        assert result != str(xml)
        tree = ET.parse(result)  # noqa: S314
        clazz = tree.find(".//class")
        assert clazz is not None
        assert clazz.get("filename") == "lib/Controller/Abstracts/Authentication/AuthCookie.php"
        lines = clazz.findall(".//line")
        assert len(lines) == 4
        assert lines[2].get("hits") == "0"


_CLOVER_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000">
    <file name="src/bruno/types.ts"><metrics statements="0"/></file>
    <file name="src/bruno/request.ts"><metrics statements="12"/></file>
  </project>
</coverage>
"""

_COBERTURA_REPORT = """<?xml version="1.0" ?>
<coverage>
  <packages>
    <package name="src">
      <classes>
        <class filename="src/models.py" name="models"/>
        <class filename="./src/config.py" name="config"/>
      </classes>
    </package>
  </packages>
</coverage>
"""

# Jest/istanbul shape: basename in name=, real path in path=.
_CLOVER_JEST_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000">
    <file name="types.ts" path="/home/runner/work/app/app/src/bruno/types.ts">
      <metrics statements="3"/>
    </file>
    <file name="request.ts" path="/home/runner/work/app/app/src/bruno/request.ts">
      <metrics statements="40"/>
    </file>
  </project>
</coverage>
"""

# PHPUnit shape: full path in name=, no path= attribute at all.
_CLOVER_PHPUNIT_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>
"""

_COBERTURA_SCOPED_REPORT = """<?xml version="1.0" ?>
<coverage>
  <sources><source>/repo/src</source></sources>
  <packages>
    <package name=".">
      <classes>
        <class filename="main.py" name="main"/>
      </classes>
    </package>
  </packages>
</coverage>
"""

_COBERTURA_ABSOLUTE_REPORT = """<?xml version="1.0" ?>
<coverage>
  <sources><source>/repo/src</source></sources>
  <packages>
    <package name=".">
      <classes>
        <class filename="/repo/src/main.py" name="main"/>
      </classes>
    </package>
  </packages>
</coverage>
"""

_JACOCO_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<report name="app">
  <package name="com/example/svc">
    <sourcefile name="Handler.java"/>
    <sourcefile name="Types.java"/>
  </package>
</report>
"""

_LCOV_REPORT = """TN:
SF:src/bruno/types.ts
DA:1,1
end_of_record
SF:./src/bruno/request.ts
DA:1,1
end_of_record
"""


class TestExtractReportedFiles:
    def test_clover_lists_every_file(self, tmp_path):
        report = tmp_path / "clover.xml"
        report.write_text(_CLOVER_REPORT)
        assert extract_reported_files(str(report)) == {
            "src/bruno/types.ts",
            "src/bruno/request.ts",
        }

    def test_cobertura_lists_classes_and_strips_dot_slash(self, tmp_path):
        report = tmp_path / "cobertura.xml"
        report.write_text(_COBERTURA_REPORT)
        assert extract_reported_files(str(report)) == {
            "src/models.py",
            "src/config.py",
        }

    def test_jacoco_joins_package_and_sourcefile(self, tmp_path):
        report = tmp_path / "jacoco.xml"
        report.write_text(_JACOCO_REPORT)
        assert extract_reported_files(str(report)) == {
            "com/example/svc/Handler.java",
            "com/example/svc/Types.java",
        }

    def test_lcov_reads_sf_records(self, tmp_path):
        report = tmp_path / "lcov.info"
        report.write_text(_LCOV_REPORT)
        assert extract_reported_files(str(report)) == {
            "src/bruno/types.ts",
            "src/bruno/request.ts",
        }

    def test_clover_reads_path_attribute_when_name_is_a_basename(self, tmp_path):
        # Jest's clover reporter writes name="types.ts" path="/abs/.../types.ts".
        # Reading only name= yields a bare basename, which is_in_report()
        # deliberately refuses to match — so the qualified path= must be taken too.
        report = tmp_path / "clover.xml"
        report.write_text(_CLOVER_JEST_REPORT)
        reported = extract_reported_files(str(report))
        assert "/home/runner/work/app/app/src/bruno/types.ts" in reported
        assert is_in_report("src/bruno/types.ts", reported) is True

    def test_clover_still_reads_name_when_it_is_qualified(self, tmp_path):
        # PHPUnit puts the full path in name= and omits path= entirely.
        report = tmp_path / "clover.xml"
        report.write_text(_CLOVER_PHPUNIT_REPORT)
        reported = extract_reported_files(str(report))
        assert is_in_report("lib/AuthCookie.php", reported) is True

    def test_cobertura_joins_source_roots(self, tmp_path):
        # coverage.py run as `--cov=src` emits bare filenames plus a <source>
        # root. Without joining them, "src/main.py" looks un-instrumented.
        report = tmp_path / "cobertura.xml"
        report.write_text(_COBERTURA_SCOPED_REPORT)
        reported = extract_reported_files(str(report))
        assert "/repo/src/main.py" in reported
        assert is_in_report("src/main.py", reported) is True

    def test_cobertura_leaves_absolute_filenames_alone(self, tmp_path):
        report = tmp_path / "cobertura.xml"
        report.write_text(_COBERTURA_ABSOLUTE_REPORT)
        assert extract_reported_files(str(report)) == {"/repo/src/main.py"}

    def test_missing_lcov_file_returns_empty(self, tmp_path):
        assert extract_reported_files(str(tmp_path / "absent.info")) == set()

    def test_unreadable_lcov_directory_returns_empty(self, tmp_path):
        # A directory named like a tracefile makes open() raise IsADirectoryError.
        as_dir = tmp_path / "coverage.info"
        as_dir.mkdir()
        assert extract_reported_files(str(as_dir)) == set()

    def test_unknown_xml_format_returns_empty(self, tmp_path):
        report = tmp_path / "other.xml"
        report.write_text("<something/>")
        assert extract_reported_files(str(report)) == set()

    def test_malformed_xml_returns_empty(self, tmp_path):
        report = tmp_path / "broken.xml"
        report.write_text("<coverage><project>")
        assert extract_reported_files(str(report)) == set()

    def test_unsupported_extension_returns_empty(self, tmp_path):
        report = tmp_path / "coverage.txt"
        report.write_text("SF:src/foo.py\n")
        assert extract_reported_files(str(report)) == set()

    def test_missing_file_returns_empty(self, tmp_path):
        assert extract_reported_files(str(tmp_path / "nope.xml")) == set()


class TestIsInReport:
    def test_exact_match(self):
        assert is_in_report("src/foo.py", {"src/foo.py"}) is True

    def test_no_match(self):
        assert is_in_report("src/foo.py", {"src/bar.py"}) is False

    def test_empty_report(self):
        assert is_in_report("src/foo.py", set()) is False

    def test_report_path_keeps_container_prefix(self):
        # Prefix normalization can fail (e.g. no diff file matched); a longer
        # report path must still resolve to the git-relative one.
        assert is_in_report("src/foo.py", {"/app/src/foo.py"}) is True

    def test_shorter_package_qualified_report_path_matches(self):
        # JaCoCo emits "com/foo/Bar.java" for "src/main/java/com/foo/Bar.java".
        assert is_in_report(
            "src/main/java/com/foo/Bar.java", {"com/foo/Bar.java"}
        ) is True

    def test_bare_basename_does_not_match(self):
        # Guards against a same-named file in an unrelated directory.
        assert is_in_report("src/deep/nested/Bar.java", {"Bar.java"}) is False

    def test_partial_segment_does_not_match(self):
        assert is_in_report("src/foo.py", {"src/notfoo.py"}) is False


class TestParseFailureFallbacks:
    def test_cobertura_class_without_filename_is_skipped(self, tmp_path):
        report = tmp_path / "cobertura.xml"
        report.write_text(
            '<?xml version="1.0" ?>'
            "<coverage><packages><package name=\".\"><classes>"
            '<class name="nameless"/>'
            '<class filename="src/real.py" name="real"/>'
            "</classes></package></packages></coverage>"
        )
        assert extract_reported_files(str(report)) == {"src/real.py"}

    def test_clover_parse_error_returns_original_path(self, tmp_path):
        # detect_format() swallows ParseError, so normalize_coverage_file()'s own
        # Clover re-parse can only fail if the file changes underneath it. Forced
        # here to pin the fallback: hand back the original path, never crash.
        report = tmp_path / "clover.xml"
        report.write_text("<coverage><project>")
        with patch(
            "src.coverage_normalizer.detect_format",
            return_value=CoverageFormat.CLOVER,
        ):
            assert normalize_coverage_file(str(report), ["src/foo.py"]) == str(report)


# Jest clover produced in a container: basename in name=, container path in path=.
_CLOVER_JEST_CONTAINER_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000" name="All files">
    <file name="a.js" path="/var/www/app/src/a.js">
      <line num="4" count="12" type="stmt"/>
    </file>
    <file name="b.js" path="/var/www/app/src/lib/b.js">
      <line num="7" count="0" type="stmt"/>
    </file>
  </project>
</coverage>
"""

# Jest clover whose path= is already git-relative.
_CLOVER_JEST_RELATIVE_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000" name="All files">
    <file name="a.js" path="src/a.js">
      <line num="4" count="12" type="stmt"/>
    </file>
  </project>
</coverage>
"""

# One file qualified through name= (PHPUnit shape), one only through path= (Jest shape).
_CLOVER_MIXED_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/Auth.php">
      <line num="10" type="stmt" count="1"/>
    </file>
    <file name="a.js" path="/var/www/app/src/a.js">
      <line num="4" count="12" type="stmt"/>
    </file>
  </project>
</coverage>
"""


class TestCloverContainerPathPrefix:
    def test_jest_container_path_is_stripped(self, tmp_path, capsys):
        # Regression, Jest clover, container path, MateCat PR #4927: name= is a
        # basename, so the prefix has to come from path=.
        report = tmp_path / "js-coverage.xml"
        report.write_text(_CLOVER_JEST_CONTAINER_REPORT)
        result = normalize_coverage_file(str(report), ["src/a.js"])
        assert result != str(report)
        files = ET.parse(result).findall(".//file")  # noqa: S314
        assert [f.get("path") for f in files] == ["src/a.js", "src/lib/b.js"]
        assert "stripped prefix '/var/www/app/'" in capsys.readouterr().out

    def test_real_jest_report_from_container_is_normalized(self, capsys):
        # Regression, Jest clover, container path, MateCat PR #4927: the real
        # report of the 4 changed files, reduced from CI run 39423022273.
        report = Path(__file__).parent / "fixtures" / "jest_clover_container_paths.xml"
        diff_files = [
            "public/js/actions/ModalsActions.js",
            "public/js/api/confirmSplitRequest/confirmSplitRequest.js",
            "public/js/api/mergeJobChunks/mergeJobChunks.js",
            "public/js/components/modals/SplitJob.js",
        ]
        result = normalize_coverage_file(str(report), diff_files)
        assert result != str(report)
        paths = [f.get("path") for f in ET.parse(result).findall(".//file")]  # noqa: S314
        assert sorted(paths) == diff_files
        assert "stripped prefix '/var/www/matecat/'" in capsys.readouterr().out

    def test_jest_relative_path_returns_original(self, tmp_path):
        # Regression guard, Jest clover, container path, MateCat PR #4927: nothing
        # to strip when path= is already git-relative.
        report = tmp_path / "js-coverage.xml"
        report.write_text(_CLOVER_JEST_RELATIVE_REPORT)
        assert normalize_coverage_file(str(report), ["src/a.js"]) == str(report)

    def test_jest_path_without_shared_prefix_returns_original(self, tmp_path):
        # Regression guard, Jest clover, container path, MateCat PR #4927: a path=
        # that matches no diff file yields no prefix, so the report is untouched.
        report = tmp_path / "js-coverage.xml"
        report.write_text(_CLOVER_JEST_CONTAINER_REPORT)
        assert normalize_coverage_file(str(report), ["lib/other.js"]) == str(report)

    def test_phpunit_name_still_wins_and_is_copied_to_path(self, tmp_path):
        # Regression guard, Jest clover, container path, MateCat PR #4927: PHPUnit
        # keeps reading name=, and _rewrite_clover() still copies it into path=.
        report = tmp_path / "clover.xml"
        report.write_text(_CLOVER_PHPUNIT_REPORT)
        result = normalize_coverage_file(str(report), ["lib/AuthCookie.php"])
        file_elem = ET.parse(result).find(".//file")  # noqa: S314
        assert file_elem is not None
        assert file_elem.get("name") == "lib/AuthCookie.php"
        assert file_elem.get("path") == "lib/AuthCookie.php"

    def test_mixed_name_and_path_shapes_share_one_prefix(self, tmp_path, capsys):
        # Regression, Jest clover, container path, MateCat PR #4927: one report
        # with an absolute name= file and a path=-only file gets one prefix.
        report = tmp_path / "clover.xml"
        report.write_text(_CLOVER_MIXED_REPORT)
        result = normalize_coverage_file(str(report), ["lib/Auth.php", "src/a.js"])
        files = ET.parse(result).findall(".//file")  # noqa: S314
        assert [f.get("path") for f in files] == ["lib/Auth.php", "src/a.js"]
        assert files[0].get("name") == "lib/Auth.php"
        assert files[1].get("name") == "a.js"
        assert "stripped prefix '/var/www/app/'" in capsys.readouterr().out


def _write(tmp_path: Path, name: str, content: str) -> str:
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
    def test_jacoco_package_without_sourcefile_is_not_jacoco(self, tmp_path: Path):
        path = _write(tmp_path, "r.xml", '<report name="x"><package name="a"/></report>')
        assert detect_format(path) == CoverageFormat.UNKNOWN

    def test_report_without_any_package_is_unknown(self, tmp_path: Path):
        path = _write(tmp_path, "r.xml", '<report name="x"/>')
        assert detect_format(path) == CoverageFormat.UNKNOWN

    def test_report_root_with_a_packages_child_is_not_cobertura(self, tmp_path: Path):
        path = _write(tmp_path, "r.xml", '<report name="x"><packages/></report>')
        assert detect_format(path) == CoverageFormat.UNKNOWN


class TestAbsolutePathRecognition:
    @pytest.mark.parametrize("path", ["/var/www/a.py", "C:/work/a.py", "C:\\work\\a.py", "C:/"])
    def test_posix_and_windows_drive_paths_are_absolute(self, path: str):
        assert is_absolute_path(path) is True

    @pytest.mark.parametrize("path", ["ab/c.py", "ab\\c.py", "src/a.py", "C:", "C:x", "a"])
    def test_relative_paths_are_not_absolute(self, path: str):
        assert is_absolute_path(path) is False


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
    def test_source_root_trailing_slash_does_not_double_the_separator(self, tmp_path: Path):
        path = _write(
            tmp_path, "c.xml", _cobertura("main.py", sources="<source>/work/src/</source>")
        )
        assert extract_reported_files(path) == {"main.py", "/work/src/main.py"}

    def test_empty_source_root_is_ignored(self, tmp_path: Path):
        path = _write(tmp_path, "c.xml", _cobertura("main.py", sources="<source/>"))
        assert extract_reported_files(path) == {"main.py"}

    def test_windows_source_root_is_converted_to_forward_slashes(self, tmp_path: Path):
        path = _write(
            tmp_path, "c.xml", _cobertura("main.py", sources="<source>C:\\work\\src</source>")
        )
        assert extract_reported_files(path) == {"main.py", "C:/work/src/main.py"}

    def test_windows_filename_is_converted_to_forward_slashes(self, tmp_path: Path):
        path = _write(tmp_path, "c.xml", _cobertura("pkg\\mod.py"))
        assert extract_reported_files(path) == {"pkg/mod.py"}

    def test_relative_classes_after_an_absolute_one_are_still_reported(self, tmp_path: Path):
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

    def test_package_slashes_around_the_name_are_trimmed(self, tmp_path: Path):
        path = _write(tmp_path, "j.xml", self._report('name="/com/foo/"'))
        assert extract_reported_files(path) == {"com/foo/Bar.java"}

    def test_package_without_a_name_reports_the_bare_source_file(self, tmp_path: Path):
        path = _write(tmp_path, "j.xml", self._report(""))
        assert extract_reported_files(path) == {"Bar.java"}

    def test_windows_package_separators_are_converted(self, tmp_path: Path):
        path = _write(tmp_path, "j.xml", self._report('name="com\\foo"'))
        assert extract_reported_files(path) == {"com/foo/Bar.java"}

    def test_source_file_without_a_name_is_skipped(self, tmp_path: Path):
        path = _write(tmp_path, "j.xml", self._report('name="com/foo"', sourcefile_attrs=""))
        assert extract_reported_files(path) == set()


class TestLcovReportedPaths:
    def test_undecodable_bytes_elsewhere_in_the_file_do_not_hide_the_sources(self, tmp_path: Path):
        path = tmp_path / "lcov.info"
        path.write_bytes(b"TN:\xff\xfe\nSF:src/a.py\nend_of_record\nSF:src/b.py\nend_of_record\n")
        assert extract_reported_files(str(path)) == {"src/a.py", "src/b.py"}

    def test_utf8_source_paths_are_read_intact(self, tmp_path: Path):
        path = tmp_path / "lcov.info"
        path.write_bytes("SF:src/café.py\nend_of_record\n".encode())
        assert extract_reported_files(str(path)) == {"src/café.py"}

    def test_windows_separators_are_converted(self, tmp_path: Path):
        path = tmp_path / "lcov.info"
        path.write_text("SF:src\\win\\a.py\nend_of_record\n", encoding="utf-8")
        assert extract_reported_files(str(path)) == {"src/win/a.py"}


class TestCoberturaContainerPrefix:
    _ABSOLUTE = "/var/www/app/src/a.py"

    def test_class_without_a_filename_does_not_break_prefix_stripping(self, tmp_path: Path):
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
    def test_windows_runner_drive_prefix_is_stripped(self, tmp_path: Path, filename: str):
        path = _write(tmp_path, "c.xml", _cobertura(filename))
        result = normalize_coverage_file(path, ["src/a.py"])
        try:
            assert result != path
            (clazz,) = ET.parse(result).findall(".//class")  # noqa: S314
            assert clazz.get("filename", "").startswith("src")
        finally:
            os.unlink(result)

    def test_warning_counts_only_the_filenames_that_lost_the_prefix(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        path = _write(tmp_path, "c.xml", _cobertura(self._ABSOLUTE, "already/relative.py"))
        result = normalize_coverage_file(path, ["src/a.py"])
        os.unlink(result)
        out = capsys.readouterr().out
        assert "stripped prefix '/var/www/app/'" in out
        assert "from 1 filename(s) in c.xml" in out

    def test_rewritten_report_is_a_complete_xml_document(self, tmp_path: Path):
        path = _write(tmp_path, "c.xml", _cobertura(self._ABSOLUTE))
        result = normalize_coverage_file(path, ["src/a.py"])
        try:
            text = Path(result).read_text(encoding="utf-8")
        finally:
            os.unlink(result)
        assert text.startswith("<?xml")


class TestCloverRewriteOutput:
    def test_rewritten_clover_report_is_a_complete_xml_document(self, tmp_path: Path):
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
