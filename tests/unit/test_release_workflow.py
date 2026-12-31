"""The tag workflow publishes exactly the CI-built distributions with their checksums."""

import re
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
JOBS = WORKFLOW["jobs"]


def scripts(job):
    return [step.get("run", "") for step in JOBS[job]["steps"]]


def first(job, text):
    return next(index for index, script in enumerate(scripts(job)) if text in script)


def test_release_job_records_the_tagged_commit_before_testing_and_building():
    record = first("release", "src/queer/_build.py")
    assert "GITHUB_SHA" in scripts("release")[record]
    assert record < first("release", "pytest -m packaging") < first("release", "-m build")
    packaging = JOBS["release"]["steps"][first("release", "pytest -m packaging")]
    assert packaging["env"]["QUEER_EXPECTED_BUILD_SHA"] == "${{ github.sha }}"
    assert first("release", "-m build") < first("release", 'read("queer/_build.py")')
    upload = JOBS["release"]["steps"][-1]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["name"] == "queer-${{ github.ref_name }}"


def test_publish_job_releases_the_built_files_and_their_checksums():
    publish = JOBS["publish"]
    assert WORKFLOW["permissions"] == {"contents": "read"}
    assert publish["permissions"] == {"contents": "write"}
    assert {"acceptance", "backend-acceptance", "kernels", "release"} <= set(publish["needs"])
    download = publish["steps"][0]
    assert download["uses"].startswith("actions/download-artifact@")
    assert download["with"]["name"] == JOBS["release"]["steps"][-1]["with"]["name"]
    checksum = scripts("publish")[first("publish", "SHA256SUMS")]
    assert "sha256sum --" in checksum and "sha256sum --check SHA256SUMS" in checksum
    release = publish["steps"][first("publish", "gh release create")]
    assert release["env"]["GH_TOKEN"] == "${{ secrets.GITHUB_TOKEN }}"
    for asset in ("dist/queer-*.whl", "dist/queer-*.tar.gz", "dist/SHA256SUMS", "--verify-tag"):
        assert asset in release["run"]
    assert not any("-m build" in script for script in scripts("publish"))


def test_the_release_waits_for_its_acceptance_jobs():
    assert JOBS["release"]["needs"] == ["acceptance", "backend-acceptance", "kernels"]


def test_a_release_needs_a_machine_that_ran_the_avx512_tests():
    assert JOBS["kernels"]["uses"] == "./.github/workflows/kernels.yml"
    jobs = yaml.safe_load((ROOT / ".github/workflows/kernels.yml").read_text())["jobs"]
    assert jobs["attempt"]["env"]["QUEER_REQUIRE_KERNELS"]  # there a skipped kernel is a failure
    assert any("pytest -m avx512" in step.get("run", "") for step in jobs["attempt"]["steps"])
    assert jobs["tested"]["needs"] == "attempt" and "-ge 1" in jobs["tested"]["steps"][-1]["run"]
    source = (ROOT / "tests/numerical/test_generator_qgeom.py").read_text()
    tests = re.split(r"\n(?=@pytest|def |class )", source)
    marked = "".join(tests[i + 1] for i, part in enumerate(tests) if part.strip() == "@pytest.mark.avx512")
    assert marked.count('"SkylakeX"') == source.count('"SkylakeX"') > 0


def test_every_pipeline_uses_the_one_supported_python():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == "==3.13.*"
    for path in (
        ".gitlab-ci.yml",
        ".github/workflows/release.yml",
        ".github/workflows/backend-acceptance.yml",
        ".github/workflows/kernels.yml",
    ):
        assert set(re.findall(r"--python (\S+)", (ROOT / path).read_text())) == {"3.13"}, path


def test_the_development_pipeline_tests_what_the_release_tests():
    """GitLab runs it per merge request; a check may not go missing in one of the two."""
    pipeline = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())
    ours = "\n".join(pipeline["acceptance"]["script"])
    for check in ("ruff check", "ruff format --check", "mypy", "pytest -m 'not packaging'"):
        assert check in ours and any(check in script for script in scripts("acceptance"))
    assert any("pytest -m packaging" in line for line in pipeline["distribution"]["script"])
    optional = yaml.safe_load((ROOT / ".github/workflows/backend-acceptance.yml").read_text())["jobs"]
    for job, content in optional.items():
        tested = [step["run"] for step in content["steps"] if "pytest" in step.get("run", "")]
        assert tested and set(tested) <= set(pipeline[job]["script"]), job
