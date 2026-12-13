"""Provenance enforcement: PDF hash on resolve, and the verification-status gate.

Uses the ``registry_provenance`` fixture (alpha2001 agent-verified, beta2002
needs-source-verification) and changes one thing per test.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from jaxstro.registry import (
    VERIFICATION_LADDER,
    RegistryError,
    pdf_sha256,
    require_status,
    resolve,
    verification_rank,
)

FIXTURE = Path(__file__).parent / "fixtures" / "registry_provenance"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    target = tmp_path / "registry"
    shutil.copytree(FIXTURE, target)
    return target


def _pin_pdf(root: Path, library: Path, bibkey: str, content: bytes) -> str:
    library.mkdir(exist_ok=True)
    pdf = library / f"{bibkey}.pdf"
    pdf.write_bytes(content)
    digest = pdf_sha256(pdf)
    source = root / "sources" / bibkey / "source.toml"
    text = source.read_text().replace(
        'pdf_unavailable = "fixture"\n', f'pdf_sha256 = "{digest}"\n'
    )
    source.write_text(text)
    return digest


def test_ladder_orders_every_status() -> None:
    ranks = [verification_rank(s) for s in VERIFICATION_LADDER]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks)
    with pytest.raises(RegistryError):
        verification_rank("approved-by-vibes")


def test_matching_pdf_is_found(root: Path, tmp_path: Path) -> None:
    library = tmp_path / "library"
    _pin_pdf(root, library, "alpha2001", b"%PDF-1.4 alpha")
    assert resolve(root, "alpha2001", library_root=library).pdf_status == "found"


def test_replaced_pdf_is_a_hash_mismatch(root: Path, tmp_path: Path) -> None:
    library = tmp_path / "library"
    _pin_pdf(root, library, "alpha2001", b"%PDF-1.4 alpha")
    (library / "alpha2001.pdf").write_bytes(b"%PDF-1.4 a different paper")
    resolved = resolve(root, "alpha2001", library_root=library)
    assert resolved.pdf_status == "hash-mismatch"
    with pytest.raises(RegistryError, match="hash-mismatch"):
        resolve(root, "alpha2001", library_root=library, strict=True)


def test_no_library_is_not_searched_not_an_error(root: Path) -> None:
    """Public users have no PDF library; that must not fail."""
    _pin_pdf(root, root.parent / "unused", "alpha2001", b"%PDF")
    assert resolve(root, "alpha2001").pdf_status == "not-searched"


def test_gate_passes_and_refuses_by_rank(root: Path) -> None:
    require_status(root, [("alpha2001", "EQ-ALPHA-001")], "agent-verified")
    with pytest.raises(RegistryError, match="EQ-ALPHA-001 is agent-verified"):
        require_status(root, [("alpha2001", "EQ-ALPHA-001")], "cross-verified")


def test_gate_reports_every_offender(root: Path) -> None:
    with pytest.raises(RegistryError) as info:
        require_status(
            root,
            [
                ("alpha2001", "EQ-ALPHA-001"),
                ("beta2002", "EQ-BETA-001"),
                ("alpha2001", "EQ-NOPE"),
            ],
            "cross-verified",
        )
    message = str(info.value)
    assert "3 equation(s)" in message
    assert "EQ-BETA-001 is needs-source-verification" in message
    assert "EQ-NOPE" in message


def test_gate_with_library_requires_the_pinned_pdf(root: Path, tmp_path: Path) -> None:
    library = tmp_path / "library"
    _pin_pdf(root, library, "alpha2001", b"%PDF-1.4 alpha")
    require_status(
        root, [("alpha2001", "EQ-ALPHA-001")], "agent-verified", library_root=library
    )
    (library / "alpha2001.pdf").unlink()
    with pytest.raises(RegistryError, match="missing"):
        require_status(
            root,
            [("alpha2001", "EQ-ALPHA-001")],
            "agent-verified",
            library_root=library,
        )


def test_weakest_coefficient_sets_the_status(root: Path) -> None:
    """An equation is only as verified as the least-verified coefficient it uses."""
    equations = root / "sources" / "alpha2001" / "equations.toml"
    equations.write_text(
        equations.read_text().replace(
            'implementation_ids = ["IMPL-ALPHA"]',
            'implementation_ids = ["IMPL-ALPHA"]\ncoefficient_ids = ["VAL-ALPHA-A"]',
            1,
        )
    )
    require_status(root, [("alpha2001", "EQ-ALPHA-001")], "agent-verified")
    coeffs = root / "sources" / "alpha2001" / "coefficients.toml"
    coeffs.write_text(
        coeffs.read_text().replace(
            'verification = "agent-verified"',
            'verification = "needs-source-verification"',
        )
    )
    with pytest.raises(RegistryError, match="needs-source-verification"):
        require_status(root, [("alpha2001", "EQ-ALPHA-001")], "agent-verified")
