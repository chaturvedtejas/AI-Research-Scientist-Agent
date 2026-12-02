"""Unit tests for PDF section splitting, equation extraction, and SSRF protection."""

from backend.services.pdf_processor import (
    extract_equations_from_pages,
    is_safe_public_url,
    split_sections_with_pages,
)


def test_ssrf_blocks_localhost_and_private_ips():
    assert is_safe_public_url("http://127.0.0.1/secret.pdf") is False
    assert is_safe_public_url("http://localhost:8000/internal") is False
    assert is_safe_public_url("http://169.254.169.254/latest/meta-data") is False
    assert is_safe_public_url("file:///etc/passwd") is False


def test_section_splitting_preserves_pages():
    pages = [
        (1, "Abstract\nWe study tabular classification under imbalance.\n1. Introduction\nClass imbalance degrades recall."),
        (2, "3. Methodology\nWe optimize L = -alpha (1 - p)^gamma log(p).\n4. Results\nMacro-F1 improved from 0.71 to 0.78."),
        (3, "5. Limitations\nEvaluated only on binary tabular benchmarks.\nReferences\n[1] Lin et al. 2017."),
    ]
    sections, refs = split_sections_with_pages(pages)
    sec_map = {s.section_name: s for s in sections}
    assert "abstract" in sec_map
    assert sec_map["abstract"].page_start == 1
    assert "methodology" in sec_map
    assert sec_map["methodology"].page_start == 2
    assert "limitations" in sec_map
    assert sec_map["limitations"].page_start == 3
    assert len(refs) == 1


def test_equation_extraction():
    pages = [(2, "The focal loss objective is defined as L = -(1 - p)^2 * log(p) (1)")]
    eqs = extract_equations_from_pages(pages)
    assert len(eqs) == 1
    assert eqs[0].page_number == 2
