import inspect

import jaxstro


def test_quad_is_a_lazy_public_top_level_module() -> None:
    assert jaxstro.quad.__name__ == "jaxstro.quad"
    assert "quad" in jaxstro.__all__


def test_sampled_facade_is_owned_by_quad() -> None:
    assert jaxstro.quad.trapezoid.__module__ == "jaxstro.quad.sampled"
    assert jaxstro.quad.cumulative_trapezoid.__module__ == "jaxstro.quad.sampled"
    assert jaxstro.quad.simpson.__module__ == "jaxstro.quad.sampled"
    assert jaxstro.quad.cumulative_simpson.__module__ == "jaxstro.quad.sampled"


def test_fixed_helper_facade_is_owned_by_quad() -> None:
    expected_modules = {
        "gauss_legendre_nodes": "jaxstro.quad._recurrence",
        "gauss_laguerre_nodes": "jaxstro.quad._recurrence",
        "gauss_hermite_nodes": "jaxstro.quad._hermite",
        "clenshaw_curtis_nodes": "jaxstro.quad._chebyshev",
        "hermite_e_basis": "jaxstro.quad._hermite",
        "hermite_coefficients": "jaxstro.quad._hermite",
    }
    for name, module_name in expected_modules.items():
        fn = getattr(jaxstro.quad, name)
        assert fn.__module__ == module_name
        assert not hasattr(jaxstro.numerics, name)
    assert not hasattr(jaxstro.numerics, "integration")
    assert not hasattr(jaxstro.numerics, "quadrature")


def test_a0_sampled_signatures_accept_axis_and_spacing() -> None:
    assert "axis" in inspect.signature(jaxstro.quad.trapezoid).parameters
    assert "axis" in inspect.signature(jaxstro.quad.simpson).parameters


def test_a2_method_configurations_are_canonical_public_exports() -> None:
    names = (
        "AdaptiveClenshawCurtis",
        "AdaptiveTanhSinh",
        "GaussKronrod",
        "Romberg",
        "RombergTanhSinh",
    )
    for name in names:
        assert name in jaxstro.quad.__all__
        assert getattr(jaxstro.quad, name).__module__ == "jaxstro.quad.methods"


def test_integrate_is_owned_by_the_family_dispatch_facade() -> None:
    assert jaxstro.quad.integrate.__module__ == "jaxstro.quad.integrate"
