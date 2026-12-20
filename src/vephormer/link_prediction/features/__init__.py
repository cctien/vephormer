"""Structural features of a candidate edge.

Consumed by the Vephormer token-assembly layer
(`vephormer.link_prediction.tokenize`) and any future link-prediction
model here. Avoid re-implementing a feature kernel outside this package:
extend it here, and the next model gets the kernel for free.

Under ``link_prediction`` because the kernels take a query: the graph is
edited around the candidate edge and the readouts are taken at its
endpoints, which the graph-level pipeline has no counterpart for. What the
two pipelines genuinely share sits at the top level instead --
`vephormer.schema` for the axis names both config schemas spell alike,
`vephormer_layers.polynomials` for the coefficient tables both contract
against.

Each module's own docstring says what it holds.

The public API is re-exported below. Importers outside this package should
prefer ``from vephormer.link_prediction.features import X`` for the
``compute_*`` kernels; the token-assembly layer additionally reaches into
submodules for registry internals (``factored._FAMILIES``,
``basis._resolve_lambda_range``) that are package-internal wiring rather
than API.

The re-export is resolved on first access rather than at import
(:pep:`562`), because importing any submodule of a package runs this file
first: eager re-exports would drag the whole kernel stack, and torch with
it, into every importer of `.spec` -- which is the config schemas,
and whatever validates a config without computing a feature. `.spec` says it is torch-free so that validating
a config costs nothing, and this is what leaves that true. Kernel callers
pay the same import either way, one attribute later.
"""

import importlib as importlib
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from vephormer.link_prediction.features.attribute_propagation import (
        compute_propagated_attributes as compute_propagated_attributes,
    )
    from vephormer.link_prediction.features.canonical import Canonical as Canonical
    from vephormer.link_prediction.features.corrections import (
        _endpoint_power_entries as _endpoint_power_entries,
    )
    from vephormer.link_prediction.features.factored import (
        compute_a_ones_corrected as compute_a_ones_corrected,
        compute_walk_adj_ones_ediff_factored as compute_walk_adj_ones_ediff_factored,
        compute_walk_adj_ones_esum_factored as compute_walk_adj_ones_esum_factored,
        compute_walk_adj_ones_w_factored as compute_walk_adj_ones_w_factored,
        compute_walk_adj_v_u_factored as compute_walk_adj_v_u_factored,
        compute_walk_adj_w_w_factored as compute_walk_adj_w_w_factored,
        compute_walk_adj_weighted_w_factored as compute_walk_adj_weighted_w_factored,
        compute_walk_lap_ediff_ediff_factored as compute_walk_lap_ediff_ediff_factored,
        compute_walk_lap_w_w_factored as compute_walk_lap_w_w_factored,
        compute_walk_q_deg_esum_factored as compute_walk_q_deg_esum_factored,
        compute_walk_q_deg_w_factored as compute_walk_q_deg_w_factored,
        compute_walk_q_esum_esum_factored as compute_walk_q_esum_esum_factored,
        compute_walk_q_ones_w_factored as compute_walk_q_ones_w_factored,
        compute_walk_q_w_w_factored as compute_walk_q_w_w_factored,
    )
    from vephormer.link_prediction.features.heuristics import (
        _compute_cn_counts as _compute_cn_counts,
        compute_deg_e as compute_deg_e,
        compute_deg_v as compute_deg_v,
        compute_heur as compute_heur,
        compute_local_cc_v as compute_local_cc_v,
    )
    from vephormer.link_prediction.features.p_family import (
        compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p as compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p,
        compute_walk_lazyp_esuminvdeg_esumhalf_from_p as compute_walk_lazyp_esuminvdeg_esumhalf_from_p,
        compute_walk_lazyp_w_w_cheb_from_p as compute_walk_lazyp_w_w_cheb_from_p,
        compute_walk_lazyp_w_w_from_p as compute_walk_lazyp_w_w_from_p,
        compute_walk_p_esumhalf_esumhalf_from_p as compute_walk_p_esumhalf_esumhalf_from_p,
        compute_walk_p_vinvdeg_u_from_p as compute_walk_p_vinvdeg_u_from_p,
        compute_walk_p_w_w_from_p as compute_walk_p_w_w_from_p,
    )
    from vephormer.link_prediction.features.precompute import (
        FeaturePrecompute as FeaturePrecompute,
    )
    from vephormer.link_prediction.features.propagation import (
        collect_kernel_timings as collect_kernel_timings,
        compute_a_chebyshev_t_endpoint_powers_on_g as compute_a_chebyshev_t_endpoint_powers_on_g,
        compute_a_chebyshev_t_power_ones_on_g as compute_a_chebyshev_t_power_ones_on_g,
        compute_a_chebyshev_t_power_weighted_on_g as compute_a_chebyshev_t_power_weighted_on_g,
        compute_a_endpoint_powers_on_g as compute_a_endpoint_powers_on_g,
        compute_a_power_ones_on_g as compute_a_power_ones_on_g,
        compute_a_power_weighted_on_g as compute_a_power_weighted_on_g,
        compute_lap_chebyshev_t_endpoint_powers_on_g as compute_lap_chebyshev_t_endpoint_powers_on_g,
        compute_lap_endpoint_powers_on_g as compute_lap_endpoint_powers_on_g,
        compute_p_endpoint_powers_on_g as compute_p_endpoint_powers_on_g,
        compute_q_chebyshev_t_endpoint_powers_on_g as compute_q_chebyshev_t_endpoint_powers_on_g,
        compute_q_chebyshev_t_power_deg_on_g as compute_q_chebyshev_t_power_deg_on_g,
        compute_q_chebyshev_t_power_ones_on_g as compute_q_chebyshev_t_power_ones_on_g,
        compute_q_endpoint_powers_on_g as compute_q_endpoint_powers_on_g,
        compute_q_power_deg_on_g as compute_q_power_deg_on_g,
        compute_q_power_ones_on_g as compute_q_power_ones_on_g,
    )
    from vephormer.link_prediction.features.walks import (
        _walk_adj_weighted_cache as _walk_adj_weighted_cache,
        compute_walk_adj_ones_cache as compute_walk_adj_ones_cache,
        compute_walk_adj_ones_ediff as compute_walk_adj_ones_ediff,
        compute_walk_adj_ones_esum as compute_walk_adj_ones_esum,
        compute_walk_adj_ones_w as compute_walk_adj_ones_w,
        compute_walk_adj_v_u as compute_walk_adj_v_u,
        compute_walk_adj_w_w as compute_walk_adj_w_w,
        compute_walk_q_deg_esum as compute_walk_q_deg_esum,
        compute_walk_q_deg_w as compute_walk_q_deg_w,
        compute_walk_q_esum_esum as compute_walk_q_esum_esum,
        compute_walk_q_ones_w as compute_walk_q_ones_w,
        compute_walk_q_w_w as compute_walk_q_w_w,
    )

_EXPORTS: Final[dict[str, tuple[str, ...]]] = {
    "canonical": ("Canonical",),
    "precompute": ("FeaturePrecompute",),
    "p_family": (
        "compute_walk_lazyp_esuminvdeg_esumhalf_cheb_from_p",
        "compute_walk_lazyp_esuminvdeg_esumhalf_from_p",
        "compute_walk_lazyp_w_w_cheb_from_p",
        "compute_walk_lazyp_w_w_from_p",
        "compute_walk_p_w_w_from_p",
        "compute_walk_p_esumhalf_esumhalf_from_p",
        "compute_walk_p_vinvdeg_u_from_p",
    ),
    "walks": (
        "_walk_adj_weighted_cache",
        "compute_walk_adj_ones_ediff",
        "compute_walk_adj_ones_cache",
        "compute_walk_adj_ones_esum",
        "compute_walk_adj_ones_w",
        "compute_walk_q_deg_esum",
        "compute_walk_q_ones_w",
        "compute_walk_q_deg_w",
        "compute_walk_adj_v_u",
        "compute_walk_adj_w_w",
        "compute_walk_q_esum_esum",
        "compute_walk_q_w_w",
    ),
    "heuristics": (
        "_compute_cn_counts",
        "compute_deg_e",
        "compute_deg_v",
        "compute_heur",
        "compute_local_cc_v",
    ),
    "corrections": ("_endpoint_power_entries",),
    "attribute_propagation": ("compute_propagated_attributes",),
    "propagation": (
        "collect_kernel_timings",
        "compute_a_chebyshev_t_endpoint_powers_on_g",
        "compute_a_chebyshev_t_power_ones_on_g",
        "compute_a_chebyshev_t_power_weighted_on_g",
        "compute_a_endpoint_powers_on_g",
        "compute_a_power_ones_on_g",
        "compute_a_power_weighted_on_g",
        "compute_lap_chebyshev_t_endpoint_powers_on_g",
        "compute_lap_endpoint_powers_on_g",
        "compute_p_endpoint_powers_on_g",
        "compute_q_chebyshev_t_endpoint_powers_on_g",
        "compute_q_chebyshev_t_power_deg_on_g",
        "compute_q_chebyshev_t_power_ones_on_g",
        "compute_q_endpoint_powers_on_g",
        "compute_q_power_deg_on_g",
        "compute_q_power_ones_on_g",
    ),
    "factored": (
        "compute_a_ones_corrected",
        "compute_walk_adj_ones_ediff_factored",
        "compute_walk_adj_ones_esum_factored",
        "compute_walk_adj_ones_w_factored",
        "compute_walk_adj_v_u_factored",
        "compute_walk_adj_w_w_factored",
        "compute_walk_adj_weighted_w_factored",
        "compute_walk_lap_ediff_ediff_factored",
        "compute_walk_lap_w_w_factored",
        "compute_walk_q_deg_esum_factored",
        "compute_walk_q_deg_w_factored",
        "compute_walk_q_esum_esum_factored",
        "compute_walk_q_ones_w_factored",
        "compute_walk_q_w_w_factored",
    ),
}
"""Every re-exported name, by the submodule that defines it.

One owner for the export list: ``__all__`` and the lazy lookup are both
derived from this, so a name cannot be exported without being resolvable
or listed without being exported. Grouped by source module rather than
sorted, since which module owns a kernel is the useful ordering.
"""

_MODULE_OF: Final[dict[str, str]] = {
    name: module for module, names in _EXPORTS.items() for name in names
}

__all__ = list(_MODULE_OF)


def __getattr__(name: str) -> Any:
    """Resolve a re-exported kernel on first access, then cache it."""
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(
        importlib.import_module(f"{__name__}.{_MODULE_OF[name]}"),
        name,
    )
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULE_OF})
