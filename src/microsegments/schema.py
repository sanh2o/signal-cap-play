"""Two-track micro-segment axes, within-segment YMMV distributions, and era regimes.

Tracks:
  - Track A (Hiring & Labor): 30 CBSAs/Remote x 6 SOC clusters x 4 seniority x 3 credential x 3 sponsorship = 6,480 candidate cells (x 540 employer vacancy cells).
  - Track B (Partner Search): 25 major US CBSAs x 2 sexes x 5 age bands x 7 ACS detailed origin/demographic strata x 3 education/income quantiles x 2 intent horizons = 10,500 cells.

Every micro-segment stores within-cell parametric distributions and horizontal taste
shock variance (sigma_ymmv) so equilibrium outputs report P10/P25/P50/P75/P90/IQR
overlap instead of deterministic group-level claims.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal


@dataclass(frozen=True)
class HiringMarketAxes:
    """Axis definitions for Track A (Hiring & Labor Market)."""

    cbsas: tuple[str, ...] = (
        "12420_Austin", "19100_DFW", "26420_Houston", "41860_SF", "41940_SanJose",
        "42660_Seattle", "35620_NYC", "16980_Chicago", "14460_Boston", "31080_LA",
        "47900_DC", "12060_Atlanta", "19740_Denver", "38060_Phoenix", "33100_Miami",
        "37980_Philadelphia", "19820_Detroit", "33460_Minneapolis", "41740_SanDiego", "38900_Portland",
        "39580_Raleigh", "16740_Charlotte", "34980_Nashville", "41620_SLC", "45300_Tampa",
        "18140_Columbus", "38300_Pittsburgh", "26900_Indianapolis", "41180_StLouis", "00000_RemoteUS",
    )
    soc_clusters: tuple[str, ...] = (
        "Software_AI",
        "Other_Engineering_STEM",
        "Finance_Business",
        "Healthcare",
        "Skilled_Ops_Trades",
        "Early_Career_General",
    )
    seniority_bands: tuple[str, ...] = ("Entry_0_2y", "Mid_3_6y", "Senior_7_12y", "Staff_Exec_13p")
    credential_tiers: tuple[str, ...] = ("Tier1_Flagship", "Tier2_Standard", "Tier3_NonTrad_Bootcamp")
    sponsorship_regimes: tuple[str, ...] = ("Citizen_PR", "Transfer_EAD", "New_Visa_Sponsorship")

    @property
    def candidate_shape(self) -> tuple[int, int, int, int, int]:
        return (
            len(self.cbsas),
            len(self.soc_clusters),
            len(self.seniority_bands),
            len(self.credential_tiers),
            len(self.sponsorship_regimes),
        )

    @property
    def n_candidate_segments(self) -> int:
        return math.prod(self.candidate_shape)

    @property
    def vacancy_shape(self) -> tuple[int, int, int]:
        """Employer vacancies indexed by (cbsa, soc_cluster, sponsorship_policy_tier)."""
        return (len(self.cbsas), len(self.soc_clusters), len(self.sponsorship_regimes))

    @property
    def n_vacancy_segments(self) -> int:
        return math.prod(self.vacancy_shape)


@dataclass(frozen=True)
class PartnerMarketAxes:
    """Axis definitions for Track B (Partner-Search / Dating Market)."""

    cbsas: tuple[str, ...] = (
        "12420_Austin", "19100_DFW", "26420_Houston", "41860_SF", "41940_SanJose",
        "42660_Seattle", "35620_NYC", "16980_Chicago", "14460_Boston", "31080_LA",
        "47900_DC", "12060_Atlanta", "19740_Denver", "38060_Phoenix", "33100_Miami",
        "37980_Philadelphia", "19820_Detroit", "33460_Minneapolis", "41740_SanDiego", "38900_Portland",
        "39580_Raleigh", "16740_Charlotte", "34980_Nashville", "41620_SLC", "45300_Tampa",
    )
    sexes: tuple[str, ...] = ("Female", "Male")
    age_bands: tuple[str, ...] = ("22_25", "26_29", "30_34", "35_39", "40_47")
    origin_strata: tuple[str, ...] = (
        "South_Asian_Asian_Indian",
        "East_SE_Asian",
        "NonHisp_White",
        "NonHisp_Black",
        "Hispanic_Latino",
        "MENA_Other_Asian",
        "Multiracial_Other",
    )
    edu_income_quantiles: tuple[str, ...] = ("Q1_Lower", "Q2_Middle", "Q3_High")
    intent_horizons: tuple[str, ...] = ("Long_Term", "Exploratory_Short")

    @property
    def shape(self) -> tuple[int, int, int, int, int, int]:
        return (
            len(self.cbsas),
            len(self.sexes),
            len(self.age_bands),
            len(self.origin_strata),
            len(self.edu_income_quantiles),
            len(self.intent_horizons),
        )

    @property
    def n_segments(self) -> int:
        return math.prod(self.shape)


HIRING_AXES = HiringMarketAxes()
PARTNER_AXES = PartnerMarketAxes()


@dataclass(frozen=True)
class MicroSegmentDistribution:
    """Within-cell parametric distribution and YMMV dispersion bounds for one micro-segment."""

    track: Literal["hiring", "partner"]
    segment_id: int
    axis_indices: tuple[int, ...]
    population_weight: float
    # Vertical attribute Beta(alpha, beta) distribution (0..1 latent index)
    vertical_beta_a: float = 2.0
    vertical_beta_b: float = 2.0
    # Horizontal/idiosyncratic taste shock scale (drives within-segment YMMV overlap)
    sigma_ymmv: float = 0.35
    # Log-normal application/action-cost baseline
    action_cost_mu: float = 0.0
    action_cost_sigma: float = 0.4
    # Attention/screening bandwidth K on the receiving side
    screening_capacity_k: float = 12.0
    # Output outcome quantiles (populated after simulation runs)
    quantiles: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        if self.population_weight < 0.0 or not math.isfinite(self.population_weight):
            raise ValueError(f"Invalid population_weight: {self.population_weight}")
        if self.vertical_beta_a <= 0.0 or self.vertical_beta_b <= 0.0:
            raise ValueError("Beta parameters must be strictly positive")
        if self.sigma_ymmv <= 0.0:
            raise ValueError("sigma_ymmv must be strictly positive")
        if self.screening_capacity_k <= 0.0:
            raise ValueError("screening_capacity_k must be strictly positive")


@dataclass(frozen=True)
class PlatformEraRegime:
    """Platform objective, action cost, monetization, and signaling mechanism regime."""

    regime_id: str
    label: str
    era: str
    # Cost of sending one application / like relative to 2014-2019 baseline (=1.0)
    action_cost_multiplier: float
    # Optional hard cap on outbound signals per cycle (None = unlimited)
    signal_cap_k: int | None
    # Whether extra outbound priority boosts can be purchased with money
    paid_boost_enabled: bool
    # Fraction of organic free-tier impressions throttled behind paywalls (0..1)
    free_reach_throttle: float
    # Paid-boost price index relative to 2014-2019 baseline (=1.0)
    boost_price_index: float
    # Fraction of spent signal tokens refunded upon prompt accept/decline SLA
    sla_refund_fraction: float = 0.0
    # Whether matching clears in periodic batches (e.g., Gale-Shapley) vs. continuous FIFO
    batch_clearing: bool = False
    # Optional implicit subsidy factor (VC/growth subsidy offsetting user fees)
    implicit_subsidy_rate: float = 0.0


REGIME_ERA_2014_2019 = PlatformEraRegime(
    regime_id="era_2014_2019_subsidy",
    label="2014–2019 Implicit-Subsidy Growth Era",
    era="2014-2019",
    action_cost_multiplier=1.0,
    signal_cap_k=None,
    paid_boost_enabled=True,
    free_reach_throttle=0.10,
    boost_price_index=1.0,
    sla_refund_fraction=0.0,
    batch_clearing=False,
    implicit_subsidy_rate=0.35,
)

REGIME_ERA_2020_2026 = PlatformEraRegime(
    regime_id="era_2020_2026_squeeze",
    label="2020–2026 Post-Subsidy Monetization Squeeze & AI/Mass-Apply Era",
    era="2020-2026",
    action_cost_multiplier=0.08,
    signal_cap_k=None,
    paid_boost_enabled=True,
    free_reach_throttle=0.60,
    boost_price_index=2.5,
    sla_refund_fraction=0.0,
    batch_clearing=False,
    implicit_subsidy_rate=0.0,
)

COUNTERFACTUAL_MECHANISMS: tuple[PlatformEraRegime, ...] = (
    PlatformEraRegime(
        regime_id="M1_baseline_unlimited",
        label="M1: Unlimited Free + Paid Boosts (Current Baseline)",
        era="counterfactual",
        action_cost_multiplier=0.08,
        signal_cap_k=None,
        paid_boost_enabled=True,
        free_reach_throttle=0.60,
        boost_price_index=2.5,
    ),
    PlatformEraRegime(
        regime_id="M2_friction_tax_only",
        label="M2: Small Fixed Application Fee (No Cap)",
        era="counterfactual",
        action_cost_multiplier=0.65,
        signal_cap_k=None,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
    ),
    PlatformEraRegime(
        regime_id="M3_paid_super_signals",
        label="M3: Unlimited Free + Purchasable Super-Signals",
        era="counterfactual",
        action_cost_multiplier=0.08,
        signal_cap_k=None,
        paid_boost_enabled=True,
        free_reach_throttle=0.35,
        boost_price_index=3.0,
    ),
    PlatformEraRegime(
        regime_id="M4_unbuyable_k_cap",
        label="M4: Equal Non-Purchasable k-Token Cap (k=7)",
        era="counterfactual",
        action_cost_multiplier=0.08,
        signal_cap_k=7,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
    ),
    PlatformEraRegime(
        regime_id="M5_k_cap_sla_refund",
        label="M5: Equal k-Token Cap + Reply-SLA Refund (Anti-Ghosting)",
        era="counterfactual",
        action_cost_multiplier=0.08,
        signal_cap_k=7,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
        sla_refund_fraction=0.75,
    ),
    PlatformEraRegime(
        regime_id="M6_batch_gs_tokens",
        label="M6: k-Token Cap + SLA Refund + Batch Gale-Shapley Clearing",
        era="counterfactual",
        action_cost_multiplier=0.08,
        signal_cap_k=7,
        paid_boost_enabled=False,
        free_reach_throttle=0.0,
        boost_price_index=0.0,
        sla_refund_fraction=0.75,
        batch_clearing=True,
    ),
)
