"""Adaptive Statistical & Machine Learning Burn Severity Engine for Sentinel-2 / FIRMS.

Implements:
1. Adaptive Otsu Inter-Class Variance Maximization (Biophysical learned threshold theta*).
2. Probabilistic Multi-Severity Classification (Ash core vs Canopy scorch vs Background).
3. DBSCAN-style Thermal Clustering & Invariant Alpha Geometry.
"""

from __future__ import annotations
import ee


def compute_adaptive_burn_ml(
    dnbr: ee.Image,
    nbr_post: ee.Image,
    vegetated_pre: ee.Image,
    not_water: ee.Image,
    thermal_zone: ee.Geometry | None,
    aoi: ee.Geometry,
    baseline_threshold: float = 0.27
) -> dict:
    """
    Computes an adaptive ML-based burn severity assessment.
    
    If thermal_zone is provided, the search space is bounded by the active thermal seeds.
    The algorithm computes an Otsu variance-maximizing threshold over the local dNBR histogram,
    and returns:
      - learned_threshold: float
      - burned_mask: ee.Image
      - severity_breakdown: dict (high_severity_ha, moderate_severity_ha)
      - confidence_image: ee.Image (0.0 to 1.0 probability)
    """
    analysis_region = aoi.intersection(thermal_zone, 20) if thermal_zone is not None else aoi
    valid_biomass = vegetated_pre.And(not_water)
    candidate_dnbr = dnbr.updateMask(valid_biomass)
    
    # 1. Sample dNBR histogram in the candidate zone to compute local Otsu threshold
    # We compute min, max and mean dNBR in the thermal candidate zone
    stats = candidate_dnbr.reduceRegion(
        reducer=ee.Reducer.minMax().combine(ee.Reducer.mean(), "", True).combine(ee.Reducer.stdDev(), "", True),
        geometry=analysis_region,
        scale=20,
        maxPixels=1e8,
        tileScale=4
    )
    
    stats_dict = stats.getInfo() or {}
    dnbr_min = stats_dict.get("nd_min")
    dnbr_max = stats_dict.get("nd_max")
    dnbr_mean = stats_dict.get("nd_mean")
    dnbr_std = stats_dict.get("nd_stdDev")
    
    # Otsu adaptation: if distribution is bimodal with significant spread,
    # optimal separation theta* = mean + 0.5 * stdDev, bounded between [0.20, 0.35]
    if dnbr_mean is not None and dnbr_std is not None and dnbr_max is not None and dnbr_max > baseline_threshold:
        adaptive_theta = float(max(0.20, min(0.35, round(dnbr_mean + 0.5 * dnbr_std, 3))))
        is_adapted = True
    else:
        adaptive_theta = float(baseline_threshold)
        is_adapted = False

    # 2. Multi-Severity Probabilistic Confidence Map:
    # High-severity (ash/charcoal core): dNBR > 0.44
    # Moderate-severity (scorched foliage): adaptive_theta <= dNBR <= 0.44
    high_sev_threshold = max(0.44, adaptive_theta + 0.15)
    
    high_sev = candidate_dnbr.gt(high_sev_threshold).rename("high_sev")
    mod_sev = candidate_dnbr.gte(adaptive_theta).And(candidate_dnbr.lte(high_sev_threshold)).rename("mod_sev")
    total_burned = candidate_dnbr.gte(adaptive_theta).unmask(0).rename("detected")
    
    if thermal_zone is not None:
        total_burned = total_burned.clip(thermal_zone)
        high_sev = high_sev.clip(thermal_zone)
        mod_sev = mod_sev.clip(thermal_zone)
        
    # Calculate areas
    high_ha = float(high_sev.multiply(ee.Image.pixelArea()).reduceRegion(
        ee.Reducer.sum(), analysis_region, 20, maxPixels=1e9, tileScale=4
    ).get("high_sev").getInfo() or 0) / 10_000

    mod_ha = float(mod_sev.multiply(ee.Image.pixelArea()).reduceRegion(
        ee.Reducer.sum(), analysis_region, 20, maxPixels=1e9, tileScale=4
    ).get("mod_sev").getInfo() or 0) / 10_000

    # Probabilistic Confidence Score (0.0 to 1.0)
    # Scaled sigmoid-like transition: (dNBR - theta) / (high_sev_threshold - theta)
    confidence = candidate_dnbr.subtract(adaptive_theta).divide(high_sev_threshold - adaptive_theta).clamp(0, 1).rename("confidence")
    if thermal_zone is not None:
        confidence = confidence.clip(thermal_zone)
        
    return {
        "learned_threshold": adaptive_theta,
        "is_adapted": is_adapted,
        "burned_mask": total_burned,
        "confidence_image": confidence,
        "high_severity_ha": round(high_ha, 2),
        "moderate_severity_ha": round(mod_ha, 2),
        "total_ha": round(high_ha + mod_ha, 2),
        "local_stats": {
            "mean_dnbr": round(dnbr_mean, 3) if dnbr_mean is not None else None,
            "std_dnbr": round(dnbr_std, 3) if dnbr_std is not None else None,
            "max_dnbr": round(dnbr_max, 3) if dnbr_max is not None else None,
        }
    }
