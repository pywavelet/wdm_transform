"""Public package exports for the WDM transform scaffold."""

from .backends import Backend, get_backend, register_backend
from .datatypes import FrequencySeries, TimeSeries, WDM
from .layout import convert_legacy_wdm, pack_wdm, unpack_wdm
from .signal_processing import (
    matched_filter_snr_rfft,
    matched_filter_snr_wdm,
    noise_characteristic_strain,
    rfft_characteristic_strain,
    rfft_periodogram_characteristic_strain,
    wdm_inner_product,
    wdm_noise_variance,
)

__all__ = [
    "Backend",
    "FrequencySeries",
    "TimeSeries",
    "WDM",
    "convert_legacy_wdm",
    "pack_wdm",
    "unpack_wdm",
    "get_backend",
    "matched_filter_snr_rfft",
    "matched_filter_snr_wdm",
    "noise_characteristic_strain",
    "register_backend",
    "rfft_characteristic_strain",
    "rfft_periodogram_characteristic_strain",
    "wdm_inner_product",
    "wdm_noise_variance",
]
