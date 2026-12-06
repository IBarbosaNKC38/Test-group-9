"""Scalar helpers required for Part E."""
def soh_percent(capacity_ah, nominal_ah):
    """Return capacity as a percentage of positive nominal capacity."""
    if nominal_ah <= 0:
        raise ValueError("nominal capacity must be positive")
    return 100.0 * capacity_ah / nominal_ah

def energy_wh(capacity_ah, voltage_v):
    """Return energy in watt-hours."""
    return capacity_ah * voltage_v

def health_status(soh):
    """Classify an SOH percentage in the valid interval [0, 120]."""
    if not 0 <= soh <= 120:
        raise ValueError("SOH outside [0, 120]")
    if soh >= 90:
        return "Healthy"
    if soh >= 80:
        return "Degraded"
    return "End-of-Life"
