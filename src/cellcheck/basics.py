"""Scalar helpers required for Part A."""
def soh_percent(capacity_ah, nominal_ah):
    """Return capacity as a percentage of positive nominal capacity."""
    if nominal_ah <= 0:
        raise ValueError("nominal capacity must be positive")
    return 100.0 * capacity_ah / nominal_ah

def c_rate(current_a, capacity_ah):
    """Return current divided by a positive capacity."""
    if capacity_ah <= 0:
        raise ValueError("capacity must be positive")
    return current_a / capacity_ah

def energy_wh(capacity_ah, voltage_v):
    """Return energy in watt-hours."""
    return capacity_ah * voltage_v

def charge_time_hours(capacity_ah, current_a, efficiency=0.95):
    """Return charging time in hours at the specified current and efficiency."""
    if current_a <= 0 or not 0 < efficiency <= 1:
        raise ValueError("positive current and efficiency in (0, 1] required")
    return capacity_ah / (current_a * efficiency)
