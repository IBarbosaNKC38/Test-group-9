"""Parts A and B: scalar battery calculations and decisions."""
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

def health_status(soh):
    """Classify an SOH percentage in the valid interval [0, 120]."""
    if not 0 <= soh <= 120:
        raise ValueError("SOH outside [0, 120]")
    if soh >= 90:
        return "Healthy"
    if soh >= 80:
        return "Degraded"
    return "End-of-Life"

def first_cycle_below(capacities, nominal_ah, threshold_pct=80):
    """Return the first zero-based cycle below the specified SOH, or None."""
    if nominal_ah <= 0:
        raise ValueError("nominal capacity must be positive")
    for cycle, capacity in enumerate(capacities):
        if soh_percent(capacity, nominal_ah) < threshold_pct:
            return cycle
    return None

def count_temperature_violations(temps, low=0.0, high=45.0):
    """Count temperatures strictly outside the inclusive safe range."""
    if low > high:
        raise ValueError("low cannot exceed high")
    count = 0
    for temp in temps:
        if temp < low or temp > high:
            count += 1
    return count

def status_counts(soh_values):
    """Count each health status, including classes with zero observations."""
    counts = {"Healthy": 0, "Degraded": 0, "End-of-Life": 0}
    for soh in soh_values:
        counts[health_status(soh)] += 1
    return counts
