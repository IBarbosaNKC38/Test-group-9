"""Part E: chemistry-specific battery cells, histories, packs and a fleet."""
from abc import ABC, abstractmethod
import numpy as np
from .basics import soh_percent, health_status, energy_wh
from .numerics import remaining_useful_life

class CycleHistory:
    """Sorted copy of measurements for one cell."""
    REQUIRED = ("cycle", "capacity_ah", "internal_resistance_mohm", "avg_temp_c")

    def __init__(self, df):
        """Validate required columns and sort an independent copy."""
        missing = set(self.REQUIRED) - set(df.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        self.df = df.sort_values("cycle").reset_index(drop=True).copy()

    def __len__(self):
        """Return the number of measurements."""
        return len(self.df)

    def cycles(self):
        """Return cycle numbers."""
        return self.df["cycle"].to_numpy(copy=True)

    def capacity(self):
        """Return measured capacities in Ah."""
        return self.df["capacity_ah"].to_numpy(dtype=float, copy=True)

    def resistance(self):
        """Return measured internal resistance in milliohms."""
        return self.df["internal_resistance_mohm"].to_numpy(dtype=float, copy=True)

    def temperatures(self):
        """Return average temperatures in degrees Celsius."""
        return self.df["avg_temp_c"].to_numpy(dtype=float, copy=True)

    def latest(self):
        """Return the most recent measurement as a dictionary."""
        if not len(self):
            raise RuntimeError("empty cycle history")
        return self.df.iloc[-1].to_dict()

class BatteryCell(ABC):
    """Abstract lithium-ion cell with chemistry-dependent properties."""

    def __init__(self, cell_id, nominal_capacity_ah):
        """Initialize a cell with positive nominal capacity."""
        if nominal_capacity_ah <= 0:
            raise ValueError("nominal capacity must be positive")
        self.cell_id = cell_id
        self.nominal_capacity_ah = nominal_capacity_ah
        self.history = None

    @property
    @abstractmethod
    def chemistry(self):
        """Chemistry name."""

    @property
    @abstractmethod
    def nominal_voltage_v(self):
        """Nominal voltage in volts."""

    @property
    @abstractmethod
    def max_temp_c(self):
        """Maximum safe temperature."""

    def attach_history(self, history):
        """Attach a validated CycleHistory instance."""
        if not isinstance(history, CycleHistory):
            raise TypeError("expected CycleHistory")
        self.history = history

    def current_capacity(self):
        """Return the most recent measured capacity in Ah."""
        if self.history is None or not len(self.history):
            raise RuntimeError("cell has no history")
        return float(self.history.capacity()[-1])

    def soh(self):
        """Return state of health in percent."""
        return soh_percent(self.current_capacity(), self.nominal_capacity_ah)

    def status(self):
        """Return the health classification."""
        return health_status(self.soh())

    def energy_wh(self):
        """Return stored energy in watt-hours using chemistry-specific voltage."""
        return energy_wh(self.current_capacity(), self.nominal_voltage_v)

    def is_temperature_safe(self, temp_c):
        """Check inclusive chemistry-specific operating range."""
        return 0 <= temp_c <= self.max_temp_c

    def predict_rul(self, threshold_pct=80):
        """Estimate remaining cycles; short history yields NaN if no model fits."""
        if self.history is None or not len(self.history):
            raise RuntimeError("cell has no history")
        if self.soh() < threshold_pct:
            return 0.0
        n = self.history.cycles()
        if len(np.unique(n)) < 2:
            return np.nan
        return remaining_useful_life(n, self.history.capacity(), self.nominal_capacity_ah,
                                    threshold_pct, degree=min(2, len(np.unique(n))-1))

    def __repr__(self):
        """Return a readable description."""
        return f"{type(self).__name__}({self.cell_id!r}, {self.nominal_capacity_ah} Ah)"

    def __lt__(self, other):
        """Compare battery cells by their current SOH."""
        if not isinstance(other, BatteryCell):
            return NotImplemented
        return self.soh() < other.soh()

class NMCCell(BatteryCell):
    """Nickel-manganese-cobalt cell."""
    @property
    def chemistry(self):
        """Return NMC."""
        return "NMC"
    @property
    def nominal_voltage_v(self):
        """Return nominal volts."""
        return 3.7
    @property
    def max_temp_c(self):
        """Return maximum safe Celsius."""
        return 45

class LFPCell(BatteryCell):
    """Lithium-iron-phosphate cell."""
    @property
    def chemistry(self):
        """Return LFP."""
        return "LFP"
    @property
    def nominal_voltage_v(self):
        """Return nominal volts."""
        return 3.2
    @property
    def max_temp_c(self):
        """Return maximum safe Celsius."""
        return 55

class NCACell(BatteryCell):
    """Nickel-cobalt-aluminium cell."""
    @property
    def chemistry(self):
        """Return NCA."""
        return "NCA"
    @property
    def nominal_voltage_v(self):
        """Return nominal volts."""
        return 3.6
    @property
    def max_temp_c(self):
        """Return maximum safe Celsius."""
        return 45

class BatteryPack:
    """Series-parallel pack containing cells of one chemistry."""

    def __init__(self, name, cells, series, parallel):
        """Validate dimensions and chemistry and store the components."""
        cells = list(cells)
        if not isinstance(series, int) or not isinstance(parallel, int) or series <= 0 or parallel <= 0 or len(cells) != series * parallel:
            raise ValueError("invalid pack dimensions")
        if len({c.chemistry for c in cells}) != 1:
            raise ValueError("pack cells must share a chemistry")
        self.name, self.cells, self.series, self.parallel = name, cells, series, parallel

    @property
    def voltage_v(self):
        """Return series voltage."""
        return self.series * self.cells[0].nominal_voltage_v

    @property
    def capacity_ah(self):
        """Return parallel capacity limited by the weakest capacity."""
        return self.parallel * min(c.current_capacity() for c in self.cells)

    @property
    def energy_kwh(self):
        """Return stored pack energy in kWh."""
        return self.voltage_v * self.capacity_ah / 1000

    def weakest_cell(self):
        """Return the cell with the lowest SOH."""
        return min(self.cells)

    def __len__(self):
        """Return the number of cells."""
        return len(self.cells)

    def __iter__(self):
        """Iterate over the pack's cells."""
        return iter(self.cells)

class FleetAnalyzer:
    """Manage cells by ID and rank health across the fleet."""

    def __init__(self):
        """Initialize an empty fleet."""
        self.cells = {}

    def add_cell(self, cell):
        """Add or replace a BatteryCell by ID."""
        if not isinstance(cell, BatteryCell):
            raise TypeError("expected BatteryCell")
        self.cells[cell.cell_id] = cell

    def __len__(self):
        """Return fleet size."""
        return len(self.cells)

    def __getitem__(self, cell_id):
        """Look up a cell by ID."""
        return self.cells[cell_id]

    def rank_by_health(self):
        """Return cells in weak-to-strong SOH order."""
        return sorted(self.cells.values())

    def cells_needing_attention(self):
        """Return sorted IDs of nonhealthy cells."""
        return sorted(cid for cid, c in self.cells.items() if c.status() != "Healthy")

    @classmethod
    def from_dataframes(cls, clean_df, cells_df):
        """Build a fleet from cleaned measurements and chemistry metadata."""
        factory = {"NMC": NMCCell, "LFP": LFPCell, "NCA": NCACell}
        fleet = cls()
        for _, info in cells_df.iterrows():
            c = factory[info["chemistry"]](info["cell_id"], float(info["nominal_capacity_ah"]))
            c.attach_history(CycleHistory(clean_df[clean_df["cell_id"] == info["cell_id"]]))
            fleet.add_cell(c)
        return fleet
