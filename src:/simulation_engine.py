"""
simulation_engine.py
--------------------
Generates synthetic fluid dynamics / heat transfer simulation data.
Each run represents one unique physics parameter combination.
"""

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


class SimulationEngine:
    """
    Generates synthetic simulation outputs for heat-transfer / fluid-dynamics.
    Uses ThreadPoolExecutor for parallel batch generation.
    """

    PARAM_RANGES = {
        "reynolds_number":   (100, 10000),
        "prandtl_number":    (0.5, 10.0),
        "inlet_temperature": (300, 800),
        "inlet_velocity":    (0.1, 50.0),
        "pipe_diameter":     (0.01, 0.5),
        "fluid_viscosity":   (1e-4, 1e-2),
        "wall_heat_flux":    (500, 50000),
    }

    def _run_single(self, sim_id: int) -> dict:
        params = {k: np.random.uniform(*v) for k, v in self.PARAM_RANGES.items()}
        Re   = params["reynolds_number"]
        Pr   = params["prandtl_number"]
        vel  = params["inlet_velocity"]
        D    = params["pipe_diameter"]
        T_in = params["inlet_temperature"]

        nusselt       = 0.023 * (Re ** 0.8) * (Pr ** 0.4)
        h             = nusselt * 0.6 / D
        f             = 0.316 * Re ** (-0.25)
        pressure_drop = f * (1.0 / D) * 0.5 * 1000 * vel ** 2
        T_out         = T_in + (params["wall_heat_flux"] / (h + 1e-9)) * 0.01

        if np.random.rand() < 0.03:
            nusselt       *= np.random.uniform(5, 15)
            pressure_drop *= np.random.uniform(10, 30)

        return {
            "sim_id": sim_id,
            **params,
            "nusselt_number":      nusselt,
            "heat_transfer_coeff": h,
            "pressure_drop":       pressure_drop,
            "outlet_temperature":  T_out,
            "convergence_flag":    int(np.random.rand() > 0.05),
        }

    def generate_batch(self, n: int = 5000, workers: int = 8) -> pd.DataFrame:
        results = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(self._run_single, i): i for i in range(n)}
            for f in tqdm(as_completed(futures), total=n, desc="Simulating"):
                results.append(f.result())
        return pd.DataFrame(results).sort_values("sim_id").reset_index(drop=True)
