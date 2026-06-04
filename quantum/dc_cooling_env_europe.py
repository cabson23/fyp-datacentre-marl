"""
European DC cooling environment for quantum RL experiments.
Uses real EPW weather data and ENTSO-E carbon intensity data per city.

This replaces the original Arizona-flavored synthetic environment.
"""

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd


CITY_TO_EPW = {
    'NO_Oslo': 'NOR_OS_Oslo.Blindern.014920_TMYx.2011-2025.epw',
    'SE_Stockholm': 'SWE_ST_Stockholm.024850_TMYx.2011-2025.epw',
    'FR_Paris': 'FRA_IF_Paris-Orly.AP.071490_TMYx.2011-2025.epw',
    'ES_Madrid': 'ESP_MD_Madrid-Barajas-Suarez.AP.082210_TMYx.2011-2025.epw',
    'DK_Copenhagen': 'DNK_HS_Copenhagen-Kastrup.AP.061800_TMYx.2011-2025.epw',
    'IT_Milan': 'ITA_LM_Milano-Linate.AP.160800_TMYx.2011-2025.epw',
    'DE_Frankfurt': 'DEU_HE_Frankfurt.AP.106370_TMYx.2011-2025.epw',
    'NL_Amsterdam': 'NLD_NH_Amsterdam-Schipol.AP.062400_TMYx.2011-2025.epw',
    'CZ_Prague': 'CZE_PM_Praha-Ruzyne.AP.115180_TMYx.2011-2025.epw',
    'PL_Warsaw': 'POL_MZ_Okecie-Warszawa-Chopina.Intl.AP.123750_TMYx.2011-2025.epw',
}


class EuropeanDCCoolingEnv(gym.Env):
    """
    Simplified DC cooling environment using real European data.
    
    Observation (4-dim, normalized 0-1):
        0: Ambient temperature (from EPW)
        1: Internal DC temperature relative to setpoint
        2: Current cooling power
        3: Current grid CI (key signal for carbon-aware behavior)
    
    Actions (3 discrete):
        0: Lower setpoint (more cooling, more power)
        1: Maintain setpoint
        2: Raise setpoint (less cooling, less power, risk of overheat)
    
    Reward = -energy_cost - 0.5 * carbon_cost - 5.0 * ASHRAE_violation
    
    Each episode = 96 timesteps = 24 hours at 15-min resolution.
    """
    
    def __init__(self, city='PL_Warsaw',
                 data_dir='../sustaindc/dc-rl/data',
                 thermal_mass=500.0,
                 heat_transfer_coeff=80.0,
                 ashrae_low=18.0,
                 ashrae_high=27.0,
                 episode_length=96):
        super().__init__()
        
        self.city = city
        self.thermal_mass = thermal_mass
        self.heat_transfer_coeff = heat_transfer_coeff
        self.ashrae_low = ashrae_low
        self.ashrae_high = ashrae_high
        self.episode_length = episode_length
        
        # Load real European weather data (EPW format, column 6 is dry-bulb temp)
        epw_path = os.path.join(data_dir, 'Weather', CITY_TO_EPW[city])
        if not os.path.exists(epw_path):
            raise FileNotFoundError(f"EPW file not found: {epw_path}")
        weather = pd.read_csv(epw_path, skiprows=8, header=None)
        self.ambient_temps = weather.iloc[:, 6].astype(float).values[:8760]
        
        # Interpolate hourly weather to 15-minute granularity
        x_old = np.arange(8760)
        x_new = np.linspace(0, 8759, 8760 * 4)
        self.ambient_temps = np.interp(x_new, x_old, self.ambient_temps)
        
        # Load real ENTSO-E CI data
        ci_path = os.path.join(data_dir, 'CarbonIntensity', f'{city}.csv')
        if not os.path.exists(ci_path):
            raise FileNotFoundError(f"CI file not found: {ci_path}")
        ci_df = pd.read_csv(ci_path)
        self.ci_values = ci_df['avg_CI'].astype(float).values[:8760]
        self.ci_values = np.interp(x_new, x_old, self.ci_values)
        
        # Track CI stats for normalization
        self.ci_max = float(np.nanmax(self.ci_values))
        self.ci_min = float(np.nanmin(self.ci_values))
        
        # Observation and action spaces
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start time during the year
        self.t_start = self.np_random.integers(0, 8760 * 4 - self.episode_length - 1)
        self.t = 0
        self.internal_temp = 22.0  # Start at midpoint of ASHRAE
        self.cooling_power = 0.5   # Start at mid-power
        self.setpoint = 22.0
        return self._get_obs(), {}
    
    def _get_obs(self):
        idx = self.t_start + self.t
        ambient_norm = np.clip(self.ambient_temps[idx] / 45.0, 0.0, 1.0)
        internal_norm = np.clip((self.internal_temp - 10.0) / 30.0, 0.0, 1.0)
        cooling_norm = float(self.cooling_power)
        ci_norm = float((self.ci_values[idx] - self.ci_min) / (self.ci_max - self.ci_min + 1e-9))
        return np.array([ambient_norm, internal_norm, cooling_norm, ci_norm], dtype=np.float32)
    
    def step(self, action):
        idx = self.t_start + self.t
        
        # Apply action to setpoint
        if action == 0:
            self.setpoint = max(self.ashrae_low, self.setpoint - 0.5)
        elif action == 2:
            self.setpoint = min(self.ashrae_high, self.setpoint + 0.5)
        # action == 1: maintain
        
        # Cooling power tracks setpoint with smoothing
        deviation = self.internal_temp - self.setpoint
        target_power = np.clip(0.5 + 0.1 * deviation, 0.0, 1.0)
        self.cooling_power = 0.7 * self.cooling_power + 0.3 * target_power
        
        # Thermal dynamics
        ambient = self.ambient_temps[idx]
        heat_in_from_ambient = self.heat_transfer_coeff * (ambient - self.internal_temp) * 0.001
        cooling_effect = 5.0 * self.cooling_power
        it_load_heat = 3.0  # Constant IT load
        dT = (it_load_heat + heat_in_from_ambient - cooling_effect) / self.thermal_mass * 60.0
        self.internal_temp += dT
        self.internal_temp = np.clip(self.internal_temp, 10.0, 40.0)
        
        # Reward components
        ci = self.ci_values[idx]
        ci_normalized = (ci - self.ci_min) / (self.ci_max - self.ci_min + 1e-9)
        
        energy_cost = float(self.cooling_power)
        carbon_cost = float(self.cooling_power * ci_normalized)
        
        # ASHRAE violation penalty
        if self.internal_temp < self.ashrae_low:
            violation = self.ashrae_low - self.internal_temp
        elif self.internal_temp > self.ashrae_high:
            violation = self.internal_temp - self.ashrae_high
        else:
            violation = 0.0
        
        reward = -energy_cost - 0.5 * carbon_cost - 5.0 * violation
        
        # Episode termination
        self.t += 1
        terminated = self.t >= self.episode_length
        
        info = {
            'ambient_temp': float(ambient),
            'internal_temp': float(self.internal_temp),
            'cooling_power': float(self.cooling_power),
            'setpoint': float(self.setpoint),
            'ci': float(ci),
            'energy_cost': energy_cost,
            'carbon_cost': carbon_cost,
            'violation': float(violation),
        }
        
        return self._get_obs(), float(reward), terminated, False, info


if __name__ == "__main__":
    # Quick test
    env = EuropeanDCCoolingEnv(city='PL_Warsaw', data_dir='../sustaindc/dc-rl/data')
    obs, _ = env.reset(seed=42)
    print(f"Initial obs: {obs}")
    total_reward = 0
    for _ in range(96):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        total_reward += reward
        if done:
            break
    print(f"Random policy total reward (1 episode, 96 steps): {total_reward:.2f}")
    print(f"Final internal temp: {info['internal_temp']:.2f} °C")
    print(f"Avg ambient: {env.ambient_temps[env.t_start:env.t_start+96].mean():.2f} °C")
    print(f"Avg CI: {env.ci_values[env.t_start:env.t_start+96].mean():.2f} gCO2/kWh")
