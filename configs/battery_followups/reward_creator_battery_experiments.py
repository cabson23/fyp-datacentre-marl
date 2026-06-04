# File where the rewards are defined
import numpy as np
from collections import deque

energy_history = deque(maxlen=10000)

def update_energy_history(value: float):
    """
    Update the global energy history deque with a new value.

    Args:
        value (float): The new energy value to add.
    """
    energy_history.append(value)

def normalize_energy(value: float):
    """
    Normalize the energy value based on the energy history, clipping outliers.

    Args:
        value (float): The energy value to normalize.

    Returns:
        float: The normalized energy value.
    """
    if len(energy_history) < 2:  # Avoid division by zero with too few samples
        return 0.0  # Default normalized value when history is insufficient

    # Convert history to a numpy array for processing
    history_array = np.array(energy_history)

    # Clip outliers (e.g., values beyond 1.5 times the interquartile range)
    q1 = np.percentile(history_array, 25)
    q3 = np.percentile(history_array, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Apply clipping
    clipped_history = np.clip(history_array, lower_bound, upper_bound)

    # Calculate mean and std from clipped values
    mean = np.mean(clipped_history)
    std = np.std(clipped_history)
    return (value - mean) / (std if std > 0 else 1)  # Prevent division by zero


def default_ls_reward(params: dict) -> float:
    """
    Calculates a reward value based on normalized load shifting.

    Args:
        params (dict): Dictionary containing parameters:
            norm_load_left (float): Normalized load left.
            out_of_time (bool): Indicator (alarm) whether the agent is in the last hour of the day.
            penalty (float): Penalty value.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    update_energy_history(total_energy)  # Update the energy history deque
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    # Overdue Tasks Penalty (scaled)
    overdue_penalty_scale = 0.3  # Adjust this scaling factor as needed
    overdue_penalty_bias = 0.3
    # tasks_overdue_penalty = -overdue_penalty_scale * np.log(params['ls_overdue_penalty'] + 1) # +1 to avoid log(0) and be always negative
    tasks_overdue_penalty = -overdue_penalty_scale * np.sqrt(params['ls_overdue_penalty']) + overdue_penalty_bias # To have a +1 if the number of overdue tasks is 0, and a negative value otherwise
    # Oldest Task Age Penalty
    age_penalty_scale = 0.1  # Adjust this scaling factor as needed
    tasks_age_penalty = -age_penalty_scale * params['ls_oldest_task_age']  # Assume normalized between 0 and 1

    # Total Reward
    total_reward = footprint_reward + tasks_overdue_penalty + tasks_age_penalty
    clipped_reward = np.clip(total_reward, -10, 10)

    return clipped_reward


def default_dc_reward(params: dict) -> float:
    """
    Calculates a reward value based on the data center's total ITE Load and CT Cooling load.

    Args:
        params (dict): Dictionary containing parameters:
            data_center_total_ITE_Load (float): Total ITE Load of the data center.
            CT_Cooling_load (float): CT Cooling load of the data center.
            energy_lb (float): Lower bound of the energy.
            energy_ub (float): Upper bound of the energy.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def default_bat_reward(params: dict) -> float:
    """
    Calculates a reward value based on the battery usage.

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_with_battery (float): Total energy with battery.
            norm_CI (float): Normalized Carbon Intensity.
            dcload_min (float): Minimum DC load.
            dcload_max (float): Maximum DC load.

    Returns:
        float: Reward value.
    """
    # Energy part of the reward
    total_energy = params['bat_total_energy_with_battery_KWh']
    norm_total_energy = normalize_energy(total_energy)  # Normalize using the deque
    norm_ci = params['norm_CI']
    
    footprint_reward = -1.0 * (norm_ci * norm_total_energy / 0.50)  # Mean and std reward. Negate to maximize reward and minimize energy consumption
    
    return footprint_reward


def custom_agent_reward(params: dict) -> float:
    """
    A template for creating a custom agent reward function.

    Args:
        params (dict): Dictionary containing custom parameters for reward calculation.

    Returns:
        float: Custom reward value. Currently returns 0.0 as a placeholder.
    """
    # read reward input parameters from dict object
    # custom reward calculations 
    custom_reward = 0.0 # update with custom reward shaping 
    return custom_reward

# Example of ToU reward based on energy usage and price of electricity
# ToU reward is based on the ToU (Time of Use) of the agent, which is the amount of the energy time
# the agent spends on the grid times the price of the electricity.
# This example suppose that inside the params there are the following keys:
#   - 'energy_usage': the energy usage of the agent
#   - 'hour': the hour of the day
def tou_reward(params: dict) -> float:
    """
    Calculates a reward value based on the Time of Use (ToU) of energy.

    Args:
        params (dict): Dictionary containing parameters:
            energy_usage (float): The energy usage of the agent.
            hour (int): The current hour of the day (24-hour format).

    Returns:
        float: Reward value.
    """
    
    # ToU dict: {Hour, price}
    tou = {0: 0.25,
           1: 0.25,
           2: 0.25,
           3: 0.25,
           4: 0.25,
           5: 0.25,
           6: 0.41,
           7: 0.41,
           8: 0.41,
           9: 0.41,
           10: 0.41,
           11: 0.30,
           12: 0.30,
           13: 0.30,
           14: 0.30,
           15: 0.30,
           16: 0.27,
           17: 0.27,
           18: 0.27,
           19: 0.27,
           20: 0.27,
           21: 0.27,
           22: 0.25,
           23: 0.25,
           }
    
    # Obtain the price of electricity at the current hour
    current_price = tou[params['hour']]
    # Obtain the energy usage
    energy_usage = params['bat_total_energy_with_battery_KWh']
    
    # The reward is negative as the agent's objective is to minimize energy cost
    tou_reward = -1.0 * energy_usage * current_price

    return tou_reward


def renewable_energy_reward(params: dict) -> float:
    """
    Calculates a reward value based on the usage of renewable energy sources.

    Args:
        params (dict): Dictionary containing parameters:
            renewable_energy_ratio (float): Ratio of energy coming from renewable sources.
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('renewable_energy_ratio') is not None, 'renewable_energy_ratio is not defined. This parameter should be included using some external dataset and added to the reward_info dictionary'
    renewable_energy_ratio = params['renewable_energy_ratio'] # This parameter should be included using some external dataset
    total_energy_consumption = params['bat_total_energy_with_battery_KWh']
    factor = 1.0 # factor to scale the weight of the renewable energy usage

    # Reward = maximize renewable energy usage - minimize total energy consumption
    reward = factor * renewable_energy_ratio  -1.0 * total_energy_consumption
    return reward


def energy_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on energy efficiency.

    Args:
        params (dict): Dictionary containing parameters:
            ITE_load (float): The amount of energy spent on computation (useful work).
            total_energy_consumption (float): Total energy consumption of the data center.

    Returns:
        float: Reward value.
    """
    it_equipment_power = params['dc_ITE_total_power_kW']  
    total_power_consumption = params['dc_total_power_kW']  
    
    reward = it_equipment_power / total_power_consumption
    return reward


def energy_PUE_reward(params: dict) -> float:
    """
    Calculates a reward value based on Power Usage Effectiveness (PUE).

    Args:
        params (dict): Dictionary containing parameters:
            total_energy_consumption (float): Total energy consumption of the data center.
            it_equipment_energy (float): Energy consumed by the IT equipment.

    Returns:
        float: Reward value.
    """
    total_power_consumption = params['dc_total_power_kW']  
    it_equipment_power = params['dc_ITE_total_power_kW']  
    
    # Calculate PUE
    pue = total_power_consumption / it_equipment_power if it_equipment_power != 0 else float('inf')
    
    # We aim to get PUE as close to 1 as possible, hence we take the absolute difference between PUE and 1
    # We use a negative sign since RL seeks to maximize reward, but we want to minimize PUE
    reward = -abs(pue - 1)
    
    return reward


def temperature_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of cooling in the data center.

    Args:
        params (dict): Dictionary containing parameters:
            current_temperature (float): Current temperature in the data center.
            optimal_temperature_range (tuple): Tuple containing the minimum and maximum optimal temperatures for the data center.

    Returns:
        float: Reward value.
    """
    assert params.get('optimal_temperature_range') is not None, 'optimal_temperature_range is not defined. This parameter should be added to the reward_info dictionary'
    current_temperature = params['dc_int_temperature'] 
    optimal_temperature_range = params['optimal_temperature_range']
    min_temp, max_temp = optimal_temperature_range
    
    if min_temp <= current_temperature <= max_temp:
        reward = 1.0
    else:
        if current_temperature < min_temp:
            reward = -abs(current_temperature - min_temp)
        else:
            reward = -abs(current_temperature - max_temp)
    return reward

def water_usage_efficiency_reward(params: dict) -> float:
    """
    Calculates a reward value based on the efficiency of water usage in the data center.
    
    A lower value of water usage results in a higher reward, promoting sustainability
    and efficiency in water consumption.

    Args:
        params (dict): Dictionary containing parameters:
            dc_water_usage (float): The amount of water used by the data center in a given period.

    Returns:
        float: Reward value. The reward is higher for lower values of water usage, 
        promoting reduced water consumption.
    """
    dc_water_usage = params['dc_water_usage']
    
    # Calculate the reward. This is a simple inverse relationship; many other functions could be applied.
    # Adjust the scalar as needed to fit the scale of your rewards or to emphasize the importance of water savings.
    reward = -0.01 * dc_water_usage
    
    return reward

# Other reward methods can be added here.
# ============================================================
# MULTI-OBJECTIVE WEIGHTED REWARD FUNCTIONS (Phase B)
# ============================================================
# These reward functions allow explicit weighting of energy,
# water, and carbon objectives. The weights are set via the
# function name suffix: e.g., 'mo_reward_energy' prioritises energy.
#
# Add these functions to utils/reward_creator.py, just ABOVE
# the REWARD_METHOD_MAP dictionary, and add the new entries
# to REWARD_METHOD_MAP as shown at the bottom of this file.
# ============================================================

# --- Shared multi-objective reward core ---

def _multi_objective_reward(params: dict, w_energy: float, w_carbon: float, w_water: float) -> float:
    
    # --- Energy component (normalised, already -1 to 1) ---
    total_energy = params['bat_total_energy_with_battery_KWh']
    update_energy_history(total_energy)
    norm_total_energy = normalize_energy(total_energy)
    energy_reward = -1.0 * norm_total_energy

    # --- Carbon component: couples CI to energy use ---
    # Rewards low energy use at high CI, penalises high energy use at high CI.
    # When CI is low, signal is small (carbon doesn't matter much).
    # This makes carbon distinct from raw energy by rewarding *timing*, not *amount*.
    norm_ci = params['norm_CI']
    carbon_reward = -1.0 * norm_ci * norm_total_energy

    # --- Water component (normalised to -1 to 1 range) ---
    # Typical water usage range: 1000-1800 L, centre ~1400
    # Normalise: (value - 1400) / 400 to bring to ~[-1, 1]
    dc_water_usage = params.get('dc_water_usage', 1400)
    water_norm = (dc_water_usage - 1350.0) / 200.0
    water_reward = -1.0 * water_norm

    # --- Weighted combination ---
    total_reward = (w_energy * energy_reward +
                    w_carbon * carbon_reward +
                    w_water  * water_reward)

    return np.clip(total_reward, -10, 10)


# --- Load Shifting agent: multi-objective with task penalty ---

def _mo_ls_reward(params: dict, w_energy: float, w_carbon: float, w_water: float) -> float:
    """
    Multi-objective reward for Load Shifting agent.
    Includes task overdue penalties on top of the weighted objectives.
    """
    base_reward = _multi_objective_reward(params, w_energy, w_carbon, w_water)
    
    # Task penalties (same as default_ls_reward)
    overdue_penalty_scale = 0.3
    overdue_penalty_bias = 0.3
    tasks_overdue_penalty = -overdue_penalty_scale * np.sqrt(params['ls_overdue_penalty']) + overdue_penalty_bias
    
    age_penalty_scale = 0.1
    tasks_age_penalty = -age_penalty_scale * params['ls_oldest_task_age']
    
    total_reward = base_reward + tasks_overdue_penalty + tasks_age_penalty
    return np.clip(total_reward, -10, 10)


# ============================================================
# WEIGHT PRESET FUNCTIONS
# ============================================================
# Each preset defines a different priority ordering.
# Format: mo_{agent}_{preset}
#
# Presets:
#   balanced  = equal weights (0.33, 0.33, 0.33)
#   energy    = energy priority (0.6, 0.2, 0.2)
#   carbon    = carbon priority (0.2, 0.6, 0.2)
#   water     = water priority (0.2, 0.2, 0.6)
#   eco       = carbon + water focus (0.1, 0.45, 0.45)
# ============================================================

# --- BALANCED (equal weights) ---
def mo_ls_balanced(params): return _mo_ls_reward(params, 0.33, 0.33, 0.33)
def mo_dc_balanced(params): return _multi_objective_reward(params, 0.33, 0.33, 0.33)
def mo_bat_balanced(params): return _multi_objective_reward(params, 0.33, 0.33, 0.33)

# --- ENERGY PRIORITY ---
def mo_ls_energy(params): return _mo_ls_reward(params, 0.6, 0.2, 0.2)
def mo_dc_energy(params): return _multi_objective_reward(params, 0.6, 0.2, 0.2)
def mo_bat_energy(params): return _multi_objective_reward(params, 0.6, 0.2, 0.2)

# --- CARBON PRIORITY ---
def mo_ls_carbon(params): return _mo_ls_reward(params, 0.2, 0.6, 0.2)
def mo_dc_carbon(params): return _multi_objective_reward(params, 0.2, 0.6, 0.2)
def mo_bat_carbon(params): return _multi_objective_reward(params, 0.2, 0.6, 0.2)

# --- WATER PRIORITY ---
def mo_ls_water(params): return _mo_ls_reward(params, 0.2, 0.2, 0.6)
def mo_dc_water(params): return _multi_objective_reward(params, 0.2, 0.2, 0.6)
def mo_bat_water(params): return _multi_objective_reward(params, 0.2, 0.2, 0.6)

# --- ECO (carbon + water) ---
def mo_ls_eco(params): return _mo_ls_reward(params, 0.1, 0.45, 0.45)
def mo_dc_eco(params): return _multi_objective_reward(params, 0.1, 0.45, 0.45)
def mo_bat_eco(params): return _multi_objective_reward(params, 0.1, 0.45, 0.45)

# --- BALANCED with CI-weighted battery (experimental) ---
# ls and dc keep standard balanced weights (0.33, 0.33, 0.33).
# Battery agent gets w_e=0.1, w_c=0.7, w_w=0.2 so the CI×energy cross-term
# dominates, strengthening the temporal-arbitrage gradient for charge/discharge.
def mo_bat_balanced_ci(params): return _multi_objective_reward(params, 0.10, 0.70, 0.20)

# --- ARBITRAGE battery reward: w_e=0.0 removes the CI-independent energy penalty.
# The only signal is the CI×energy cross-term: charging is cheap at low CI and
# expensive at high CI, giving the correct temporal-arbitrage gradient.
# LS and DC agents still use mo_ls_balanced / mo_dc_balanced (0.33/0.33/0.33).
def mo_bat_arb(params): return _multi_objective_reward(params, 0.00, 0.80, 0.20)

# --- SHAPED arbitrage reward: adds an explicit per-step charge/discharge signal.
# arb_signal = delta_E_norm * (0.5 - norm_CI)
#   delta_E = E_with - E_without: +ve when charging, -ve when discharging.
#   (0.5 - norm_CI): +ve when CI is below median, -ve when above.
#   Product is +ve when (charging AND low CI) or (discharging AND high CI),
#   and -ve for the reverse — exact temporal-arbitrage gradient.
# Weight 1.5 on arb_signal makes it dominant over the 0.6 carbon cross-term.
def mo_bat_arb_shaped(params):
    E_with    = params['bat_total_energy_with_battery_KWh']
    E_without = params.get('bat_total_energy_without_battery_KWh', E_with)
    update_energy_history(E_with)
    norm_E  = normalize_energy(E_with)
    norm_ci = params['norm_CI']

    carbon_reward = -norm_ci * norm_E
    water_norm    = (params.get('dc_water_usage', 1400) - 1350.0) / 200.0
    water_reward  = -water_norm

    delta_E      = E_with - E_without          # +ve = charging, -ve = discharging
    delta_E_norm = np.clip(delta_E / max(E_without * 0.3, 5.0), -1.0, 1.0)
    arb_signal   = delta_E_norm * (0.5 - norm_ci)

    total = 0.60 * carbon_reward + 0.10 * water_reward + 1.50 * arb_signal
    return float(np.clip(total, -10, 10))

# ----- Energy-water sweep presets (carbon fixed at 0.20) -----
def mo_ls_sweep_w25(params): return _mo_ls_reward(params, 0.55, 0.2, 0.25)
def mo_dc_sweep_w25(params): return _multi_objective_reward(params, 0.55, 0.2, 0.25)
def mo_bat_sweep_w25(params): return _multi_objective_reward(params, 0.55, 0.2, 0.25)
def mo_ls_sweep_w30(params): return _mo_ls_reward(params, 0.5, 0.2, 0.3)
def mo_dc_sweep_w30(params): return _multi_objective_reward(params, 0.5, 0.2, 0.3)
def mo_bat_sweep_w30(params): return _multi_objective_reward(params, 0.5, 0.2, 0.3)
def mo_ls_sweep_w35(params): return _mo_ls_reward(params, 0.45, 0.2, 0.35)
def mo_dc_sweep_w35(params): return _multi_objective_reward(params, 0.45, 0.2, 0.35)
def mo_bat_sweep_w35(params): return _multi_objective_reward(params, 0.45, 0.2, 0.35)
def mo_ls_sweep_w40(params): return _mo_ls_reward(params, 0.4, 0.2, 0.4)
def mo_dc_sweep_w40(params): return _multi_objective_reward(params, 0.4, 0.2, 0.4)
def mo_bat_sweep_w40(params): return _multi_objective_reward(params, 0.4, 0.2, 0.4)
def mo_ls_sweep_w45(params): return _mo_ls_reward(params, 0.35, 0.2, 0.45)
def mo_dc_sweep_w45(params): return _multi_objective_reward(params, 0.35, 0.2, 0.45)
def mo_bat_sweep_w45(params): return _multi_objective_reward(params, 0.35, 0.2, 0.45)
def mo_ls_sweep_w50(params): return _mo_ls_reward(params, 0.3, 0.2, 0.5)
def mo_dc_sweep_w50(params): return _multi_objective_reward(params, 0.3, 0.2, 0.5)
def mo_bat_sweep_w50(params): return _multi_objective_reward(params, 0.3, 0.2, 0.5)
def mo_ls_sweep_w55(params): return _mo_ls_reward(params, 0.25, 0.2, 0.55)
def mo_dc_sweep_w55(params): return _multi_objective_reward(params, 0.25, 0.2, 0.55)
def mo_bat_sweep_w55(params): return _multi_objective_reward(params, 0.25, 0.2, 0.55)



# ============================================================
# ADD THESE TO REWARD_METHOD_MAP (inside reward_creator.py)
# ============================================================
# Add these entries to the existing REWARD_METHOD_MAP dict:
#
#     # Multi-objective presets
#     'mo_ls_balanced': mo_ls_balanced,
#     'mo_dc_balanced': mo_dc_balanced,
#     'mo_bat_balanced': mo_bat_balanced,
#     'mo_ls_energy': mo_ls_energy,
#     'mo_dc_energy': mo_dc_energy,
#     'mo_bat_energy': mo_bat_energy,
#     'mo_ls_carbon': mo_ls_carbon,
#     'mo_dc_carbon': mo_dc_carbon,
#     'mo_bat_carbon': mo_bat_carbon,
#     'mo_ls_water': mo_ls_water,
#     'mo_dc_water': mo_dc_water,
#     'mo_bat_water': mo_bat_water,
#     'mo_ls_eco': mo_ls_eco,
#     'mo_dc_eco': mo_dc_eco,
#     'mo_bat_eco': mo_bat_eco,
# ============================================================
# ============================================================
# CONFIGURE IN sustaindc.yaml (add these three lines):
#
# For balanced preset:
#   ls_reward: 'mo_ls_balanced'
#   dc_reward: 'mo_dc_balanced'
#   bat_reward: 'mo_bat_balanced'
#
# For carbon priority:
#   ls_reward: 'mo_ls_carbon'
#   dc_reward: 'mo_dc_carbon'
#   bat_reward: 'mo_bat_carbon'
#
# etc.
# ============================================================

REWARD_METHOD_MAP = {
    'default_dc_reward' : default_dc_reward,
    'default_bat_reward': default_bat_reward,
    'default_ls_reward' : default_ls_reward,
    # Add custom reward methods here
    'custom_agent_reward' : custom_agent_reward,
    'tou_reward' : tou_reward,
    'renewable_energy_reward' : renewable_energy_reward,
    'energy_efficiency_reward' : energy_efficiency_reward,
    'energy_PUE_reward' : energy_PUE_reward,
    'temperature_efficiency_reward' : temperature_efficiency_reward,
    'water_usage_efficiency_reward' : water_usage_efficiency_reward,
    # Multi-objective presets
    'mo_ls_balanced': mo_ls_balanced,
    'mo_dc_balanced': mo_dc_balanced,
    'mo_bat_balanced': mo_bat_balanced,
    'mo_ls_energy': mo_ls_energy,
    'mo_dc_energy': mo_dc_energy,
    'mo_bat_energy': mo_bat_energy,
    'mo_ls_carbon': mo_ls_carbon,
    'mo_dc_carbon': mo_dc_carbon,
    'mo_bat_carbon': mo_bat_carbon,
    'mo_ls_water': mo_ls_water,
    'mo_dc_water': mo_dc_water,
    'mo_bat_water': mo_bat_water,
    'mo_ls_eco': mo_ls_eco,
    'mo_dc_eco': mo_dc_eco,
    'mo_bat_eco': mo_bat_eco,
    'mo_bat_balanced_ci': mo_bat_balanced_ci,
    'mo_bat_arb': mo_bat_arb,
    'mo_bat_arb_shaped': mo_bat_arb_shaped,
    # Energy-water sweep presets
    'mo_ls_sweep_w25': mo_ls_sweep_w25,
    'mo_dc_sweep_w25': mo_dc_sweep_w25,
    'mo_bat_sweep_w25': mo_bat_sweep_w25,
    'mo_ls_sweep_w30': mo_ls_sweep_w30,
    'mo_dc_sweep_w30': mo_dc_sweep_w30,
    'mo_bat_sweep_w30': mo_bat_sweep_w30,
    'mo_ls_sweep_w35': mo_ls_sweep_w35,
    'mo_dc_sweep_w35': mo_dc_sweep_w35,
    'mo_bat_sweep_w35': mo_bat_sweep_w35,
    'mo_ls_sweep_w40': mo_ls_sweep_w40,
    'mo_dc_sweep_w40': mo_dc_sweep_w40,
    'mo_bat_sweep_w40': mo_bat_sweep_w40,
    'mo_ls_sweep_w45': mo_ls_sweep_w45,
    'mo_dc_sweep_w45': mo_dc_sweep_w45,
    'mo_bat_sweep_w45': mo_bat_sweep_w45,
    'mo_ls_sweep_w50': mo_ls_sweep_w50,
    'mo_dc_sweep_w50': mo_dc_sweep_w50,
    'mo_bat_sweep_w50': mo_bat_sweep_w50,
    'mo_ls_sweep_w55': mo_ls_sweep_w55,
    'mo_dc_sweep_w55': mo_dc_sweep_w55,
    'mo_bat_sweep_w55': mo_bat_sweep_w55,
}

def get_reward_method(reward_method : str = 'default_dc_reward'):
    """
    Maps the string identifier to the reward function

    Args:
        reward_method (string): Identifier for the reward function.

    Returns:
        function: Reward function.
    """
    assert reward_method in REWARD_METHOD_MAP.keys(), f"Specified Reward Method {reward_method} not in REWARD_METHOD_MAP"
    
    return REWARD_METHOD_MAP[reward_method]

