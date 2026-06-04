import os
import numpy as np
import pandas as pd

import os

file_path = os.path.abspath(__file__)
PATH = os.path.split(os.path.dirname(file_path))[0]


def obtain_paths(location):
    """..."""
    # ── European locations (check FIRST to avoid substring collisions) ──
    if 'no_oslo' in location.lower():
        return ['', 'NOR_OS_Oslo.Blindern.014920_TMYx.2011-2025.epw']
    elif 'se_stockholm' in location.lower():
        return ['', 'SWE_ST_Stockholm.024850_TMYx.2011-2025.epw']
    elif 'fr_paris' in location.lower():
        return ['', 'FRA_IF_Paris-Orly.AP.071490_TMYx.2011-2025.epw']
    elif 'es_madrid' in location.lower():
        return ['', 'ESP_MD_Madrid-Barajas-Suarez.AP.082210_TMYx.2011-2025.epw']
    elif 'dk_copenhagen' in location.lower():
        return ['', 'DNK_HS_Copenhagen-Kastrup.AP.061800_TMYx.2011-2025.epw']
    elif 'nl_amsterdam' in location.lower():
        return ['', 'NLD_NH_Amsterdam-Schipol.AP.062400_TMYx.2011-2025.epw']
    elif 'it_milan' in location.lower():
        return ['', 'ITA_LM_Milano-Linate.AP.160800_TMYx.2011-2025.epw']
    elif 'de_frankfurt' in location.lower():
        return ['', 'DEU_HE_Frankfurt.AP.106370_TMYx.2011-2025.epw']
    elif 'cz_prague' in location.lower():
        return ['', 'CZE_PM_Praha-Ruzyne.AP.115180_TMYx.2011-2025.epw']
    elif 'pl_warsaw' in location.lower():
        return ['', 'POL_MZ_Okecie-Warszawa-Chopina.Intl.AP.123750_TMYx.2011-2025.epw']
    # ── US locations ──
    elif 'az' in location.lower():
        return ['AZ', 'USA_AZ_Phoenix-Sky.Harbor.epw']
    elif 'ca' in location.lower():
        return ['CA', 'USA_CA_San.Jose-Mineta.epw']
    elif 'ga' in location.lower():
        return ['GA', 'USA_GA_Atlanta-Hartsfield-Jackson.epw']
    elif 'il' in location.lower():
        return ['IL', 'USA_IL_Chicago.OHare.epw']
    elif 'ny' in location.lower():
        return ['NY', 'USA_NY_New.York-LaGuardia.epw']
    elif 'tx' in location.lower():
        return ['TX', 'USA_TX_Dallas-Fort.Worth.epw']
    elif 'va' in location.lower():
        return ['VA', 'USA_VA_Leesburg.Exec.epw']
    elif 'wa' in location.lower():
        return ['WA', 'USA_WA_Seattle-Tacoma.epw']
    else:
        raise ValueError(f"Location not found: {location}")

def get_energy_variables(state):
    """Obtain energy variables from the energy observation

    Args:
        state (List[float]): agent_dc observation

    Returns:
        List[float]: Subset of the agent_dc observation
    """
    energy_vars = np.hstack((state[4:7],(state[7]+state[8])/2))
    return energy_vars


# Function to get the initial index of the day of a given month from a time-stamped dataset
def get_init_day(start_month=0):
    """Obtain the initial day of the year to start the episode on

    Args:
        start_month (int, optional): Starting month. Defaults to 0.

    Returns:
        int: Day of the year corresponding to the first day of the month
    """
    assert 0 <= start_month <= 11, "start_month should be between 0 and 11 (inclusive, 0-based, 0=January, 11=December)."

    # Read the CSV file and parse dates from the 'timestamp' column
    df = pd.read_csv(PATH+'/data/CarbonIntensity/NY_NG_&_avgCI.csv', parse_dates=['timestamp'], usecols=['timestamp'])
    
    # Extract the month from each timestamp and add it as a new column to the DataFrame
    df['month'] = pd.DatetimeIndex(df['timestamp']).month
    
    # Find the first day of the specified start month
    init_day = df[df['month'] == start_month+1].index[0]
    
    # Return the day number (0-based)
    return int(init_day/24)
