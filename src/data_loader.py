"""
Data loading and synthetic data generation.
Generates data mimicking the UN Comtrade + CEPII Gravity + World Bank schema
described in Section 3.1 of Sellami et al. (2024).
"""

import os
import numpy as np
import pandas as pd

import config


def _generate_country_attributes(num_countries, seed_offset=0):
    """Generate realistic country-level economic attributes."""
    rng = np.random.RandomState(42 + seed_offset)
    # GDP in millions USD — log-normal to mimic real distribution
    gdp = np.exp(rng.normal(loc=10, scale=2.5, size=num_countries))
    # Population — log-normal
    pop = np.exp(rng.normal(loc=15, scale=2, size=num_countries))
    # GDP per capita
    gdpcap = gdp * 1e6 / pop  # GDP is in millions, pop is raw
    return gdp, pop, gdpcap


def generate_synthetic_data(sample_size=config.DEFAULT_SAMPLE_SIZE, seed=42):
    """
    Generate synthetic bilateral trade data matching the paper's schema.

    Returns a DataFrame with columns:
        reporterCode, partnerCode, cmdCode, refYear,
        gdp_o, gdp_d, gdpcap_o, gdpcap_d, pop_o, pop_d, dist,
        primaryValue
    """
    rng = np.random.RandomState(seed)

    num_reporters = config.NUM_REPORTERS
    num_partners = config.NUM_PARTNERS
    num_commodities = min(config.NUM_COMMODITIES, 1000)  # cap for tractability
    years = config.YEARS

    # Generate country attributes
    all_country_codes = list(range(max(num_reporters, num_partners)))
    gdp, pop, gdpcap = _generate_country_attributes(len(all_country_codes))

    # Pre-compute distance matrix (log-normal, in km)
    dist_matrix = np.exp(rng.normal(loc=8, scale=1, size=(len(all_country_codes), len(all_country_codes))))
    np.fill_diagonal(dist_matrix, 0)
    # Make symmetric
    dist_matrix = (dist_matrix + dist_matrix.T) / 2

    # Sample trade records
    reporters = rng.randint(0, num_reporters, size=sample_size)
    partners = rng.randint(0, num_partners, size=sample_size)
    # Avoid self-trade
    mask = reporters == partners
    partners[mask] = (partners[mask] + 1) % num_partners

    cmd_codes = rng.randint(0, num_commodities, size=sample_size)
    ref_years = rng.choice(years, size=sample_size)

    # Generate trade values using a gravity-like model:
    # log(trade) ~ log(gdp_o * gdp_d) - log(dist) + noise
    gdp_o = gdp[reporters]
    gdp_d = gdp[partners]
    pop_o = pop[reporters]
    pop_d = pop[partners]
    gdpcap_o = gdpcap[reporters]
    gdpcap_d = gdpcap[partners]
    dist = dist_matrix[reporters, partners]

    # Gravity-inspired trade value generation
    log_trade = (
        0.8 * np.log1p(gdp_o)
        + 0.6 * np.log1p(gdp_d)
        - 0.3 * np.log1p(dist)
        + 0.1 * (ref_years - 2017)  # slight time trend
        + rng.normal(0, 2, size=sample_size)
    )
    primary_value = np.exp(log_trade).clip(min=0)
    # Scale to millions USD
    primary_value = primary_value / 1e6

    df = pd.DataFrame({
        "reporterCode": reporters,
        "partnerCode": partners,
        "cmdCode": cmd_codes,
        "refYear": ref_years,
        "gdp_o": gdp_o,
        "gdp_d": gdp_d,
        "gdpcap_o": gdpcap_o,
        "gdpcap_d": gdpcap_d,
        "pop_o": pop_o,
        "pop_d": pop_d,
        "dist": dist,
        "primaryValue": primary_value,
    })

    return df


def load_or_generate_data(data_path=None, sample_size=config.DEFAULT_SAMPLE_SIZE):
    """
    Load real data from CSV if available, otherwise generate synthetic data.

    To use real data, place a CSV file at data/trade_data.csv with columns:
        reporterCode, partnerCode, cmdCode, refYear,
        gdp_o, gdp_d, gdpcap_o, gdpcap_d, pop_o, pop_d, dist,
        primaryValue
    """
    if data_path and os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
        print(f"  Loaded {len(df):,} records")
        return df

    default_path = os.path.join(config.DATA_DIR, "trade_data.csv")
    if os.path.exists(default_path):
        print(f"Loading data from {default_path}...")
        df = pd.read_csv(default_path)
        print(f"  Loaded {len(df):,} records")
        return df

    print(f"Generating synthetic trade data ({sample_size:,} records)...")
    df = generate_synthetic_data(sample_size=sample_size)
    print(f"  Generated {len(df):,} records")
    print(f"  Reporters: {df['reporterCode'].nunique()}, "
          f"Partners: {df['partnerCode'].nunique()}, "
          f"Commodities: {df['cmdCode'].nunique()}, "
          f"Years: {sorted(df['refYear'].unique())}")
    return df
