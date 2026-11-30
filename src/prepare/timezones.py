# Time zone per airport (offline, no timezonefinder).
# Default zone by state, then per-airport overrides for states that span two zones.
# Validated against SCHEDULED_TIME on January flights (standard time, no DST noise).
import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

STATE_TZ = {
    "AL": "America/Chicago",    "AK": "America/Anchorage",
    "AZ": "America/Phoenix",    "AR": "America/Chicago",
    "CA": "America/Los_Angeles", "CO": "America/Denver",
    "CT": "America/New_York",   "DE": "America/New_York",
    "DC": "America/New_York",   "FL": "America/New_York",
    "GA": "America/New_York",   "HI": "Pacific/Honolulu",
    "ID": "America/Boise",      "IL": "America/Chicago",
    "IN": "America/Indiana/Indianapolis", "IA": "America/Chicago",
    "KS": "America/Chicago",    "KY": "America/New_York",
    "LA": "America/Chicago",    "ME": "America/New_York",
    "MD": "America/New_York",   "MA": "America/New_York",
    "MI": "America/Detroit",    "MN": "America/Chicago",
    "MS": "America/Chicago",    "MO": "America/Chicago",
    "MT": "America/Denver",     "NE": "America/Chicago",
    "NV": "America/Los_Angeles", "NH": "America/New_York",
    "NJ": "America/New_York",   "NM": "America/Denver",
    "NY": "America/New_York",   "NC": "America/New_York",
    "ND": "America/Chicago",    "OH": "America/New_York",
    "OK": "America/Chicago",    "OR": "America/Los_Angeles",
    "PA": "America/New_York",   "RI": "America/New_York",
    "SC": "America/New_York",   "SD": "America/Chicago",
    "TN": "America/Chicago",    "TX": "America/Chicago",
    "UT": "America/Denver",     "VT": "America/New_York",
    "VA": "America/New_York",   "WA": "America/Los_Angeles",
    "WV": "America/New_York",   "WI": "America/Chicago",
    "WY": "America/Denver",     "PR": "America/Puerto_Rico",
    "VI": "America/St_Thomas",  "GU": "Pacific/Guam",
    "TT": "Pacific/Guam",       "AS": "Pacific/Pago_Pago",
}

# airports inside states that span two zones
TZ_OVERRIDE = {
    # Florida panhandle (Central)
    "PNS": "America/Chicago", "VPS": "America/Chicago", "ECP": "America/Chicago",
    # Texas (El Paso is Mountain)
    "ELP": "America/Denver",
    # Tennessee east (Eastern)
    "TYS": "America/New_York", "TRI": "America/New_York", "CHA": "America/New_York",
    # Kentucky west (Central)
    "PAH": "America/Chicago", "BWG": "America/Chicago", "OWB": "America/Chicago",
    # Indiana SW (Central). South Bend (SBN) is Eastern: the January check showed
    # the Central guess was wrong, so it stays on the Indiana state default.
    "EVV": "America/Chicago", "SBN": "America/Indiana/Indianapolis",
    # Michigan UP (Central)
    "IMT": "America/Chicago", "IWD": "America/Chicago",
    # North Dakota west (Mountain)
    "DIK": "America/Denver",
    # South Dakota west (Mountain)
    "RAP": "America/Denver",
    # Nebraska panhandle (Mountain)
    "BFF": "America/Denver", "CDR": "America/Denver",
    "AIA": "America/Denver", "SNY": "America/Denver",
    # Kansas far west (Mountain)
    "GLD": "America/Denver",
    # Oregon: Malheur county (Mountain)
    "ONO": "America/Boise",
    # Idaho panhandle (Pacific)
    "LWS": "America/Los_Angeles",
    # Alaska: Adak is on Hawaii-Aleutian time
    "ADK": "America/Adak",
}


def assign_timezones(airports):
    """Add a `tz` column to airports and return {IATA code: tz name}."""
    airports["tz"] = airports.STATE.map(STATE_TZ)
    airports.loc[airports.IATA_CODE.isin(TZ_OVERRIDE), "tz"] = \
        airports.IATA_CODE.map(TZ_OVERRIDE)
    print("airports with no zone:", int(airports.tz.isna().sum()))
    print(airports.loc[airports.tz.isna(), ["IATA_CODE", "STATE"]])
    return dict(zip(airports.IATA_CODE, airports.tz))


def _mins(v):
    v = v.astype(float)
    return (v // 100) * 60 + (v % 100)


def validate_january(flights, code2tz):
    """Origin tz + destination tz must reproduce SCHEDULED_TIME from the local HHMM columns."""
    jan = flights.loc[flights.MONTH == 1,
                    ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE",
                    "SCHEDULED_ARRIVAL", "SCHEDULED_TIME"]].copy()
    jan = jan[jan.ORIGIN_AIRPORT.isin(code2tz) & jan.DESTINATION_AIRPORT.isin(code2tz)]

    ref = dt.datetime(2015, 1, 15, 12) # any January instant
    off = {c: ZoneInfo(z).utcoffset(ref).total_seconds() / 60
            for c, z in code2tz.items() if pd.notna(z)}

    jan["loc_elapsed"] = (_mins(jan.SCHEDULED_ARRIVAL) - _mins(jan.SCHEDULED_DEPARTURE)) % 1440
    jan["off_diff"] = jan.DESTINATION_AIRPORT.map(off) - jan.ORIGIN_AIRPORT.map(off)
    jan["implied_sched"] = (jan["loc_elapsed"] - jan["off_diff"]) % 1440
    jan["match"] = jan["implied_sched"] == jan["SCHEDULED_TIME"]

    rate = float(jan["match"].mean())
    print("overall match:", round(rate, 4))
    worst = jan.groupby("ORIGIN_AIRPORT")["match"].mean().sort_values().head(15)
    print(worst)
    return {"january_match_rate": rate, "worst_origins": worst.round(4).to_dict()}
