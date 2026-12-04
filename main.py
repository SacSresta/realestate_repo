"""Geocode a small, explicit sample of property records with Nominatim.

The input CSV must contain an `address` column. Rows are limited by default so
running the script cannot accidentally send an entire housing dataset to a
public geocoding service.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim


def _text(value: Any) -> str:
    """Convert a CSV value to clean text, treating missing values as empty."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _full_address(row: pd.Series) -> str:
    parts = [
        _text(row.get("address")),
        _text(row.get("suburb")),
        _text(row.get("state")),
        _text(row.get("postcode")),
        "Australia",
    ]
    return ", ".join(part for part in parts if part)


def geocode_row(row: pd.Series, geocode: RateLimiter):
    """Geocode one property, then retry at suburb level if needed."""
    address = _full_address(row)
    if not address:
        return None

    location = geocode(address)
    if location is None:
        fallback = ", ".join(
            part
            for part in (
                _text(row.get("suburb")),
                _text(row.get("state")),
                _text(row.get("postcode")),
                "Australia",
            )
            if part
        )
        if fallback and fallback != address:
            location = geocode(fallback)

    if location is None:
        return None
    return location.latitude, location.longitude


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input properties CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("geocoded_properties.csv"),
        help="Output CSV path (default: geocoded_properties.csv)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Rows to geocode (default: 10; use 0 to explicitly process every row)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Minimum seconds between geocoding requests (default: 2)",
    )
    parser.add_argument(
        "--user-agent",
        default=os.getenv("GEOCODER_USER_AGENT"),
        help="Identifying Nominatim user agent; may also be set with GEOCODER_USER_AGENT",
    )
    args = parser.parse_args()
    if args.sample_size < 0:
        parser.error("--sample-size must be zero or a positive integer")
    if args.delay <= 0:
        parser.error("--delay must be greater than zero")
    if not args.user_agent:
        parser.error(
            "Set GEOCODER_USER_AGENT or pass --user-agent with an identifying value "
            "and contact address"
        )
    return args


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {args.input}")

    properties = pd.read_csv(args.input)
    if "address" not in properties.columns:
        raise ValueError("Input CSV must contain an 'address' column")
    if properties.empty:
        raise ValueError("Input CSV contains no property rows")

    if args.sample_size:
        properties = properties.sample(
            n=min(args.sample_size, len(properties)),
            random_state=42,
        ).copy()
    else:
        properties = properties.copy()

    geolocator = Nominatim(user_agent=args.user_agent, timeout=10)
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=args.delay,
        max_retries=3,
        error_wait_seconds=5,
        swallow_exceptions=True,
    )

    coordinates = [geocode_row(row, geocode) for _, row in properties.iterrows()]
    properties["latitude"] = [
        coordinate[0] if coordinate else None for coordinate in coordinates
    ]
    properties["longitude"] = [
        coordinate[1] if coordinate else None for coordinate in coordinates
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    properties.to_csv(args.output, index=False)
    located = properties["latitude"].notna().sum()
    print(f"Geocoded {located} of {len(properties)} selected rows.")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
