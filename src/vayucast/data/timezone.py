"""Convert source timestamps onto one timezone."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc


def cpcb_timestamp_to_ist(value: str) -> datetime:
    """Treat a CPCB repository timestamp as India Standard Time.

    The hourly CSV column is ``Timestamp`` and carries no offset.
    """
    parsed = datetime.strptime(value.strip(), "%Y-%m-%d %H:%M:%S")
    return parsed.replace(tzinfo=IST)


def firms_timestamp_to_ist(acq_date: str, acq_time: str | int) -> datetime:
    """Convert a FIRMS acquisition date and UTC HHMM time to IST."""
    hhmm = f"{int(acq_time):04d}"
    parsed = datetime.strptime(f"{acq_date} {hhmm}", "%Y-%m-%d %H%M")
    return parsed.replace(tzinfo=UTC).astimezone(IST)
