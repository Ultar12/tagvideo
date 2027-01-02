"""Live football scores from ESPN's publicly reachable soccer scoreboard API.

ESPN exposes this feed as HTTP JSON, not a public WebSocket stream.  The
adapter preserves the previous football-data.org-shaped match helpers so the
Telegram command, alerts, and /api/livescore route keep working unchanged.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard"
REQUEST_TIMEOUT_SECONDS = 4
REQUEST_TIMEOUT_SECONDS_LOOKUP = 6
DEFAULT_COMPETITION_SLUGS = (
    "eng.1",
    "esp.1",
    "uefa.champions",
    "uefa.europa",
    "uefa.europa.conf",
    "ger.1",
    "por.1",
    "bel.1",
    "ita.1",
    "ned.1",
    "tur.1",
)

# Extra leagues checked only for a specific-fixture lookup (e.g. /ai asking
# about Roma/Frosinone). Kept out of the periodic /scores watcher so polling
# stays cheap, but a one-off question can afford to look wider. Frosinone
# play in Serie B when they are not in Serie A, hence ita.2.
LOOKUP_COMPETITION_SLUGS = (
    "eng.1", "esp.1", "uefa.champions", "uefa.europa", "uefa.europa.conf",
    "ger.1", "por.1", "bel.1", "ita.1", "ita.2", "ned.1", "tur.1",
    "fra.1", "eng.2", "esp.2",
)

# ESPN scoreboard slugs. These are public, undocumented endpoints and can
# change without notice.
COMPETITION_SLUGS = {
    "premier league": "eng.1",
    "english premier league": "eng.1",
    "epl": "eng.1",
    "pl": "eng.1",
    "eng.1": "eng.1",
    "la liga": "esp.1",
    "laliga": "esp.1",
    "pd": "esp.1",
    "esp.1": "esp.1",
    "english bundesliga": "ger.1",
    "bundesliga": "ger.1",
    "bl1": "ger.1",
    "ger.1": "ger.1",
    "serie a": "ita.1",
    "serial a": "ita.1",
    "sa": "ita.1",
    "ita.1": "ita.1",
    "eredivisie": "ned.1",
    "ded": "ned.1",
    "ned.1": "ned.1",
    "liga portugal": "por.1",
    "primeira liga": "por.1",
    "ppl": "por.1",
    "por.1": "por.1",
    "belgium pro league": "bel.1",
    "belgian pro league": "bel.1",
    "bel.1": "bel.1",
    "turkey super lig": "tur.1",
    "turkish super lig": "tur.1",
    "super lig": "tur.1",
    "süper lig": "tur.1",
    "tur.1": "tur.1",
    "champions league": "uefa.champions",
    "champions": "uefa.champions",
    "cl": "uefa.champions",
    "ucl": "uefa.champions",
    "uefa.champions": "uefa.champions",
    "europa league": "uefa.europa",
    "europa": "uefa.europa",
    "el": "uefa.europa",
    "uefa.europa": "uefa.europa",
    "conference league": "uefa.europa.conf",
    "conference": "uefa.europa.conf",
    "uefa conference league": "uefa.europa.conf",
    "uefa.europa.conf": "uefa.europa.conf",
}


class FootballScoreError(RuntimeError):
    """Raised when ESPN scores cannot be fetched or interpreted."""


def _slug_for_query(query: str) -> str:
    cleaned = " ".join(str(query or "").strip().lower().split())
    if not cleaned:
        return "all"
    try:
        return COMPETITION_SLUGS[cleaned]
    except KeyError as exc:
        available = (
            "English Premier League, La Liga, Champions League, Europa League, "
            "Conference League, Bundesliga, Liga Portugal, Belgium Pro League, "
            "Serie A, Eredivisie, Turkey Super Lig"
        )
        raise FootballScoreError(
            f"Unknown competition '{query}'. Supported competitions: {available}."
        ) from exc


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _league_name(payload: dict[str, Any], event: dict[str, Any], slug: str) -> str:
    leagues = payload.get("leagues")
    if isinstance(leagues, list) and leagues and isinstance(leagues[0], dict):
        name = leagues[0].get("name")
        if name:
            return str(name)
    season = event.get("season") or {}
    season_slug = str(season.get("slug") or "")
    season_slug = re.sub(r"^\d{4}-\d{2}-", "", season_slug)
    if season_slug:
        return season_slug.replace("-", " ").title()
    known_names = {
        "eng.1": "English Premier League",
        "esp.1": "Spanish La Liga",
        "ger.1": "German Bundesliga",
        "ita.1": "Italian Serie A",
        "ned.1": "Dutch Eredivisie",
        "por.1": "Liga Portugal",
        "bel.1": "Belgium Pro League",
        "tur.1": "Turkey Super Lig",
        "uefa.champions": "UEFA Champions League",
        "uefa.europa": "UEFA Europa League",
        "uefa.europa.conf": "UEFA Conference League",
    }
    return known_names.get(slug, "Football")


def _normalize_event(
    payload: dict[str, Any], event: dict[str, Any], slug: str,
    *, states: tuple[str, ...] = ("in",),
) -> dict[str, Any] | None:
    status = event.get("status") or {}
    status_type = status.get("type") or {}
    state = str(status_type.get("state") or "").lower()
    if state not in states:
        return None

    competitions = event.get("competitions") or []
    if not competitions or not isinstance(competitions[0], dict):
        return None
    competition = competitions[0]
    competitors = competition.get("competitors") or []
    home = next((team for team in competitors if team.get("homeAway") == "home"), None)
    away = next((team for team in competitors if team.get("homeAway") == "away"), None)
    if home is None or away is None:
        return None

    def team_record(item: dict[str, Any]) -> dict[str, str]:
        team = item.get("team") or {}
        return {
            "name": str(team.get("displayName") or team.get("name") or team.get("abbreviation") or "Team"),
            "shortName": str(team.get("shortDisplayName") or team.get("abbreviation") or team.get("displayName") or "Team"),
            "id": str(item.get("id") or team.get("id") or ""),
        }

    team_names_by_id = {
        record["id"]: record["name"]
        for record in (team_record(home), team_record(away))
        if record["id"]
    }
    goal_events = []
    for detail in competition.get("details") or []:
        if not isinstance(detail, dict) or not detail.get("scoringPlay"):
            continue
        event_type = detail.get("type") or {}
        athletes = detail.get("athletesInvolved") or []
        scorers = [
            str(athlete.get("displayName") or athlete.get("shortName"))
            for athlete in athletes
            if isinstance(athlete, dict) and (athlete.get("displayName") or athlete.get("shortName"))
        ]
        team_id = str((detail.get("team") or {}).get("id") or "")
        goal_events.append({
            "minute": str((detail.get("clock") or {}).get("displayValue") or ""),
            "team": team_names_by_id.get(team_id, ""),
            "scorers": scorers,
            "type": str(event_type.get("text") or "Goal"),
            "penalty": bool(detail.get("penaltyKick")),
            "own_goal": bool(detail.get("ownGoal")),
        })

    event_id = event.get("id") or event.get("uid") or event.get("shortName") or "unknown"
    status_detail = status_type.get("shortDetail") or status_type.get("detail") or "LIVE"
    status_label = {"in": "LIVE", "post": "FT", "pre": "Scheduled"}.get(state, "LIVE")
    return {
        "id": f"espn:{slug}:{event_id}",
        "homeTeam": team_record(home),
        "awayTeam": team_record(away),
        "score": {
            "fullTime": {"home": _safe_int(home.get("score")), "away": _safe_int(away.get("score"))},
            "halfTime": {"home": None, "away": None},
        },
        "status": status_label,
        "minute": str(status_detail),
        "competition": {"name": _league_name(payload, event, slug)},
        "utcDate": event.get("date") or competition.get("date"),
        "venue": (competition.get("venue") or event.get("venue") or {}).get("fullName") or "",
        "goalEvents": goal_events,
    }


def _request_matches(
    slug: str, *, states: tuple[str, ...] = ("in",),
    timeout: float = REQUEST_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    url = ESPN_SCOREBOARD_URL.format(league=slug)
    try:
        response = requests.get(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; TG_TAG live-score watcher)",
                "Cache-Control": "no-cache",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise FootballScoreError("ESPN's free soccer scoreboard is temporarily unavailable.") from exc
    except (TypeError, ValueError) as exc:
        raise FootballScoreError("ESPN returned invalid scoreboard data.") from exc

    if not isinstance(payload, dict):
        raise FootballScoreError("ESPN returned invalid scoreboard data.")
    events = payload.get("events", [])
    if not isinstance(events, list):
        raise FootballScoreError("ESPN returned an unexpected scoreboard response.")
    return [
        match
        for event in events
        if isinstance(event, dict)
        for match in [_normalize_event(payload, event, slug, states=states)]
        if match is not None
    ]


def fetch_live_matches(query: str = "") -> list[dict[str, Any]]:
    """Return live matches from one requested competition or the configured 11."""
    if str(query or "").strip():
        return _request_matches(_slug_for_query(query))

    # Keep unfiltered score commands and alert polling within the user's selected
    # competitions. Fetch concurrently so the 11 feeds do not add serial delays.
    matches: list[dict[str, Any]] = []
    errors: list[FootballScoreError] = []
    with ThreadPoolExecutor(max_workers=len(DEFAULT_COMPETITION_SLUGS)) as executor:
        futures = [executor.submit(_request_matches, slug) for slug in DEFAULT_COMPETITION_SLUGS]
        for future in futures:
            try:
                matches.extend(future.result())
            except FootballScoreError as exc:
                errors.append(exc)
    if not matches and errors:
        raise errors[0]
    return matches


def _team_name(team: dict[str, Any] | None, fallback: str) -> str:
    team = team or {}
    return str(team.get("shortName") or team.get("name") or fallback)


def match_names(match: dict[str, Any]) -> tuple[str, str]:
    return (
        _team_name(match.get("homeTeam"), "Home"),
        _team_name(match.get("awayTeam"), "Away"),
    )


def match_score(match: dict[str, Any]) -> tuple[int | None, int | None]:
    score = match.get("score") or {}
    full_time = score.get("fullTime") or {}
    return full_time.get("home"), full_time.get("away")


def match_half_time_score(match: dict[str, Any]) -> tuple[int | None, int | None]:
    score = match.get("score") or {}
    half_time = score.get("halfTime") or {}
    return half_time.get("home"), half_time.get("away")


def match_status(match: dict[str, Any]) -> str:
    return str(match.get("status") or "LIVE").replace("_", " ")


def match_state(match: dict[str, Any]) -> str:
    """Coarse state for a normalized match: live / finished / scheduled."""
    status = match_status(match).upper()
    if status.startswith("LIVE"):
        return "live"
    if status.startswith("FT") or "FULL" in status or "FINISH" in status:
        return "finished"
    return "scheduled"


def match_minute(match: dict[str, Any]) -> str:
    provider_minute = match.get("minute")
    return str(provider_minute or "").strip()


def match_competition(match: dict[str, Any]) -> str:
    return str((match.get("competition") or {}).get("name") or "Football")


def match_details(match: dict[str, Any]) -> str:
    """Return match clock and venue when ESPN includes them."""
    details: list[str] = []
    minute = match_minute(match)
    if minute:
        details.append(minute)
    venue = str(match.get("venue") or "").strip()
    if venue:
        details.append(venue)
    return " | ".join(details)


def match_goal_events(match: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ESPN's available scoring plays for a match."""
    events = match.get("goalEvents")
    return events if isinstance(events, list) else []


def format_goal_events(events: list[dict[str, Any]], heading: str = "Goals so far") -> str:
    """Format scorer, minute, team, and goal type for chat messages."""
    lines = []
    for event in events:
        minute = str(event.get("minute") or "").strip()
        scorers = event.get("scorers") or []
        scorer_text = ", ".join(str(name) for name in scorers if name)
        if not scorer_text:
            continue
        team = str(event.get("team") or "").strip()
        team_text = f" ({team})" if team else ""
        if event.get("own_goal"):
            kind = "Own goal"
        elif event.get("penalty"):
            kind = "Penalty"
        else:
            kind = str(event.get("type") or "Goal")
            if kind.strip().lower() == "goal":
                kind = ""
        kind_text = f" — {kind}" if kind else ""
        clock_text = f"{minute} " if minute else ""
        lines.append(f"• {clock_text}{scorer_text}{team_text}{kind_text}")
    return f"{heading}:\n" + "\n".join(lines) if lines else ""


def format_latest_goal(match: dict[str, Any], heading: str = "Latest goal") -> str:
    """Format the latest goal only when ESPN's event list is complete enough.

    If the current score implies more goals than ESPN has supplied scoring
    events for, avoid attributing an older known scorer to the latest score.
    """
    home_score, away_score = match_score(match)
    goal_total = (home_score or 0) + (away_score or 0)
    if goal_total <= 0:
        return ""

    events = match_goal_events(match)
    if len(events) < goal_total:
        return ""
    if not any((events[-1].get("scorers") or [])):
        return ""
    return format_goal_events(events[-1:], heading)


def match_identity(match: dict[str, Any]) -> str:
    """Return the stable ESPN match ID."""
    provider_id = match.get("id")
    if provider_id is not None:
        return str(provider_id)
    home, away = match_names(match)
    return f"{match.get('utcDate', '')}:{home}:{away}"


def _match_line(match: dict[str, Any]) -> str:
    home, away = match_names(match)
    home_score, away_score = match_score(match)
    display_score = "-" if home_score is None else f"{home_score}-{away_score if away_score is not None else '-'}"
    status = match_status(match)
    details = match_details(match)
    details_text = f" | {details}" if details else ""
    goal_summary = format_latest_goal(match)
    goal_text = f"\n{goal_summary}" if goal_summary else ""
    return f"{home} {display_score} {away} — {status}{details_text}\n  {match_competition(match)}{goal_text}"


def fetch_live_scores(query: str = "") -> list[str]:
    """Return formatted currently live football matches, optionally filtered."""
    return [_match_line(match) for match in fetch_live_matches(query)]


def _normalize_team_name(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Generic words that must not be treated as team names, so a question like
# "current football update for AS Roma and Frosinone" still resolves to the
# two clubs instead of matching "football" or "update".
_FIXTURE_STOPWORDS = {
    "the", "a", "an", "what", "whats", "whatsThe", "is", "are", "was", "were",
    "current", "currently", "now", "today", "tonight", "live", "score",
    "scoreline", "result", "results", "match", "game", "fixture", "fixtures",
    "football", "soccer", "update", "updates", "playing", "play", "played",
    "between", "and", "vs", "versus", "v", "for", "of", "on", "at", "in",
    "who", "is", "winning", "win", "won", "latest", "recent", "please",
    "tell", "me", "give", "show", "about", "wats", "what's", "d", "s",
}


def _team_aliases(team: dict[str, Any] | None) -> set[str]:
    team = team or {}
    aliases: set[str] = set()
    for key in ("name", "shortName", "displayName", "abbreviation"):
        value = _normalize_team_name(team.get(key))
        if value:
            aliases.add(value)
    # "AFC Bournemouth" answers to "Bournemouth"; "AS Roma" to "Roma".
    for alias in list(aliases):
        words = alias.split()
        for prefix in ("afc", "as", "ac", "fc", "sc", "cd", "ud", "rc", "ssc"):
            if len(words) > 1 and words[0] == prefix:
                aliases.add(" ".join(words[1:]))
                break
    return aliases


def _mentions_team(question_norm: str, aliases: set[str]) -> bool:
    for alias in aliases:
        if not alias:
            continue
        # Require a word-boundary hit; a one-word alias that is a generic
        # football word (or a short abbreviation) is ignored so it cannot
        # false-positive on ordinary questions.
        if len(alias) < 3 or alias in _FIXTURE_STOPWORDS:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", question_norm):
            return True
    return False


def find_fixture(question: str) -> dict[str, Any] | None:
    """Find today's fixture between the two teams named in ``question``.

    Looks the question up in ESPN's scoreboard for the leagues in
    ``LOOKUP_COMPETITION_SLUGS`` (in-play, finished and upcoming matches
    alike) and returns the normalized match whose two teams are both named
    in the question — either order, full name or common short name
    ("Bournemouth", "Roma"). Returns ``None`` when no such fixture exists
    today or ESPN is unavailable; callers must then fall back to web search
    rather than guessing. Never raises.
    """
    question_norm = _normalize_team_name(question)
    if not question_norm:
        return None
    states = ("in", "post", "pre")
    found: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(LOOKUP_COMPETITION_SLUGS)) as executor:
        futures = [
            executor.submit(_request_matches, slug, states=states, timeout=REQUEST_TIMEOUT_SECONDS_LOOKUP)
            for slug in LOOKUP_COMPETITION_SLUGS
        ]
        for future in futures:
            try:
                found.extend(future.result())
            except Exception:  # noqa: BLE001 - one dead league must not hide another
                continue
    best: dict[str, Any] | None = None
    best_rank = -1
    for match in found:
        home_aliases = _team_aliases(match.get("homeTeam"))
        away_aliases = _team_aliases(match.get("awayTeam"))
        if not (_mentions_team(question_norm, home_aliases) and _mentions_team(question_norm, away_aliases)):
            continue
        # Prefer a live match, then a finished one, then a scheduled one.
        rank = {"live": 2, "finished": 1, "scheduled": 0}[match_state(match)]
        if rank > best_rank:
            best, best_rank = match, rank
    return best


def format_fixture_answer(match: dict[str, Any]) -> str:
    """One-line factual answer for a fixture lookup (no LLM involved)."""
    home, away = match_names(match)
    home_score, away_score = match_score(match)
    state = match_state(match)
    competition = match_competition(match)
    minute = match_minute(match)
    venue = str(match.get("venue") or "").strip()
    if state == "live":
        score = f"{home_score if home_score is not None else '-'}–{away_score if away_score is not None else '-'}"
        clock = f" ({minute})" if minute else ""
        line = f"Live now: {home} {score} {away}{clock} — {competition}."
    elif state == "finished":
        score = f"{home_score if home_score is not None else '-'}–{away_score if away_score is not None else '-'}"
        line = f"Full time: {home} {score} {away} — {competition}."
    else:
        when = str(match.get("utcDate") or minute or "").strip()
        when_text = f" Kick-off: {when} UTC." if when else ""
        line = f"{home} vs {away} ({competition}) has not started yet.{when_text}"
    if venue:
        line += f" Venue: {venue}."
    goals = format_goal_events(match_goal_events(match))
    if goals and state in {"live", "finished"}:
        line += "\n" + goals
    return line


def format_live_scores(query: str = "") -> str:
    lines = fetch_live_scores(query)
    title = "Live football scores"
    if query.strip():
        title += f" — {query.strip()}"
    if not lines:
        return f"{title}\n\nNo matches are live right now."
    return title + "\n\n" + "\n\n".join(lines)
