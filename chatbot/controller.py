import traceback

import re

from chatbot import facts, watchlist
from chatbot import posters
from chatbot.watchlist_commands import handle_watchlist_command
from chatbot.dataset import find_named_title, load_titles, search_titles
from chatbot.domain_detector import detect_domain
from chatbot.response_generator import generate_response
from rapidfuzz import fuzz

_TITLES = None

_ABOUT_ASK = re.compile(
    r"^\s*(?:tell me about|what is|what's|who is|who's|describe|explain)\s+\S", re.I
)
_REC_WORDS = re.compile(
    r"\b(?:like|similar|recommend|suggest|something|anything|best|good|any|"
    r"difference|vs|versus|than)\b", re.I
)
_CHAR_BY_ACTOR = re.compile(
    r"(?:character|role)\s+(?:portrayed|played)\s+by\s+(?P<who>.+?)\s+in\s+(?P<title>.+?)\s*\??$", re.I)
_CHAR_WHO = re.compile(
    r"who\s+(?:is|was|plays|played)\s+(?P<who>.+?)\s+in\s+(?P<title>.+?)\s*\??$", re.I)

_PRON_REF = re.compile(
    r"\b(?:it|this one|that one|(?:the|this|that)\s+(?:movie|film|show|series|anime|manga|book|novel))\b",
    re.IGNORECASE,
)
_REPLY_SUBJ = re.compile(
    r"^\W*([A-Z0-9][^.,:;!?\n]{0,60}?)\W*\s+(?:is|was|are|follows|tells|stars|centers|centres|revolves|focuses)\b"
)
_SMALL = {"of", "the", "and", "in", "on", "a", "an", "to", "for", "no", "at", "vs"}


def _subject_of(reply: str) -> str:
    """Title a reply is about: 'Mandaadi is a 2021 ...' -> 'Mandaadi'. '' if unclear."""
    m = _REPLY_SUBJ.match((reply or "").strip())
    if not m:
        return ""
    t = m.group(1).strip(" *_\"'")
    words = t.split()
    if not 1 <= len(words) <= 6 or t.lower() in {"here", "this", "that", "it", "there", "you", "i", "sorry"}:
        return ""
    if any(w[0].islower() and w.lower() not in _SMALL for w in words):
        return ""  # 'The main roles in It' is a sentence, not a title
    return t


def _last_subject(history: list[dict]) -> str:
    seen = 0
    for m in reversed(history or []):
        if m.get("role") != "assistant":
            continue
        seen += 1
        if seen > 3:
            break
        t = _subject_of(m.get("content", ""))
        if t:
            return t
    return ""


def _resolve_followup(message: str, history: list[dict]):
    """'who plays the main character in it' -> ('... in Mandaadi', 'Mandaadi'). Unchanged if no pronoun or no earlier title."""
    m = _PRON_REF.search(message)
    if not m or not history:
        return message, ""
    if m.group(0) == "It" and m.start() > 0:
        return message, ""  # 'tell me about It' means the film It
    subject = _last_subject(history)
    if not subject:
        return message, ""
    return message[:m.start()] + subject + message[m.end():], subject

_BARE_SKIP = {"hi", "hello", "hey", "yo", "thanks", "thank you", "ok", "okay", "yes", "no", "bye", "help"}


def _bare_title(message: str) -> bool:
    t = message.strip().rstrip(".!")
    return 3 <= len(t) <= 40 and len(t.split()) <= 5 and "?" not in t and t.lower() not in _BARE_SKIP

_CAST_Q = re.compile(
    r"\b(?:cast|actors?|actress(?:es)?|starring|stars|leads?|"
    r"who\s+(?:plays?|played|acts?|acted)|who(?:'s|\s+is|\s+are|\s+was)\s+in|"
    r"main\s+(?:character|role|lead)s?|characters?|roles?)\b",
    re.IGNORECASE,
)
_PLOT_Q = re.compile(
    r"\b(?:about|plot|story|storyline|synopsis|summary|summari[sz]e|premise|"
    r"description|describe|explain|what\s+happens)\b",
    re.IGNORECASE,
)


def _focus(message: str) -> str:
    """One instruction line telling the LLM what part of the title to answer."""
    if _REC_WORDS.search(message):
        return ""
    if _CAST_Q.search(message):
        return ("ANSWER FOCUS: the user asked about the cast. Name the main actors and the roles "
                "they play, using only the cast data provided. Do not retell the plot. If no cast "
                "is listed in the data, say you are not sure instead of guessing.")
    bare = len(message.split()) <= 5 and "?" not in message
    if _PLOT_Q.search(message) or _ABOUT_ASK.match(message) or bare:
        return ("ANSWER FOCUS: the user wants a description. Give a short synopsis of the premise "
                "and setup in 3 to 4 sentences, without spoiling the ending. Mention year, genre and "
                "creator in passing. Do not list the full cast.")
    return ""


def _with_roles(info: dict) -> str:
    text = facts.as_prompt(info)
    if info.get("cast_roles"):
        text += "\nCAST AS ROLES: " + "; ".join(info["cast_roles"][:8])
    return text

def _get_titles() -> list[dict]:
    global _TITLES
    if _TITLES is None:
        _TITLES = load_titles()
    return _TITLES


def _character_note(who: str, title: str, hint: str) -> str:
    info = facts.lookup("tell me about " + title, hint)
    if not info:
        return ("No verified match found for this film. Say you cannot verify "
                "the character. Never invent year, role or plot.")
    roles = info.get("cast_roles") or []  # ["Actor as Character", ...]
    best = max(roles, key=lambda r: fuzz.partial_ratio(who.lower(), r.lower()), default="")
    if best and fuzz.partial_ratio(who.lower(), best.lower()) >= 85:
        return (facts.as_prompt(info) + "\nVERIFIED ROLE: " + best +
                ". Answer only about this role. Do not invent plot beyond the overview.")
    return (facts.as_prompt(info) + "\nNo verified role found for '" + who +
            "'. Say the role is unverified. Never guess a character name.")


def handle_message(message: str, history: list[dict]) -> str:
    """
    Main entry point. UI calls only this.

    message: latest user text
    history: previous turns, list of {"role": "user" | "assistant", "content": str}
    returns: assistant reply as plain string
    """
    message = (message or "").strip()
    if not message:
        return "Please type a question."

    history = history or []

    try:
        titles = _get_titles()

        # watchlist commands are answered locally, no AI call
        try:
            reply = handle_watchlist_command(message, titles, history)
        except Exception as e:
            print(f"[controller] watchlist command error: {e!r}")
            traceback.print_exc()
            reply = None
        if reply:
            return reply
        message, subject = _resolve_followup(message, history)        
        hint = detect_domain(message, [])  # message only, no history
        named = find_named_title(message, titles, hint)
        domain = named["domain"] if named else detect_domain(message, history)
        facts_note = ""
        cm = _CHAR_BY_ACTOR.search(message) or _CHAR_WHO.search(message)
        if cm:
            records = []
            facts_note = _character_note(cm["who"], cm["title"], hint)
        elif not named and _ABOUT_ASK.match(message) and not _REC_WORDS.search(message):
            records = []  # asked about one title not in dataset: no unrelated records
            info = facts.lookup(message, hint)
            if info:
                facts_note = facts.as_prompt(info)
            else:
                facts_note = (
                    "No verified match found online for this title. If it may be a person "
                    "or character, answer only what you are sure of. Never invent year, "
                    "creator, cast or plot."
                )
        elif subject and not named:
            records = []
            info = facts.lookup("tell me about " + subject, hint)
            if info:
                facts_note = facts.as_prompt(info)
                if info.get("cast_roles"):
                    facts_note += "\nCAST AS ROLES: " + "; ".join(info["cast_roles"][:8])
            else:
                facts_note = ("No verified match found for " + subject + ". Answer only what you "
                              "are sure of. Never invent cast or plot.")
        elif (not named and _bare_title(message) and not _REC_WORDS.search(message)
              and (bare := facts.lookup(message, hint))):
            records = []
            facts_note = facts.as_prompt(bare)
        else:
            records = search_titles(message, domain, titles, exclude=watchlist.skip_keys(), named=named)
        focus = "" if cm else _focus(message)
        if "asked about the cast" in focus and not facts_note and named:
            info = facts.lookup("tell me about " + named["title"], hint)
            if info:
                facts_note = _with_roles(info)
        note = "\n\n".join(x for x in (watchlist.prompt_context(), facts_note, focus) if x)
        return generate_response(message, domain, records, history, watchlist_note=note)
    except Exception as e:
        print(f"[controller] error: {e}")
        return "Sorry, something went wrong. Please try again."